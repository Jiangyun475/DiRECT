#!/usr/bin/env python3
"""
Advanced interpretable pair trainer.

Two gene evidence modes:
  1. block_sparse
     - explicit discrete gene blocks
     - top-k slot x block pair routing
  2. proposal_anchor
     - per-slot anchored proposal windows
     - 3 center anchors x 3 width anchors by default
     - top-k slot x proposal routing

Both modes keep:
  - end-to-end GIN drug encoder
  - CNN gene token backbone
  - interpretable top-k pair evidence
  - sparse / sharp routing controls
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from train_operator_moe import (
    AtomEncoder,
    OptimizedGraphDataset,
    PharmacophoreExtractor,
    collate_fn,
    get_lr,
    set_lr,
    set_seed,
)


def parse_int_list(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError("empty integer list")
    if any(v <= 0 for v in vals):
        raise ValueError("integer list values must be positive")
    return vals


def parse_float_list(spec: str) -> list[float]:
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError("empty float list")
    return vals


def parse_block_specs(spec: str) -> list[tuple[int, int]]:
    if not spec:
        return []
    vals = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" not in item:
            raise ValueError(f"invalid block spec: {item}")
        s, e = item.split("-", 1)
        vals.append((int(s), int(e)))
    if not vals:
        raise ValueError("block_specs is empty")
    return vals


def sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    zs = torch.sort(shifted, dim=dim, descending=True).values
    range_ = torch.arange(1, zs.size(dim) + 1, device=logits.device, dtype=logits.dtype)
    shape = [1] * logits.dim()
    shape[dim] = -1
    range_ = range_.view(shape)
    cumsum = zs.cumsum(dim) - 1
    support = range_ * zs > cumsum
    k = support.to(torch.int64).sum(dim=dim, keepdim=True).clamp(min=1)
    tau = torch.gather(cumsum, dim, k - 1) / k.to(logits.dtype)
    return torch.clamp(shifted - tau, min=0.0)


def apply_weight_fn(logits: torch.Tensor, fn_name: str, dim: int = -1) -> torch.Tensor:
    if fn_name == "sparsemax":
        return sparsemax(logits, dim=dim)
    return F.softmax(logits, dim=dim)


def default_block_specs(preset: str, gene_max_len: int) -> list[tuple[int, int]]:
    presets = {
        "sharp9": [
            (1, 512), (1, 1000), (1, gene_max_len),
            (1, 256), (513, 768), (1025, 1280), (1537, 1792),
            (769, 1280), (1489, gene_max_len),
        ],
        "mixed12": [
            (1, 256), (1, 512), (1, 1000), (1, gene_max_len),
            (257, 512), (513, 768), (769, 1024), (1025, 1280),
            (1281, 1536), (1537, 1792), (769, 1280), (1489, gene_max_len),
        ],
        "local6_prefix3": [
            (1, 512), (1, 1000), (1, gene_max_len),
            (1, 256), (513, 768), (1025, 1280),
            (1537, 1792), (257, 768), (1281, gene_max_len),
        ],
    }
    if preset not in presets:
        raise ValueError(f"unknown block preset: {preset}")
    out = []
    seen = set()
    for s, e in presets[preset]:
        s = max(1, min(s, gene_max_len))
        e = max(s, min(e, gene_max_len))
        if (s, e) not in seen:
            seen.add((s, e))
            out.append((s, e))
    return out


class GeneTokenBackbone(nn.Module):
    def __init__(self, vocab_size=4097, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.dropout = dropout
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        kernel_sizes = [6, 8, 10, 12]
        self.convs = nn.ModuleList([
            nn.Conv1d(hidden_dim, hidden_dim // len(kernel_sizes), ks, padding=ks // 2)
            for ks in kernel_sizes
        ])
        self.seq_norm = nn.LayerNorm(hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)

    def forward(self, gene_ids):
        x = self.embedding(gene_ids).transpose(1, 2)
        x = torch.cat([conv(x) for conv in self.convs], dim=1)
        x = F.dropout(F.relu(x), p=self.dropout, training=self.training)
        x = x.transpose(1, 2)
        x = self.seq_norm(x)

        B, seq_len, _ = x.shape
        valid_input = gene_ids.ne(0).sum(dim=1).clamp(min=1)
        valid_tokens = torch.round(valid_input.float() / max(gene_ids.size(1), 1) * seq_len)
        valid_tokens = valid_tokens.long().clamp(min=1, max=seq_len)
        pos = torch.arange(seq_len, device=gene_ids.device).unsqueeze(0)
        valid_mask = pos.lt(valid_tokens.unsqueeze(1))
        valid_mask_f = valid_mask.to(x.dtype)
        gene_global = (x * valid_mask_f.unsqueeze(-1)).sum(dim=1)
        gene_global = gene_global / valid_mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        return x, self.out_norm(gene_global), valid_mask, valid_tokens


class BlockSparsePairRouter(nn.Module):
    def __init__(
        self,
        gene_max_len=2000,
        hidden_dim=128,
        operator_rank=8,
        dropout=0.3,
        block_specs=None,
    ):
        super().__init__()
        self.gene_max_len = gene_max_len
        self.operator_rank = operator_rank
        self.block_specs = list(block_specs or [])
        self.block_names = [f"block_{s}_{e}" for s, e in self.block_specs]
        self.num_items = len(self.block_specs)
        H = hidden_dim
        self.block_norm = nn.LayerNorm(H)
        self.pair_mlp = nn.Sequential(
            nn.Linear(H * 4, H),
            nn.LayerNorm(H),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.ReLU(),
        )
        self.pair_score = nn.Linear(H, 1)

    def _build_block_masks(self, seq_len, valid_mask, device):
        positions = torch.arange(seq_len, device=device).view(1, 1, seq_len)
        masks = []
        for start, end in self.block_specs:
            start_tok = int(math.floor((start - 1) / self.gene_max_len * seq_len))
            end_tok = int(math.ceil(end / self.gene_max_len * seq_len))
            start_tok = max(0, min(start_tok, seq_len - 1))
            end_tok = max(start_tok + 1, min(end_tok, seq_len))
            masks.append((positions >= start_tok) & (positions < end_tok))
        block_mask = torch.cat(masks, dim=1)
        return block_mask & valid_mask.unsqueeze(1)

    def forward(self, gene_tokens, gene_global, valid_mask, valid_tokens, pharma_emb):
        del valid_tokens
        B, _, H = gene_tokens.shape
        device = gene_tokens.device
        block_mask = self._build_block_masks(gene_tokens.size(1), valid_mask, device)
        block_valid = block_mask.any(dim=-1)
        block_mask_f = block_mask.to(gene_tokens.dtype)
        denom = block_mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        block_repr = torch.einsum("bml,blh->bmh", block_mask_f, gene_tokens) / denom
        block_repr = self.block_norm(block_repr)

        p = pharma_emb.unsqueeze(2).expand(-1, -1, self.num_items, -1)
        g = block_repr.unsqueeze(1).expand(-1, self.operator_rank, -1, -1)
        pair_feat = torch.cat([p, g, p * g, (p - g).abs()], dim=-1)
        pair_repr = self.pair_mlp(pair_feat)
        pair_scores = self.pair_score(pair_repr).squeeze(-1)
        pair_scores = pair_scores.masked_fill(~block_valid.unsqueeze(1), -1e4)
        item_meta = {
            "names": self.block_names,
            "center": None,
            "width": None,
            "block_valid": block_valid.unsqueeze(1).expand(B, self.operator_rank, self.num_items),
        }
        return pair_repr, pair_scores, item_meta


class ProposalAnchorPairRouter(nn.Module):
    def __init__(
        self,
        gene_max_len=2000,
        hidden_dim=128,
        operator_rank=8,
        dropout=0.3,
        center_anchors=None,
        width_anchors=None,
        width_min=64.0,
        width_max=1024.0,
        center_delta_scale=0.35,
        width_delta_scale=0.35,
    ):
        super().__init__()
        self.gene_max_len = gene_max_len
        self.operator_rank = operator_rank
        self.center_anchors = list(center_anchors or [0.18, 0.50, 0.82])
        self.width_anchors = list(width_anchors or [192.0, 384.0, 768.0])
        self.num_centers = len(self.center_anchors)
        self.num_widths = len(self.width_anchors)
        self.num_items = self.num_centers * self.num_widths
        self.width_min = width_min
        self.width_max = width_max
        self.center_delta_scale = center_delta_scale
        self.width_delta_scale = width_delta_scale
        H = hidden_dim

        center_arr = np.clip(np.array(self.center_anchors, dtype=np.float32), 1e-4, 1 - 1e-4)
        self.register_buffer(
            "anchor_center_logits",
            torch.tensor(np.log(center_arr / (1 - center_arr)), dtype=torch.float32).view(1, 1, self.num_centers),
        )
        self.register_buffer(
            "anchor_log_width",
            torch.log(torch.tensor(self.width_anchors, dtype=torch.float32)).view(1, 1, self.num_widths),
        )

        self.slot_ctx = nn.Sequential(
            nn.Linear(H * 2, H),
            nn.LayerNorm(H),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.center_delta_head = nn.Linear(H, self.num_centers)
        self.width_delta_head = nn.Linear(H, self.num_widths)
        self.query_head = nn.Linear(H, H)
        self.prior_gate_head = nn.Linear(H, 1)
        self.content_gate_head = nn.Linear(H, 1)
        self.meta_proj = nn.Sequential(
            nn.Linear(2, H),
            nn.LayerNorm(H),
            nn.ReLU(),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(H * 4, H),
            nn.LayerNorm(H),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(H, H),
            nn.LayerNorm(H),
            nn.ReLU(),
        )
        self.pair_score = nn.Linear(H, 1)

        nn.init.zeros_(self.center_delta_head.weight)
        nn.init.zeros_(self.center_delta_head.bias)
        nn.init.zeros_(self.width_delta_head.weight)
        nn.init.zeros_(self.width_delta_head.bias)
        nn.init.zeros_(self.prior_gate_head.weight)
        nn.init.constant_(self.prior_gate_head.bias, -1.0)
        nn.init.zeros_(self.content_gate_head.weight)
        nn.init.constant_(self.content_gate_head.bias, -1.0)

        names = []
        for i, c in enumerate(self.center_anchors):
            for j, w in enumerate(self.width_anchors):
                names.append(f"prop_c{i}_w{j}")
        self.item_names = names

    def forward(self, gene_tokens, gene_global, valid_mask, valid_tokens, pharma_emb):
        B, seq_len, H = gene_tokens.shape
        dtype = gene_tokens.dtype
        device = gene_tokens.device

        g0 = gene_global.unsqueeze(1).expand(-1, self.operator_rank, -1)
        slot_ctx = self.slot_ctx(torch.cat([pharma_emb, g0], dim=-1))

        center_delta = self.center_delta_scale * torch.tanh(self.center_delta_head(slot_ctx))
        center_norm = torch.sigmoid(self.anchor_center_logits + center_delta)
        center_max = valid_tokens.to(dtype).view(B, 1, 1) - 1.0
        center_max = center_max.clamp(min=1.0)
        centers = center_norm * center_max

        width_delta = self.width_delta_scale * torch.tanh(self.width_delta_head(slot_ctx))
        widths = torch.exp(self.anchor_log_width + width_delta)
        width_hi = min(self.width_max, float(seq_len))
        widths = widths.clamp(min=self.width_min, max=width_hi)
        width_norm = ((widths - self.width_min) / max(width_hi - self.width_min, 1e-6)).clamp(0.0, 1.0)

        centers_grid = centers.unsqueeze(-1).expand(-1, -1, -1, self.num_widths)
        widths_grid = widths.unsqueeze(-2).expand(-1, -1, self.num_centers, -1)
        center_norm_grid = center_norm.unsqueeze(-1).expand(-1, -1, -1, self.num_widths)
        width_norm_grid = width_norm.unsqueeze(-2).expand(-1, -1, self.num_centers, -1)

        centers_flat = centers_grid.reshape(B, self.operator_rank, self.num_items)
        widths_flat = widths_grid.reshape(B, self.operator_rank, self.num_items)
        center_norm_flat = center_norm_grid.reshape(B, self.operator_rank, self.num_items)
        width_norm_flat = width_norm_grid.reshape(B, self.operator_rank, self.num_items)

        pos = torch.arange(seq_len, device=device, dtype=dtype).view(1, 1, 1, seq_len)
        prior = -0.5 * ((pos - centers_flat.unsqueeze(-1)) / widths_flat.unsqueeze(-1).clamp(min=1.0)) ** 2

        query = self.query_head(slot_ctx).unsqueeze(2).expand(-1, -1, self.num_items, -1)
        content = torch.einsum("blh,brph->brpl", gene_tokens, query) / math.sqrt(H)
        prior_gate = torch.sigmoid(self.prior_gate_head(slot_ctx)).unsqueeze(2)
        content_gate = torch.sigmoid(self.content_gate_head(slot_ctx)).unsqueeze(2)
        scores = prior_gate * prior + content_gate * content
        scores = scores.masked_fill(~valid_mask.view(B, 1, 1, seq_len), -1e4)
        attn = F.softmax(scores, dim=-1)
        prop_repr = torch.einsum("brpl,blh->brph", attn, gene_tokens)

        meta_h = self.meta_proj(torch.stack([center_norm_flat, width_norm_flat], dim=-1))
        slot_expand = slot_ctx.unsqueeze(2).expand(-1, -1, self.num_items, -1)
        pair_feat = torch.cat([slot_expand, prop_repr, slot_expand * prop_repr, meta_h], dim=-1)
        pair_repr = self.pair_mlp(pair_feat)
        pair_scores = self.pair_score(pair_repr).squeeze(-1)
        pair_valid = valid_mask.any(dim=1, keepdim=True).expand(B, self.num_items)
        pair_scores = pair_scores.masked_fill(~pair_valid.unsqueeze(1), -1e4)

        item_meta = {
            "names": self.item_names,
            "center": centers_flat.detach(),
            "width": widths_flat.detach(),
            "center_norm": center_norm_flat.detach(),
            "width_norm": width_norm_flat.detach(),
            "block_valid": pair_valid.unsqueeze(1).expand(B, self.operator_rank, self.num_items),
        }
        return pair_repr, pair_scores, item_meta


class InterpretablePairAdvancedNet(nn.Module):
    def __init__(
        self,
        router_mode="block_sparse",
        gene_max_len=2000,
        hidden_dim=128,
        operator_rank=8,
        dropout=0.3,
        block_specs=None,
        center_anchors=None,
        width_anchors=None,
        proposal_width_min=64.0,
        proposal_width_max=1024.0,
        topk_pairs=4,
        pair_temperature=1.0,
        pair_score_scale=1.0,
        pair_weight_fn="softmax",
        gene_global_scale=0.3,
        kmer_k=6,
    ):
        super().__init__()
        self.router_mode = router_mode
        self.operator_rank = operator_rank
        self.topk_pairs = topk_pairs
        self.pair_temperature = pair_temperature
        self.pair_score_scale = pair_score_scale
        self.pair_weight_fn = pair_weight_fn
        self.gene_global_scale = gene_global_scale

        H = hidden_dim
        self.gene_backbone = GeneTokenBackbone(vocab_size=4 ** kmer_k + 1, hidden_dim=H, dropout=dropout)
        self.atom_enc = AtomEncoder(hidden_dim=H, dropout=dropout)
        self.pharma_ext = PharmacophoreExtractor(hidden_dim=H, num_slots=operator_rank)

        if router_mode == "block_sparse":
            self.router = BlockSparsePairRouter(
                gene_max_len=gene_max_len,
                hidden_dim=H,
                operator_rank=operator_rank,
                dropout=dropout,
                block_specs=block_specs,
            )
        elif router_mode == "proposal_anchor":
            self.router = ProposalAnchorPairRouter(
                gene_max_len=gene_max_len,
                hidden_dim=H,
                operator_rank=operator_rank,
                dropout=dropout,
                center_anchors=center_anchors,
                width_anchors=width_anchors,
                width_min=proposal_width_min,
                width_max=proposal_width_max,
            )
        else:
            raise ValueError(f"unknown router_mode: {router_mode}")

        self.classifier = nn.Sequential(
            nn.Linear(H * 2 + operator_rank, H),
            nn.LayerNorm(H),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(H, 1),
        )

    def forward(self, gene_ids, x, edge_index, edge_attr, num_nodes_list):
        gene_tokens, gene_global, valid_mask, valid_tokens = self.gene_backbone(gene_ids)
        B, _, H = gene_tokens.shape
        device = gene_tokens.device

        batch_idx = torch.repeat_interleave(
            torch.arange(B, device=device),
            torch.tensor(num_nodes_list, device=device),
        )
        atom_h = self.atom_enc(x, edge_index, edge_attr)
        pharma_emb, atom_scores = self.pharma_ext(atom_h, batch_idx, B)

        pair_repr, pair_scores, item_meta = self.router(
            gene_tokens, gene_global, valid_mask, valid_tokens, pharma_emb
        )
        num_items = pair_scores.size(-1)
        flat_scores = pair_scores.reshape(B, -1)
        flat_repr = pair_repr.reshape(B, -1, H)
        flat_valid = item_meta["block_valid"].reshape(B, -1)

        k = min(self.topk_pairs, flat_scores.size(1))
        topk_scores, topk_idx = torch.topk(flat_scores, k=k, dim=-1)
        topk_valid = torch.gather(flat_valid, 1, topk_idx)
        topk_scores = topk_scores.masked_fill(~topk_valid, -1e4)
        pair_weight_logits = topk_scores * (self.pair_score_scale / self.pair_temperature)
        pair_weights = apply_weight_fn(pair_weight_logits, self.pair_weight_fn, dim=-1)
        pair_weights = pair_weights * topk_valid.to(pair_weights.dtype)
        pair_weights = pair_weights / pair_weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        topk_repr = torch.gather(flat_repr, 1, topk_idx.unsqueeze(-1).expand(-1, -1, H))
        h_pair = (pair_weights.unsqueeze(-1) * topk_repr).sum(dim=1)

        topk_slots = torch.div(topk_idx, num_items, rounding_mode="floor")
        topk_items = topk_idx % num_items
        slot_strength = torch.zeros(B, self.operator_rank, device=device, dtype=pair_weights.dtype)
        slot_strength.scatter_add_(1, topk_slots, pair_weights)

        feat = torch.cat([gene_global * self.gene_global_scale, h_pair, slot_strength], dim=-1)
        logits = self.classifier(feat).squeeze(-1)

        aux = {
            "pair_scores": pair_scores,
            "pair_weights": pair_weights,
            "pair_weight_logits": pair_weight_logits,
            "topk_scores": topk_scores,
            "topk_idx": topk_idx,
            "topk_slots": topk_slots,
            "topk_items": topk_items,
            "topk_valid": topk_valid,
            "slot_strength": slot_strength,
            "item_names": item_meta["names"],
            "atom_scores": atom_scores,
            "router_mode": self.router_mode,
        }
        if item_meta["center"] is not None:
            center_flat = item_meta["center"].reshape(B, -1)
            width_flat = item_meta["width"].reshape(B, -1)
            aux["topk_centers"] = torch.gather(center_flat, 1, topk_idx)
            aux["topk_widths"] = torch.gather(width_flat, 1, topk_idx)
        return logits, aux


def drop_edges(edge_index, edge_attr, drop_prob):
    if drop_prob <= 0 or edge_index.numel() == 0:
        return edge_index, edge_attr
    keep = torch.rand(edge_index.size(1), device=edge_index.device) >= drop_prob
    if keep.sum() == 0:
        keep[torch.randint(0, keep.numel(), (1,), device=edge_index.device)] = True
    return edge_index[:, keep], edge_attr[keep]


def mask_atom_features(x, mask_prob):
    if mask_prob <= 0:
        return x
    out = x.clone()
    mask = torch.rand(out.size(0), device=out.device) < mask_prob
    out[mask] = 0
    return out


def mask_gene_spans(gene_ids, mask_prob, span_len, num_spans):
    if mask_prob <= 0 or span_len <= 0 or num_spans <= 0:
        return gene_ids
    out = gene_ids.clone()
    B, _ = out.shape
    for b in range(B):
        if torch.rand((), device=out.device) >= mask_prob:
            continue
        valid_len = int(out[b].ne(0).sum().item())
        if valid_len <= 1:
            continue
        span = min(span_len, valid_len)
        for _ in range(num_spans):
            start = int(torch.randint(0, max(valid_len - span + 1, 1), (1,), device=out.device).item())
            out[b, start:start + span] = 0
    return out


def make_augmented_inputs(gene_ids, x, edge_index, edge_attr, args):
    aug_gene = mask_gene_spans(
        gene_ids,
        args.gene_span_mask_prob,
        args.gene_span_mask_len,
        args.gene_span_mask_num,
    )
    aug_x = mask_atom_features(x, args.atom_mask_prob)
    aug_edge_index, aug_edge_attr = drop_edges(edge_index, edge_attr, args.dropedge_prob)
    return aug_gene, aug_x, aug_edge_index, aug_edge_attr


def compute_pair_regularization(aux, args):
    device = aux["pair_weights"].device
    loss = torch.tensor(0.0, device=device)
    entropy = -(aux["pair_weights"] * torch.log(aux["pair_weights"] + 1e-8)).sum(dim=-1).mean()
    if args.lam_pair_entropy != 0:
        loss = loss - args.lam_pair_entropy * entropy
    if args.lam_pair_sharp_entropy > 0:
        loss = loss + args.lam_pair_sharp_entropy * entropy
    if args.lam_slot_balance > 0:
        mean_slot = aux["slot_strength"].mean(dim=0)
        uniform = torch.ones_like(mean_slot) / mean_slot.numel()
        loss = loss + args.lam_slot_balance * F.mse_loss(mean_slot, uniform)
    if args.lam_pair_top1_margin > 0 and aux["topk_scores"].size(1) > 1:
        top1 = aux["topk_scores"][:, 0]
        top2 = aux["topk_scores"][:, 1]
        gap = top1 - top2
        loss = loss + args.lam_pair_top1_margin * F.relu(args.pair_top1_margin_target - gap).mean()
    if args.router_mode == "proposal_anchor" and args.lam_proposal_center_div > 0 and "topk_centers" in aux:
        centers = aux["topk_centers"]
        if centers.size(1) > 1:
            pairwise = torch.abs(centers.unsqueeze(-1) - centers.unsqueeze(-2))
            tri = torch.triu(torch.ones(pairwise.size(-1), pairwise.size(-1), device=device, dtype=torch.bool), diagonal=1)
            dist = pairwise[:, tri]
            loss = loss + args.lam_proposal_center_div * F.relu(args.proposal_center_margin - dist).mean()
    return loss


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device)

    if args.block_specs:
        block_specs = args.block_specs
    else:
        block_specs = default_block_specs(args.block_preset, args.gene_max_len)

    center_anchors = parse_float_list(args.proposal_center_anchors)
    width_anchors = parse_float_list(args.proposal_width_anchors)

    train_ds = OptimizedGraphDataset(args.data_dir, args.fold, "train", args.gene_max_len, args.gene_stride, args.kmer_k)
    val_ds = OptimizedGraphDataset(args.data_dir, args.fold, "val", args.gene_max_len, args.gene_stride, args.kmer_k)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=args.num_workers, pin_memory=True)

    model = InterpretablePairAdvancedNet(
        router_mode=args.router_mode,
        gene_max_len=args.gene_max_len,
        hidden_dim=args.hidden_dim,
        operator_rank=args.operator_rank,
        dropout=args.dropout,
        block_specs=block_specs,
        center_anchors=center_anchors,
        width_anchors=width_anchors,
        proposal_width_min=args.proposal_width_min,
        proposal_width_max=args.proposal_width_max,
        topk_pairs=args.topk_pairs,
        pair_temperature=args.pair_temperature,
        pair_score_scale=args.pair_score_scale,
        pair_weight_fn=args.pair_weight_fn,
        gene_global_scale=args.gene_global_scale,
        kmer_k=args.kmer_k,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    cosine_epochs = max(args.epochs - args.warmup_epochs, 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=args.min_lr,
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler() if args.use_amp else None

    save_dir = Path(f"results_interpretable_pair_advanced/{Path(args.data_dir).name}")
    save_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    model_name = f"pair_adv_{args.router_mode}_r{args.operator_rank}_Fold{args.fold}{tag}.pt"
    model_path = save_dir / model_name

    meta = {
        "args": vars(args),
        "block_specs": block_specs,
        "proposal_center_anchors": center_anchors,
        "proposal_width_anchors": width_anchors,
    }
    with open(model_path.with_suffix(model_path.suffix + ".meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=True, indent=2)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    base_lr = args.lr
    best_auroc = 0.0
    patience_cnt = 0

    print(f"\n{'=' * 72}")
    print("  InterpretablePairAdvanced")
    print(f"  router_mode={args.router_mode} | operator_rank={args.operator_rank} topk_pairs={args.topk_pairs}")
    print(f"  pair_weight_fn={args.pair_weight_fn} pair_temperature={args.pair_temperature} "
          f"pair_score_scale={args.pair_score_scale}")
    print(f"  lr_schedule=warmup+cosine | base_lr={args.lr} min_lr={args.min_lr} warmup_epochs={args.warmup_epochs}")
    print(f"  gene_global_scale={args.gene_global_scale} | block_preset={args.block_preset}")
    print(f"  block_specs={block_specs}")
    print(f"  proposal_center_anchors={center_anchors} | proposal_width_anchors={width_anchors}")
    print(f"  dropedge={args.dropedge_prob} atom_mask={args.atom_mask_prob} "
          f"gene_span_mask={args.gene_span_mask_prob}/{args.gene_span_mask_len}x{args.gene_span_mask_num}")
    print(f"  lam_pair_sharp_entropy={args.lam_pair_sharp_entropy} "
          f"lam_pair_top1_margin={args.lam_pair_top1_margin} target={args.pair_top1_margin_target}")
    print(f"  lam_proposal_center_div={args.lam_proposal_center_div} proposal_center_margin={args.proposal_center_margin}")
    print(f"  params={n_params:,} | device={args.device}")
    print(f"{'=' * 72}\n")

    for epoch in range(args.epochs):
        if epoch < args.warmup_epochs:
            cur_lr = base_lr / 10 * (1 + 9 * epoch / max(args.warmup_epochs - 1, 1))
            set_lr(optimizer, cur_lr)
        elif epoch == args.warmup_epochs:
            set_lr(optimizer, base_lr)

        model.train()
        total_loss = total_bce = total_aug_bce = total_cons = total_reg = 0.0
        train_steps = 0
        use_second_view = args.aug_bce_scale > 0 or args.lam_consistency > 0

        for batch_idx_train, batch in enumerate(train_loader):
            if args.limit_train_batches > 0 and batch_idx_train >= args.limit_train_batches:
                break
            optimizer.zero_grad()
            x = batch["x"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_attr = batch["edge_attr"].to(device)
            gene_ids = batch["gene_ids"].to(device)
            labels = batch["label"].to(device)

            with autocast(enabled=args.use_amp):
                if use_second_view:
                    logits, aux = model(gene_ids, x, edge_index, edge_attr, batch["num_nodes_list"])
                    loss_bce = criterion(logits, labels)
                    aug_gene, aug_x, aug_edge_index, aug_edge_attr = make_augmented_inputs(gene_ids, x, edge_index, edge_attr, args)
                    aug_logits, _ = model(aug_gene, aug_x, aug_edge_index, aug_edge_attr, batch["num_nodes_list"])
                    loss_aug_bce = criterion(aug_logits, labels)
                    loss_cons = F.mse_loss(aug_logits.float(), logits.detach().float())
                    loss_reg = compute_pair_regularization(aux, args)
                    loss = loss_bce + args.aug_bce_scale * loss_aug_bce + args.lam_consistency * loss_cons + loss_reg
                else:
                    train_gene, train_x, train_edge_index, train_edge_attr = make_augmented_inputs(gene_ids, x, edge_index, edge_attr, args)
                    logits, aux = model(train_gene, train_x, train_edge_index, train_edge_attr, batch["num_nodes_list"])
                    loss_bce = criterion(logits, labels)
                    loss_aug_bce = torch.tensor(0.0, device=device)
                    loss_cons = torch.tensor(0.0, device=device)
                    loss_reg = compute_pair_regularization(aux, args)
                    loss = loss_bce + loss_reg

            if args.use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            total_bce += loss_bce.item()
            total_aug_bce += loss_aug_bce.item()
            total_cons += loss_cons.item()
            total_reg += loss_reg.item()
            train_steps += 1

        model.eval()
        all_preds, all_labels = [], []
        item_names = None
        item_hist = None
        item_weight_sum = None
        item_count = None
        slot_hist = torch.zeros(args.operator_rank)
        pair_entropy_vals = []
        pair_top1_vals = []
        pair_top2_vals = []
        pair_gap_vals = []
        center_vals = []
        width_vals = []

        with torch.no_grad():
            for batch_idx_val, batch in enumerate(val_loader):
                if args.limit_val_batches > 0 and batch_idx_val >= args.limit_val_batches:
                    break
                x = batch["x"].to(device)
                edge_index = batch["edge_index"].to(device)
                edge_attr = batch["edge_attr"].to(device)
                gene_ids = batch["gene_ids"].to(device)

                with autocast(enabled=args.use_amp):
                    logits, aux = model(gene_ids, x, edge_index, edge_attr, batch["num_nodes_list"])

                all_preds.extend(torch.sigmoid(logits).cpu().numpy())
                all_labels.extend(batch["label"].numpy())

                if item_names is None:
                    item_names = aux["item_names"]
                    item_hist = torch.zeros(len(item_names))
                    item_weight_sum = torch.zeros(len(item_names))
                    item_count = torch.zeros(len(item_names))

                top_items = aux["topk_items"].detach().cpu().reshape(-1)
                top_slots = aux["topk_slots"].detach().cpu().reshape(-1)
                top_valid = aux["topk_valid"].detach().cpu().reshape(-1).to(torch.float32)
                top_weights = aux["pair_weights"].detach().cpu().reshape(-1)
                item_hist.index_add_(0, top_items, top_valid)
                slot_hist.index_add_(0, top_slots, top_valid)
                item_weight_sum.index_add_(0, top_items, top_weights * top_valid)
                item_count.index_add_(0, top_items, top_valid)

                pair_w = aux["pair_weights"].detach().cpu()
                sorted_w = torch.sort(pair_w, dim=-1, descending=True).values
                pair_entropy_vals.append(-(pair_w * torch.log(pair_w + 1e-8)).sum(dim=-1))
                pair_top1_vals.append(sorted_w[:, 0])
                if sorted_w.size(1) > 1:
                    pair_top2_vals.append(sorted_w[:, 1])
                    pair_gap_vals.append(sorted_w[:, 0] - sorted_w[:, 1])
                if "topk_centers" in aux:
                    center_vals.append(aux["topk_centers"].detach().cpu())
                    width_vals.append(aux["topk_widths"].detach().cpu())

        auroc = roc_auc_score(all_labels, all_preds)
        auprc = average_precision_score(all_labels, all_preds)
        f1 = f1_score(all_labels, (np.array(all_preds) > 0.5).astype(int))
        if epoch >= args.warmup_epochs:
            scheduler.step()

        n = max(train_steps, 1)
        print(
            f"Ep {epoch + 1:02d} [lr={get_lr(optimizer):.2e}] | "
            f"L:{total_loss / n:.3f} "
            f"(BCE:{total_bce / n:.3f} AUG:{total_aug_bce / n:.3f} "
            f"CONS:{total_cons / n:.4f} REG:{total_reg / n:.4f}) | "
            f"VAL_AUC:{auroc:.4f} PRC:{auprc:.4f} F1:{f1:.4f}"
        )

        pair_entropy = torch.cat(pair_entropy_vals).mean().item()
        pair_top1 = torch.cat(pair_top1_vals).mean().item()
        pair_top2 = torch.cat(pair_top2_vals).mean().item() if pair_top2_vals else 0.0
        pair_gap = torch.cat(pair_gap_vals).mean().item() if pair_gap_vals else 0.0
        item_freq = item_hist / item_hist.sum().clamp(min=1.0)
        item_cond_w = item_weight_sum / item_count.clamp(min=1.0)
        slot_freq = slot_hist / slot_hist.sum().clamp(min=1.0)
        top_i = torch.argsort(item_freq, descending=True)[:min(8, len(item_names))]
        top_s = torch.argsort(slot_freq, descending=True)[:min(8, args.operator_rank)]
        item_freq_str = " ".join(f"{item_names[i]}:{item_freq[i].item():.3f}" for i in top_i.tolist())
        item_weight_str = " ".join(f"{item_names[i]}:{item_cond_w[i].item():.4f}" for i in top_i.tolist())
        slot_freq_str = " ".join(f"s{i}:{slot_freq[i].item():.3f}" for i in top_s.tolist())
        print(f"  pair_entropy:{pair_entropy:.4f} top1_w:{pair_top1:.4f} top2_w:{pair_top2:.4f} top1_gap:{pair_gap:.4f}")
        print(f"  top_items_freq: {item_freq_str}")
        print(f"  top_items_weight: {item_weight_str}")
        print(f"  top_slots_freq: {slot_freq_str}")
        if center_vals:
            center_cat = torch.cat(center_vals, dim=0)
            width_cat = torch.cat(width_vals, dim=0)
            print(f"  top_center_mean:{center_cat.mean().item():.1f} top_center_std:{center_cat.std(unbiased=False).item():.1f} "
                  f"top_width_mean:{width_cat.mean().item():.1f} top_width_std:{width_cat.std(unbiased=False).item():.1f}")

        if auroc > best_auroc:
            best_auroc = auroc
            patience_cnt = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_cnt += 1
            if patience_cnt >= args.patience:
                print(f"Early stop at epoch {epoch + 1}")
                break

    print(f"\nBest AUC: {best_auroc:.4f}  Model: {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced interpretable pair trainer")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--limit_train_batches", type=int, default=0)
    parser.add_argument("--limit_val_batches", type=int, default=0)
    parser.add_argument("--gene_max_len", type=int, default=2000)
    parser.add_argument("--gene_stride", type=int, default=1)
    parser.add_argument("--kmer_k", type=int, default=6)
    parser.add_argument("--operator_rank", type=int, default=8)

    parser.add_argument("--router_mode", type=str, default="block_sparse",
                        choices=["block_sparse", "proposal_anchor"])
    parser.add_argument("--block_preset", type=str, default="sharp9",
                        choices=["sharp9", "mixed12", "local6_prefix3"])
    parser.add_argument("--block_specs", type=parse_block_specs, default="")
    parser.add_argument("--proposal_center_anchors", type=str, default="0.18,0.50,0.82")
    parser.add_argument("--proposal_width_anchors", type=str, default="192,384,768")
    parser.add_argument("--proposal_width_min", type=float, default=64.0)
    parser.add_argument("--proposal_width_max", type=float, default=1024.0)

    parser.add_argument("--topk_pairs", type=int, default=4)
    parser.add_argument("--pair_temperature", type=float, default=0.25)
    parser.add_argument("--pair_score_scale", type=float, default=4.0)
    parser.add_argument("--pair_weight_fn", type=str, default="sparsemax",
                        choices=["softmax", "sparsemax"])
    parser.add_argument("--gene_global_scale", type=float, default=0.3)

    parser.add_argument("--dropedge_prob", type=float, default=0.0)
    parser.add_argument("--atom_mask_prob", type=float, default=0.0)
    parser.add_argument("--gene_span_mask_prob", type=float, default=0.0)
    parser.add_argument("--gene_span_mask_len", type=int, default=64)
    parser.add_argument("--gene_span_mask_num", type=int, default=1)
    parser.add_argument("--aug_bce_scale", type=float, default=0.0)
    parser.add_argument("--lam_consistency", type=float, default=0.0)

    parser.add_argument("--lam_pair_entropy", type=float, default=0.0)
    parser.add_argument("--lam_pair_sharp_entropy", type=float, default=0.01)
    parser.add_argument("--lam_slot_balance", type=float, default=0.0)
    parser.add_argument("--lam_pair_top1_margin", type=float, default=0.05)
    parser.add_argument("--pair_top1_margin_target", type=float, default=0.06)
    parser.add_argument("--lam_proposal_center_div", type=float, default=0.0)
    parser.add_argument("--proposal_center_margin", type=float, default=64.0)
    parser.add_argument("--run_tag", type=str, default="")
    args = parser.parse_args()

    if args.gene_span_mask_prob < 0 or args.gene_span_mask_prob > 1:
        raise ValueError("gene_span_mask_prob must be in [0, 1]")
    if args.dropedge_prob < 0 or args.dropedge_prob >= 1:
        raise ValueError("dropedge_prob must be in [0, 1)")
    if args.atom_mask_prob < 0 or args.atom_mask_prob > 1:
        raise ValueError("atom_mask_prob must be in [0, 1]")
    if args.pair_temperature <= 0:
        raise ValueError("pair_temperature must be > 0")
    if args.pair_score_scale <= 0:
        raise ValueError("pair_score_scale must be > 0")
    if args.min_lr < 0 or args.min_lr > args.lr:
        raise ValueError("min_lr must satisfy 0 <= min_lr <= lr")
    if args.gene_global_scale < 0:
        raise ValueError("gene_global_scale must be >= 0")
    if args.block_specs and max(e for _, e in args.block_specs) > args.gene_max_len:
        raise ValueError("block_specs cannot exceed gene_max_len")

    train(args)
