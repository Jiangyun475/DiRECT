#!/usr/bin/env python3
"""
DIRECT legacy implementation.

Fix versus V1:
  - pair_repr is only used for proposal scoring.
  - h_g_modes is the weighted sum of raw proposal gene readouts.
  - proposal routing is mildly sharpened for ordering, not hard collapse.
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
    PerturbationOperator,
    collate_fn,
    get_lr,
    set_lr,
    set_seed,
)
from train_interpretable_pair_advanced import (
    GeneTokenBackbone,
    apply_weight_fn,
    make_augmented_inputs,
    parse_float_list,
)


def entmax15(logits: torch.Tensor, dim: int = -1, n_iter: int = 50) -> torch.Tensor:
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    half = 0.5 * shifted
    with torch.no_grad():
        half_detached = half.detach()
        tau_lo = half_detached.min(dim=dim, keepdim=True).values - 1.0
        tau_hi = half_detached.max(dim=dim, keepdim=True).values
        for _ in range(n_iter):
            tau_mid = (tau_lo + tau_hi) / 2.0
            probs = torch.clamp(half_detached - tau_mid, min=0.0).pow(2)
            too_large = probs.sum(dim=dim, keepdim=True) > 1.0
            tau_lo = torch.where(too_large, tau_mid, tau_lo)
            tau_hi = torch.where(too_large, tau_hi, tau_mid)
    probs = torch.clamp(half - tau_hi, min=0.0).pow(2)
    return probs / probs.sum(dim=dim, keepdim=True).clamp(min=1e-8)


def apply_proposal_weight_fn(logits: torch.Tensor, fn_name: str, dim: int = -1) -> torch.Tensor:
    if fn_name == "entmax15":
        return entmax15(logits, dim=dim)
    return apply_weight_fn(logits, fn_name, dim=dim)


class ProposalGeneRouter(nn.Module):
    def __init__(
        self,
        gene_max_len=2000,
        hidden_dim=128,
        operator_rank=8,
        dropout=0.3,
        center_anchors=None,
        width_anchors=None,
        width_min=96.0,
        width_max=1200.0,
        center_delta_scale=0.35,
        width_delta_scale=0.35,
        gene_attn_fn="softmax",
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
        self.gene_attn_fn = gene_attn_fn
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
        self.meta_proj = nn.Sequential(nn.Linear(2, H), nn.LayerNorm(H), nn.ReLU())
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
        self.gene_readout_norm = nn.LayerNorm(H)

        nn.init.zeros_(self.center_delta_head.weight)
        nn.init.zeros_(self.center_delta_head.bias)
        nn.init.zeros_(self.width_delta_head.weight)
        nn.init.zeros_(self.width_delta_head.bias)
        nn.init.zeros_(self.prior_gate_head.weight)
        nn.init.constant_(self.prior_gate_head.bias, -1.0)
        nn.init.zeros_(self.content_gate_head.weight)
        nn.init.constant_(self.content_gate_head.bias, -1.0)

        self.item_names = [
            f"prop_c{i}_w{j}"
            for i, _ in enumerate(self.center_anchors)
            for j, _ in enumerate(self.width_anchors)
        ]

    def forward(self, gene_tokens, gene_global, valid_mask, valid_tokens, pharma_emb):
        B, seq_len, H = gene_tokens.shape
        dtype = gene_tokens.dtype
        device = gene_tokens.device
        g0 = gene_global.unsqueeze(1).expand(-1, self.operator_rank, -1)
        slot_ctx = self.slot_ctx(torch.cat([pharma_emb, g0], dim=-1))

        center_delta = self.center_delta_scale * torch.tanh(self.center_delta_head(slot_ctx))
        center_norm = torch.sigmoid(self.anchor_center_logits + center_delta)
        center_max = valid_tokens.to(dtype).view(B, 1, 1).sub(1.0).clamp(min=1.0)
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
        attn = apply_proposal_weight_fn(scores, self.gene_attn_fn, dim=-1)
        prop_gene = self.gene_readout_norm(torch.einsum("brpl,blh->brph", attn, gene_tokens))

        meta_h = self.meta_proj(torch.stack([center_norm_flat, width_norm_flat], dim=-1))
        slot_expand = slot_ctx.unsqueeze(2).expand(-1, -1, self.num_items, -1)
        pair_feat = torch.cat([slot_expand, prop_gene, slot_expand * prop_gene, meta_h], dim=-1)
        pair_repr = self.pair_mlp(pair_feat)
        pair_scores = self.pair_score(pair_repr).squeeze(-1)
        pair_valid = valid_mask.any(dim=1, keepdim=True).expand(B, self.num_items)
        pair_scores = pair_scores.masked_fill(~pair_valid.unsqueeze(1), -1e4)
        return prop_gene, pair_scores, {
            "names": self.item_names,
            "center": centers_flat,
            "width": widths_flat,
            "valid": pair_valid.unsqueeze(1).expand(B, self.operator_rank, self.num_items),
        }


class DIRECTModel(nn.Module):
    def __init__(
        self,
        gene_max_len=2000,
        hidden_dim=128,
        operator_rank=8,
        dropout=0.3,
        center_anchors=None,
        width_anchors=None,
        proposal_width_min=96.0,
        proposal_width_max=1200.0,
        topk_proposals=3,
        proposal_temperature=0.7,
        proposal_score_scale=3.0,
        proposal_weight_fn="sparsemax",
        gene_attn_fn="softmax",
        center_delta_scale=0.35,
        width_delta_scale=0.35,
        gene_global_scale=0.3,
        block_logit_scale=0.0,
        router_condition="drug_gene",
        gene_readout_mode="proposal",
        prediction_head="operator",
        kmer_k=6,
    ):
        super().__init__()
        H = hidden_dim
        self.operator_rank = operator_rank
        self.topk_proposals = topk_proposals
        self.proposal_temperature = proposal_temperature
        self.proposal_score_scale = proposal_score_scale
        self.proposal_weight_fn = proposal_weight_fn
        self.gene_attn_fn = gene_attn_fn
        self.gene_global_scale = gene_global_scale
        self.block_logit_scale = block_logit_scale
        self.router_condition = router_condition
        self.gene_readout_mode = gene_readout_mode
        self.prediction_head = prediction_head
        self.gene_backbone = GeneTokenBackbone(vocab_size=4 ** kmer_k + 1, hidden_dim=H, dropout=dropout)
        self.atom_enc = AtomEncoder(hidden_dim=H, dropout=dropout)
        self.pharma_ext = PharmacophoreExtractor(hidden_dim=H, num_slots=operator_rank)
        self.router = ProposalGeneRouter(
            gene_max_len=gene_max_len,
            hidden_dim=H,
            operator_rank=operator_rank,
            dropout=dropout,
            center_anchors=center_anchors,
            width_anchors=width_anchors,
            width_min=proposal_width_min,
            width_max=proposal_width_max,
            center_delta_scale=center_delta_scale,
            width_delta_scale=width_delta_scale,
            gene_attn_fn=gene_attn_fn,
        )
        self.mode_norm = nn.LayerNorm(H)
        self.adaptive_mix_head = nn.Sequential(
            nn.Linear(H * 2, H),
            nn.LayerNorm(H),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(H, 1),
        )
        self.perturb_op = PerturbationOperator(H, pair_gate=False)
        self.classifier = nn.Sequential(
            nn.Linear(H * 2 + operator_rank, H),
            nn.LayerNorm(H),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(H, 1),
        )
        self.block_pair_head = nn.Sequential(
            nn.Linear(H * 3, H),
            nn.LayerNorm(H),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(H, 1),
        )

    @property
    def item_names(self):
        return self.router.item_names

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

        if self.router_condition == "drug_gene":
            router_pharma = pharma_emb
        elif self.router_condition == "gene_only":
            router_pharma = torch.zeros_like(pharma_emb)
        elif self.router_condition == "constant":
            router_pharma = torch.zeros_like(pharma_emb)
            gene_global = torch.zeros_like(gene_global)
        else:
            raise ValueError(f"unknown router_condition: {self.router_condition}")

        prop_gene, pair_scores, meta = self.router(gene_tokens, gene_global, valid_mask, valid_tokens, router_pharma)
        k = min(self.topk_proposals, pair_scores.size(-1))
        topk_scores, topk_idx = torch.topk(pair_scores, k=k, dim=-1)
        topk_valid = torch.gather(meta["valid"], 2, topk_idx)
        topk_scores = topk_scores.masked_fill(~topk_valid, -1e4)
        logits_w = topk_scores * (self.proposal_score_scale / self.proposal_temperature)
        top_gene = torch.gather(prop_gene, 2, topk_idx.unsqueeze(-1).expand(-1, -1, -1, H))
        if self.proposal_weight_fn == "adaptive_mix":
            soft_w = apply_proposal_weight_fn(logits_w, "softmax", dim=-1)
            sparse_w = apply_proposal_weight_fn(logits_w, "sparsemax", dim=-1)
            mix_ctx = torch.cat([pharma_emb, top_gene.mean(dim=2)], dim=-1)
            mix_gate = torch.sigmoid(self.adaptive_mix_head(mix_ctx))
            weights = mix_gate * sparse_w + (1.0 - mix_gate) * soft_w
        else:
            mix_gate = None
            weights = apply_proposal_weight_fn(logits_w, self.proposal_weight_fn, dim=-1)
        weights = weights * topk_valid.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        if self.gene_readout_mode == "proposal":
            h_g_modes = self.mode_norm((weights.unsqueeze(-1) * top_gene).sum(dim=2))
        elif self.gene_readout_mode == "global":
            h_g_modes = gene_global.unsqueeze(1).expand(-1, self.operator_rank, -1)
        else:
            raise ValueError(f"unknown gene_readout_mode: {self.gene_readout_mode}")
        h_g_global = h_g_modes.mean(dim=1)

        delta_h, spectrum, sigma, U = self.perturb_op(pharma_emb, h_g_modes)
        operator_logits = self.classifier(torch.cat([h_g_global * self.gene_global_scale, delta_h, spectrum], dim=-1)).squeeze(-1)
        block_pair_feat = torch.cat([pharma_emb, h_g_modes, pharma_emb * h_g_modes], dim=-1)
        block_logits = self.block_pair_head(block_pair_feat).squeeze(-1).mean(dim=1)
        pharma_global = pharma_emb.mean(dim=1)
        zero_spectrum = torch.zeros(B, self.operator_rank, device=device, dtype=h_g_global.dtype)
        concat_logits = self.classifier(torch.cat([h_g_global, pharma_global, zero_spectrum], dim=-1)).squeeze(-1)
        if self.prediction_head == "operator":
            logits = operator_logits + self.block_logit_scale * block_logits
        elif self.prediction_head == "concat_mlp":
            logits = concat_logits
        elif self.prediction_head == "block_only":
            logits = block_logits
        elif self.prediction_head == "operator_block":
            logits = operator_logits + self.block_logit_scale * block_logits
        else:
            raise ValueError(f"unknown prediction_head: {self.prediction_head}")
        top_centers = torch.gather(meta["center"], 2, topk_idx)
        top_widths = torch.gather(meta["width"], 2, topk_idx)
        return logits, spectrum, sigma, U, {
            "atom_scores": atom_scores,
            "proposal_weights": weights,
            "topk_scores": topk_scores,
            "topk_idx": topk_idx,
            "topk_valid": topk_valid,
            "topk_centers": top_centers,
            "topk_widths": top_widths,
            "spectrum": spectrum,
            "operator_logits": operator_logits,
            "block_logits": block_logits,
            "concat_logits": concat_logits,
            "adaptive_mix_gate": mix_gate,
            "item_names": self.item_names,
        }


def compute_operator_regularization(sigma, U, args):
    loss_sparse = sigma.abs().mean()
    U_n = F.normalize(U, dim=-1)
    gram = torch.bmm(U_n, U_n.transpose(1, 2))
    eye = torch.eye(U.size(1), device=U.device).unsqueeze(0)
    loss_ortho = (gram - eye).pow(2).mean()
    return args.lam_sparse * loss_sparse + args.lam_ortho_modes * loss_ortho


def parse_region_specs(text: str):
    specs = []
    if not text:
        return specs
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" not in item:
            raise ValueError(f"invalid router_align_regions item: {item}")
        start, end = item.split("-", 1)
        start = float(start)
        end = float(end)
        if end <= start:
            raise ValueError(f"router_align_regions end must be > start: {item}")
        specs.append((start, end))
    return specs


def compute_router_alignment_loss(aux, args):
    regions = parse_region_specs(args.router_align_regions)
    device = aux["proposal_weights"].device
    if not regions or args.lam_router_align <= 0:
        return torch.tensor(0.0, device=device)

    weights = aux["proposal_weights"]
    centers = aux["topk_centers"]
    widths = aux["topk_widths"].clamp(min=1.0)
    pred_start = centers - widths / 2.0
    pred_end = centers + widths / 2.0

    region_scores = []
    for start, end in regions:
        target_start = torch.tensor(start, device=device, dtype=centers.dtype)
        target_end = torch.tensor(end, device=device, dtype=centers.dtype)
        target_width = (target_end - target_start).clamp(min=1.0)
        overlap = torch.clamp(torch.minimum(pred_end, target_end) - torch.maximum(pred_start, target_start), min=0.0)
        pred_cover = overlap / widths
        target_cover = overlap / target_width
        # Geometric mean rewards real overlap while discouraging trivially broad windows.
        region_scores.append(torch.sqrt((pred_cover * target_cover).clamp(min=0.0) + 1e-8))
    score = torch.stack(region_scores, dim=-1).max(dim=-1).values
    aligned_score = (weights * score).sum(dim=-1).mean()
    return args.lam_router_align * (1.0 - aligned_score)


def compute_proposal_regularization(aux, args, epoch=0):
    device = aux["proposal_weights"].device
    weights = aux["proposal_weights"]
    entropy = -(weights * torch.log(weights + 1e-8)).sum(dim=-1).mean()
    loss = torch.tensor(0.0, device=device)
    if args.lam_proposal_sharp_entropy > 0:
        loss = loss + args.lam_proposal_sharp_entropy * entropy
    if args.lam_proposal_top1_margin > 0 and aux["topk_scores"].size(-1) > 1:
        gap = aux["topk_scores"][..., 0] - aux["topk_scores"][..., 1]
        loss = loss + args.lam_proposal_top1_margin * F.relu(args.proposal_top1_margin_target - gap).mean()
    if args.lam_center_div > 0 and aux["topk_centers"].size(-1) > 1:
        centers = aux["topk_centers"]
        pairwise = torch.abs(centers.unsqueeze(-1) - centers.unsqueeze(-2))
        tri = torch.triu(torch.ones(pairwise.size(-1), pairwise.size(-1), device=device, dtype=torch.bool), diagonal=1)
        dist = pairwise[..., tri]
        loss = loss + args.lam_center_div * F.relu(args.center_div_margin - dist).mean()
    return loss


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device)
    center_anchors = parse_float_list(args.proposal_center_anchors)
    width_anchors = parse_float_list(args.proposal_width_anchors)
    train_ds = OptimizedGraphDataset(args.data_dir, args.fold, "train", args.gene_max_len, args.gene_stride, args.kmer_k)
    val_ds = OptimizedGraphDataset(args.data_dir, args.fold, "val", args.gene_max_len, args.gene_stride, args.kmer_k)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
                            num_workers=args.num_workers, pin_memory=True)
    model = DIRECTModel(
        gene_max_len=args.gene_max_len,
        hidden_dim=args.hidden_dim,
        operator_rank=args.operator_rank,
        dropout=args.dropout,
        center_anchors=center_anchors,
        width_anchors=width_anchors,
        proposal_width_min=args.proposal_width_min,
        proposal_width_max=args.proposal_width_max,
        topk_proposals=args.topk_proposals,
        proposal_temperature=args.proposal_temperature,
        proposal_score_scale=args.proposal_score_scale,
        proposal_weight_fn=args.proposal_weight_fn,
        gene_attn_fn=args.gene_attn_fn,
        center_delta_scale=args.center_delta_scale,
        width_delta_scale=args.width_delta_scale,
        gene_global_scale=args.gene_global_scale,
        block_logit_scale=args.block_logit_scale,
        router_condition=args.router_condition,
        gene_readout_mode=args.gene_readout_mode,
        prediction_head=args.prediction_head,
        kmer_k=args.kmer_k,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs - args.warmup_epochs, 1), eta_min=args.min_lr)
    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler() if args.use_amp else None
    save_dir = Path(f"results_direct_legacy/{Path(args.data_dir).name}")
    save_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.run_tag}" if args.run_tag else ""
    model_path = save_dir / f"direct_legacy_r{args.operator_rank}_Fold{args.fold}{tag}.pt"
    with open(model_path.with_suffix(model_path.suffix + ".meta.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "center_anchors": center_anchors, "width_anchors": width_anchors}, f, indent=2)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n{'=' * 72}")
    print("  DIRECT (legacy evaluation protocol)")
    print(f"  K={args.topk_proposals} centers={center_anchors} widths={width_anchors}")
    print(f"  proposal_weight_fn={args.proposal_weight_fn} gene_attn_fn={args.gene_attn_fn}")
    print(f"  temp={args.proposal_temperature} scale={args.proposal_score_scale}")
    print(f"  center_delta_scale={args.center_delta_scale} width_delta_scale={args.width_delta_scale}")
    print(f"  aug={args.dropedge_prob}/{args.gene_span_mask_prob} center_div={args.lam_center_div}")
    print(f"  gene_global_scale={args.gene_global_scale} block_logit_scale={args.block_logit_scale}")
    print(f"  router_condition={args.router_condition} gene_readout_mode={args.gene_readout_mode} prediction_head={args.prediction_head}")
    print(f"  router_align={args.lam_router_align} regions={args.router_align_regions} warmup={args.router_align_warmup_epochs}")
    print(f"  params={n_params:,} device={args.device}")
    print(f"{'=' * 72}\n")

    base_lr = args.lr
    best_auroc = 0.0
    patience_cnt = 0
    use_second_view = args.aug_bce_scale > 0 or args.lam_consistency > 0
    for epoch in range(args.epochs):
        if epoch < args.warmup_epochs:
            set_lr(optimizer, base_lr / 10 * (1 + 9 * epoch / max(args.warmup_epochs - 1, 1)))
        elif epoch == args.warmup_epochs:
            set_lr(optimizer, base_lr)
        model.train()
        total_loss = total_bce = total_reg = total_aug = total_cons = total_align = 0.0
        train_steps = 0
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
                    logits, spectrum, sigma, U, aux = model(gene_ids, x, edge_index, edge_attr, batch["num_nodes_list"])
                    loss_bce = criterion(logits, labels)
                    aug_gene, aug_x, aug_edge_index, aug_edge_attr = make_augmented_inputs(gene_ids, x, edge_index, edge_attr, args)
                    aug_logits, _, _, _, _ = model(aug_gene, aug_x, aug_edge_index, aug_edge_attr, batch["num_nodes_list"])
                    loss_aug = criterion(aug_logits, labels)
                    loss_cons = F.mse_loss(aug_logits.float(), logits.detach().float())
                else:
                    train_gene, train_x, train_edge_index, train_edge_attr = make_augmented_inputs(gene_ids, x, edge_index, edge_attr, args)
                    logits, spectrum, sigma, U, aux = model(train_gene, train_x, train_edge_index, train_edge_attr, batch["num_nodes_list"])
                    loss_bce = criterion(logits, labels)
                    loss_aug = torch.tensor(0.0, device=device)
                    loss_cons = torch.tensor(0.0, device=device)
                loss_align = compute_router_alignment_loss(aux, args) if args.lam_router_align > 0 and epoch >= args.router_align_warmup_epochs else torch.tensor(0.0, device=device)
                loss_reg = compute_operator_regularization(sigma, U, args) + compute_proposal_regularization(aux, args, epoch) + loss_align
                loss = loss_bce + args.aug_bce_scale * loss_aug + args.lam_consistency * loss_cons + loss_reg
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
            total_reg += loss_reg.item()
            total_aug += loss_aug.item()
            total_cons += loss_cons.item()
            total_align += loss_align.item()
            train_steps += 1

        model.eval()
        all_preds, all_labels = [], []
        item_hist = torch.zeros(len(model.item_names))
        item_weight_sum = torch.zeros(len(model.item_names))
        item_count = torch.zeros(len(model.item_names))
        entropy_vals, top1_vals, top2_vals, gap_vals, center_vals, width_vals, spectrum_vals = [], [], [], [], [], [], []
        operator_logit_vals, block_logit_vals, mix_gate_vals = [], [], []
        with torch.no_grad():
            for batch_idx_val, batch in enumerate(val_loader):
                if args.limit_val_batches > 0 and batch_idx_val >= args.limit_val_batches:
                    break
                x = batch["x"].to(device)
                edge_index = batch["edge_index"].to(device)
                edge_attr = batch["edge_attr"].to(device)
                gene_ids = batch["gene_ids"].to(device)
                with autocast(enabled=args.use_amp):
                    logits, spectrum, sigma, U, aux = model(gene_ids, x, edge_index, edge_attr, batch["num_nodes_list"])
                all_preds.extend(torch.sigmoid(logits).cpu().numpy())
                all_labels.extend(batch["label"].numpy())
                idx = aux["topk_idx"].detach().cpu().reshape(-1)
                valid = aux["topk_valid"].detach().cpu().reshape(-1).to(torch.float32)
                weights = aux["proposal_weights"].detach().cpu().reshape(-1)
                item_hist.index_add_(0, idx, valid)
                item_weight_sum.index_add_(0, idx, weights * valid)
                item_count.index_add_(0, idx, valid)
                pw = aux["proposal_weights"].detach().cpu()
                sorted_w = torch.sort(pw, dim=-1, descending=True).values
                entropy_vals.append(-(pw * torch.log(pw + 1e-8)).sum(dim=-1).reshape(-1))
                top1_vals.append(sorted_w[..., 0].reshape(-1))
                if sorted_w.size(-1) > 1:
                    top2_vals.append(sorted_w[..., 1].reshape(-1))
                    gap_vals.append((sorted_w[..., 0] - sorted_w[..., 1]).reshape(-1))
                center_vals.append(aux["topk_centers"].detach().cpu().reshape(-1))
                width_vals.append(aux["topk_widths"].detach().cpu().reshape(-1))
                spectrum_vals.append(spectrum.detach().cpu().abs().reshape(-1))
                operator_logit_vals.append(aux["operator_logits"].detach().cpu().abs().reshape(-1))
                block_logit_vals.append(aux["block_logits"].detach().cpu().abs().reshape(-1))
                if aux["adaptive_mix_gate"] is not None:
                    mix_gate_vals.append(aux["adaptive_mix_gate"].detach().cpu().reshape(-1))
        auroc = roc_auc_score(all_labels, all_preds)
        auprc = average_precision_score(all_labels, all_preds)
        f1 = f1_score(all_labels, (np.array(all_preds) > 0.5).astype(int))
        if epoch >= args.warmup_epochs:
            scheduler.step()
        n = max(train_steps, 1)
        item_freq = item_hist / item_hist.sum().clamp(min=1.0)
        item_cond_w = item_weight_sum / item_count.clamp(min=1.0)
        top_i = torch.argsort(item_freq, descending=True)[:min(8, len(model.item_names))]
        item_freq_str = " ".join(f"{model.item_names[i]}:{item_freq[i].item():.3f}" for i in top_i.tolist())
        item_weight_str = " ".join(f"{model.item_names[i]}:{item_cond_w[i].item():.4f}" for i in top_i.tolist())
        entropy = torch.cat(entropy_vals).mean().item()
        top1_w = torch.cat(top1_vals).mean().item()
        top2_w = torch.cat(top2_vals).mean().item() if top2_vals else 0.0
        gap = torch.cat(gap_vals).mean().item() if gap_vals else 0.0
        centers = torch.cat(center_vals)
        widths = torch.cat(width_vals)
        spectrum_abs = torch.cat(spectrum_vals).mean().item()
        operator_logit_abs = torch.cat(operator_logit_vals).mean().item()
        block_logit_abs = torch.cat(block_logit_vals).mean().item()
        mix_gate_mean = torch.cat(mix_gate_vals).mean().item() if mix_gate_vals else 0.0
        print(
            f"Ep {epoch + 1:02d} [lr={get_lr(optimizer):.2e}] | "
            f"L:{total_loss / n:.3f} (BCE:{total_bce / n:.3f} REG:{total_reg / n:.4f} "
            f"AUG:{total_aug / n:.3f} CONS:{total_cons / n:.4f} ALIGN:{total_align / n:.4f}) | "
            f"VAL_AUC:{auroc:.4f} PRC:{auprc:.4f} F1:{f1:.4f}"
        )
        print(f"  prop_entropy:{entropy:.4f} top1_w:{top1_w:.4f} top2_w:{top2_w:.4f} top1_gap:{gap:.4f} spectrum_abs:{spectrum_abs:.4f}")
        print(f"  operator_logit_abs:{operator_logit_abs:.4f} block_logit_abs:{block_logit_abs:.4f} adaptive_mix_gate:{mix_gate_mean:.4f}")
        print(f"  center_mean:{centers.mean().item():.1f} center_std:{centers.std(unbiased=False).item():.1f} "
              f"width_mean:{widths.mean().item():.1f} width_std:{widths.std(unbiased=False).item():.1f}")
        print(f"  top_items_freq: {item_freq_str}")
        print(f"  top_items_weight: {item_weight_str}")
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
    parser = argparse.ArgumentParser(description="DIRECT legacy trainer")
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
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--limit_train_batches", type=int, default=0)
    parser.add_argument("--limit_val_batches", type=int, default=0)
    parser.add_argument("--gene_max_len", type=int, default=2000)
    parser.add_argument("--gene_stride", type=int, default=1)
    parser.add_argument("--kmer_k", type=int, default=6)
    parser.add_argument("--operator_rank", type=int, default=8)
    parser.add_argument("--proposal_center_anchors", type=str, default="0.18,0.50,0.82")
    parser.add_argument("--proposal_width_anchors", type=str, default="192,384,768")
    parser.add_argument("--proposal_width_min", type=float, default=96.0)
    parser.add_argument("--proposal_width_max", type=float, default=1200.0)
    parser.add_argument("--topk_proposals", type=int, default=3)
    parser.add_argument("--proposal_temperature", type=float, default=0.7)
    parser.add_argument("--proposal_score_scale", type=float, default=3.0)
    parser.add_argument("--proposal_weight_fn", type=str, default="sparsemax",
                        choices=["softmax", "sparsemax", "entmax15", "adaptive_mix"])
    parser.add_argument("--gene_attn_fn", type=str, default="softmax",
                        choices=["softmax", "sparsemax", "entmax15"])
    parser.add_argument("--center_delta_scale", type=float, default=0.35)
    parser.add_argument("--width_delta_scale", type=float, default=0.35)
    parser.add_argument("--gene_global_scale", type=float, default=0.3)
    parser.add_argument("--block_logit_scale", type=float, default=0.0)
    parser.add_argument("--router_condition", type=str, default="drug_gene",
                        choices=["drug_gene", "gene_only", "constant"],
                        help="drug_gene=full router; gene_only removes drug conditioning from router; constant removes drug and gene context from router")
    parser.add_argument("--gene_readout_mode", type=str, default="proposal",
                        choices=["proposal", "global"],
                        help="proposal=use selected proposal readouts; global=ignore proposal readouts and use global gene context")
    parser.add_argument("--prediction_head", type=str, default="operator",
                        choices=["operator", "concat_mlp", "block_only", "operator_block"],
                        help="operator=PerturbationOperator classifier; concat_mlp removes perturbation operator; block_only uses block pair head")
    parser.add_argument("--dropedge_prob", type=float, default=0.0)
    parser.add_argument("--atom_mask_prob", type=float, default=0.0)
    parser.add_argument("--gene_span_mask_prob", type=float, default=0.0)
    parser.add_argument("--gene_span_mask_len", type=int, default=64)
    parser.add_argument("--gene_span_mask_num", type=int, default=1)
    parser.add_argument("--aug_bce_scale", type=float, default=0.0)
    parser.add_argument("--lam_consistency", type=float, default=0.0)
    parser.add_argument("--lam_sparse", type=float, default=0.01)
    parser.add_argument("--lam_ortho_modes", type=float, default=0.1)
    parser.add_argument("--lam_proposal_sharp_entropy", type=float, default=0.0)
    parser.add_argument("--lam_proposal_top1_margin", type=float, default=0.005)
    parser.add_argument("--proposal_top1_margin_target", type=float, default=0.03)
    parser.add_argument("--lam_center_div", type=float, default=0.002)
    parser.add_argument("--center_div_margin", type=float, default=160.0)
    parser.add_argument("--lam_router_align", type=float, default=0.0)
    parser.add_argument("--router_align_regions", type=str, default="")
    parser.add_argument("--router_align_warmup_epochs", type=int, default=0)
    parser.add_argument("--run_tag", type=str, default="")
    args = parser.parse_args()
    if args.lam_router_align > 0:
        parse_region_specs(args.router_align_regions)
        if not args.router_align_regions:
            raise ValueError("--lam_router_align > 0 requires --router_align_regions")
    train(args)
