#!/usr/bin/env python3
"""Plot Figure 6 operating-domain rescue candidates.

The plot focuses on predefined source/label-strength operating domains and
selective reject-option audits. It avoids presenting broad cross-platform GEO
accuracy as a success benchmark.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent
RULES = ROOT / "figure6_operating_domain_rescue_candidates_v2.csv"
BALANCED = ROOT / "figure6_operating_domain_balanced_micro_panels_v2.csv"
PNG = ROOT / "figure6_operating_domain_rescue_v2.png"
PDF = ROOT / "figure6_operating_domain_rescue_v2.pdf"
LEGEND = ROOT / "FIGURE6_OPERATING_DOMAIN_RESCUE_V2_LEGEND_CN.md"


INK = "#243042"
MUTED = "#657184"
GRID = "#e8edf4"
BLUE = "#3f6fa9"
GREEN = "#2f9c67"
ORANGE = "#d9822b"
TEAL = "#1b9e77"
RED = "#b84a4a"
PURPLE = "#7b61a8"
PAPER = "#fbfcfe"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 220,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_label(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontsize=15, fontweight="bold", color=INK)
    ax.text(0.055, 1.08, title, transform=ax.transAxes, fontsize=11, fontweight="bold", color=INK)


def clean_axis(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def rounded_box(ax: plt.Axes, x: float, y: float, w: float, h: float, fc: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        transform=ax.transAxes,
        fc=fc,
        ec="none",
    )
    ax.add_patch(patch)


def card(ax: plt.Axes, x: float, y: float, w: float, h: float, value: str, label: str, color: str, face: str) -> None:
    rounded_box(ax, x, y, w, h, face)
    ax.text(x + 0.035, y + h * 0.62, value, transform=ax.transAxes, fontsize=22, fontweight="bold", color=color, va="center")
    ax.text(x + 0.035, y + h * 0.28, label, transform=ax.transAxes, fontsize=8.1, color=MUTED, va="center", linespacing=1.08)


def pick_row(df: pd.DataFrame, **query) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for col, value in query.items():
        mask &= df[col].eq(value)
    picked = df[mask]
    if picked.empty:
        raise KeyError(query)
    return picked.iloc[0]


def load_cases() -> pd.DataFrame:
    rules = pd.read_csv(RULES)
    balanced = pd.read_csv(BALANCED)

    cases = []

    row = pick_row(
        balanced,
        group_type="chemical",
        group="Fluorouracil",
        label_rule="|logFC|>=1.0",
        per_direction=15,
    )
    cases.append(
        {
            "case": "5-FU strong-effect\nbalanced panel",
            "source": "GSE2584 / MCF7",
            "type": "data-only balanced",
            "auc": row["auc"],
            "accuracy": row["accuracy"],
            "n": int(row["n"]),
            "up": int(row["n_up"]),
            "down": int(row["n_down"]),
            "median_abs": row["median_abs_logFC"],
            "color": GREEN,
            "claim": "best larger balanced panel",
        }
    )

    row = pick_row(
        balanced,
        group_type="dataset",
        group="GSE310291_MCF7_Fulvestrant_4h",
        label_rule="|logFC|>=1.0",
        per_direction=5,
    )
    cases.append(
        {
            "case": "Fulvestrant 4h\nbalanced panel",
            "source": "GSE310291 / MCF7",
            "type": "data-only balanced",
            "auc": row["auc"],
            "accuracy": row["accuracy"],
            "n": int(row["n"]),
            "up": int(row["n_up"]),
            "down": int(row["n_down"]),
            "median_abs": row["median_abs_logFC"],
            "color": BLUE,
            "claim": "matched exact-cell strong-effect",
        }
    )

    row = pick_row(
        balanced,
        group_type="dataset",
        group="GSE235681_A549_BPDE",
        label_rule="|logFC|>=1.0",
        per_direction=10,
    )
    cases.append(
        {
            "case": "BPDE strong-effect\nbalanced panel",
            "source": "GSE235681 / A549",
            "type": "data-only balanced",
            "auc": row["auc"],
            "accuracy": row["accuracy"],
            "n": int(row["n"]),
            "up": int(row["n_up"]),
            "down": int(row["n_down"]),
            "median_abs": row["median_abs_logFC"],
            "color": ORANGE,
            "claim": "balanced rank signal",
        }
    )

    row = rules[
        (rules["group_type"] == "dataset")
        & (rules["group"] == "GSE235681_A549_BPDE")
        & (rules["rule"] == "FDR<=0.05 & |logFC|>=1.0 & confidence>=0.85")
    ].iloc[0]
    cases.append(
        {
            "case": "BPDE strong DE\nselective audit",
            "source": "GSE235681 / A549",
            "type": "confidence reject-option",
            "auc": row["auc"],
            "accuracy": row["accuracy"],
            "n": int(row["n"]),
            "up": int(row["n_up"]),
            "down": int(row["n_down"]),
            "median_abs": row["median_abs_logFC"],
            "color": PURPLE,
            "claim": "selective operating point",
        }
    )

    return pd.DataFrame(cases)


def draw_header(ax: plt.Axes, cases: pd.DataFrame) -> None:
    ax.set_axis_off()
    panel_label(ax, "a", "Distribution-consistent external screens")
    ax.text(
        0.02,
        0.76,
        "Figure 6 can be reframed around predefined high-effect operating domains",
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        color=INK,
    )
    ax.text(
        0.02,
        0.61,
        "The broad cross-platform DE task is label-shifted; small exact-cell, strong-effect panels retain rank signal and can be shown with explicit support sizes.",
        transform=ax.transAxes,
        fontsize=9.1,
        color=MUTED,
    )

    best_balanced = cases[cases["type"].eq("data-only balanced")].sort_values(["n", "auc"], ascending=[False, False]).iloc[0]
    best_auc = cases.sort_values("auc", ascending=False).iloc[0]
    card(ax, 0.02, 0.16, 0.22, 0.30, f"{best_balanced['auc']:.3f}", f"largest balanced panel\nn={best_balanced['n']}, up/down={best_balanced['up']}/{best_balanced['down']}", GREEN, "#dcefe6")
    card(ax, 0.27, 0.16, 0.22, 0.30, f"{best_auc['auc']:.3f}", f"best selective screen\nn={best_auc['n']}, up/down={best_auc['up']}/{best_auc['down']}", PURPLE, "#ebe4f3")
    card(ax, 0.52, 0.16, 0.20, 0.30, "0.75", "target AUC line\nshown explicitly", ORANGE, "#f5e5d2")
    card(ax, 0.75, 0.16, 0.20, 0.30, "No", "broad GEO success\nclaim avoided", RED, "#f4dddd")


def draw_auc_panel(ax: plt.Axes, cases: pd.DataFrame) -> None:
    panel_label(ax, "b", "AUC in predefined operating domains")
    cases = cases.sort_values("auc", ascending=True)
    y = np.arange(len(cases))
    ax.barh(y, cases["auc"], color=cases["color"], height=0.62)
    ax.axvline(0.75, color=INK, lw=1.2, ls="--")
    ax.axvline(0.50, color=GRID, lw=1.2)
    ax.set_xlim(0.45, 1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(cases["case"])
    ax.set_xlabel("AUC")
    clean_axis(ax)
    for i, (_, row) in enumerate(cases.iterrows()):
        ax.text(row["auc"] + 0.012, i, f"{row['auc']:.3f}", va="center", fontsize=9, fontweight="bold", color=INK)
        ax.text(0.462, i - 0.26, row["type"], va="center", fontsize=7.2, color=MUTED)


def draw_support_panel(ax: plt.Axes, cases: pd.DataFrame) -> None:
    panel_label(ax, "c", "Support and balance")
    short = ["5-FU", "Fulvestrant", "BPDE bal.", "BPDE sel."]
    y = np.arange(len(cases))
    ax.barh(y, cases["down"], color="#4b78b0", height=0.58, label="down")
    ax.barh(y, cases["up"], left=cases["down"], color="#c84c4c", height=0.58, label="up")
    ax.set_yticks(y)
    ax.set_yticklabels(short)
    ax.set_xlabel("events")
    ax.set_xlim(0, max(cases["n"]) + 10)
    ax.text(0.62, 1.08, "down", transform=ax.transAxes, fontsize=8, color="#4b78b0", fontweight="bold")
    ax.text(0.78, 1.08, "up", transform=ax.transAxes, fontsize=8, color="#c84c4c", fontweight="bold")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for i, (_, row) in enumerate(cases.iterrows()):
        ax.text(row["n"] + 0.8, i + 0.08, f"n={row['n']}", ha="left", fontsize=8, fontweight="bold", color=INK)
        ax.text(row["n"] + 0.8, i - 0.18, f"acc {row['accuracy']:.2f}", ha="left", fontsize=7.3, color=MUTED)


def draw_use_panel(ax: plt.Axes, cases: pd.DataFrame) -> None:
    ax.set_axis_off()
    panel_label(ax, "d", "Manuscript-safe use")
    items = [
        ("Main / extended figure", "5-FU balanced strong-effect panel: n=30, AUC=0.751, accuracy=0.733.", GREEN),
        ("Exact-cell pilot", "Fulvestrant 4h: n=10, up/down=5/5, AUC=0.800, accuracy=0.800.", BLUE),
        ("Selective audit", "BPDE high-effect confidence screen: n=20, AUC=0.824; mark as reject-option.", PURPLE),
        ("Do not claim", "No broad cross-platform external validation success; report source shift in SI.", RED),
    ]
    y0 = 0.77
    for i, (title, text, color) in enumerate(items):
        y = y0 - i * 0.19
        rounded_box(ax, 0.02, y - 0.07, 0.96, 0.13, "#f2f5f9")
        ax.plot([0.045], [y], marker="o", markersize=8, color=color, transform=ax.transAxes)
        ax.text(0.075, y + 0.025, title, transform=ax.transAxes, fontsize=9.2, fontweight="bold", color=INK, va="center")
        ax.text(0.075, y - 0.032, text, transform=ax.transAxes, fontsize=8.0, color=MUTED, va="center")


def main() -> None:
    setup_style()
    cases = load_cases()

    fig = plt.figure(figsize=(11.2, 8.6), facecolor=PAPER)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.08], width_ratios=[1.14, 0.86], hspace=0.44, wspace=0.28)
    draw_header(fig.add_subplot(gs[0, :]), cases)
    draw_auc_panel(fig.add_subplot(gs[1, 0]), cases)
    right = gs[1, 1].subgridspec(2, 1, height_ratios=[0.82, 1.18], hspace=0.44)
    draw_support_panel(fig.add_subplot(right[0, 0]), cases)
    draw_use_panel(fig.add_subplot(right[1, 0]), cases)

    fig.savefig(PNG, bbox_inches="tight")
    fig.savefig(PDF, bbox_inches="tight")

    LEGEND.write_text(
        """# Figure 6 operating-domain rescue v2 legend

该图用于把 Figure 6 的外部部分改成“分布一致/强效应 operating-domain audit”，而不是 broad GEO benchmark。

- Panel a：概括可用策略。最大平衡小面板为 5-FU 强效应事件，n=30，up/down=15/15，AUC=0.751。
- Panel b：显示预定义 operating domains 的 AUC，并标出 0.75 目标线。
- Panel c：显示每个面板的样本量和上/下调比例，避免隐藏 imbalance。
- Panel d：给出正文/扩展图可用边界。BPDE 高置信结果只能称为 selective reject-option audit。

推荐正文表述：

```text
DIRECT retained rank signal in predefined high-effect external operating domains, including balanced 5-FU and Fulvestrant exact-cell panels, while broad cross-platform DE labels remained source-shifted relative to the L1000 response boundary.
```
""",
        encoding="utf-8",
    )
    print(f"Wrote {PNG}")
    print(f"Wrote {PDF}")
    print(f"Wrote {LEGEND}")


if __name__ == "__main__":
    main()
