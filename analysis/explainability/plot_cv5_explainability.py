#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/home/data/jiangyun/tmp/matplotlib")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PALETTE = {
    "selected": "#B84A39",
    "random": "#3E6C8A",
    "margin": "#5A7D3A",
    "base": "#4F4A45",
}


def savefig(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    pdf = out_dir / f"{name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote: {png}")
    print(f"Wrote: {pdf}")


def prepare_long(df):
    rows = []
    specs = [
        ("gene", "gene_selected_auc_drop", "gene_random_auc_drop"),
        ("atom", "chem_selected_auc_drop", "chem_random_auc_drop"),
        ("fragment", "fragment_selected_auc_drop", "fragment_random_auc_drop"),
    ]
    if {"joint_selected_auc_drop", "joint_random_auc_drop"}.issubset(df.columns):
        specs.append(("joint_pair", "joint_selected_auc_drop", "joint_random_auc_drop"))
    for _, row in df.iterrows():
        for target, selected_col, random_col in specs:
            if pd.isna(row.get(selected_col)) or pd.isna(row.get(random_col)):
                continue
            rows.append(
                {
                    "cell": row["cell"],
                    "fold": int(row["fold"]),
                    "target": target,
                    "mask": "selected",
                    "auc_drop": row[selected_col],
                }
            )
            rows.append(
                {
                    "cell": row["cell"],
                    "fold": int(row["fold"]),
                    "target": target,
                    "mask": "random",
                    "auc_drop": row[random_col],
                }
            )
    return pd.DataFrame(rows)


def add_pass_columns(df):
    df = df.copy()
    df["gene_margin"] = df["gene_selected_auc_drop"] - df["gene_random_auc_drop"]
    df["atom_margin"] = df["chem_selected_auc_drop"] - df["chem_random_auc_drop"]
    df["fragment_margin"] = df["fragment_selected_auc_drop"] - df["fragment_random_auc_drop"]
    df["gene_pass"] = df["gene_margin"] > 0
    df["atom_pass"] = df["atom_margin"] > 0
    df["fragment_pass"] = df["fragment_margin"] > 0
    if {"joint_selected_auc_drop", "joint_random_auc_drop"}.issubset(df.columns):
        df["joint_pair_margin"] = df["joint_selected_auc_drop"] - df["joint_random_auc_drop"]
        df["joint_pair_pass"] = df["joint_pair_margin"] > 0
    return df


def plot_base_auc(df, out_dir):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sns.barplot(data=df, x="cell", y="base_auc", errorbar="sd", color=PALETTE["base"], ax=ax)
    sns.stripplot(data=df, x="cell", y="base_auc", color="white", edgecolor="black", linewidth=0.7, size=5, ax=ax)
    ax.set_ylim(max(0.0, df["base_auc"].min() - 0.08), min(1.0, df["base_auc"].max() + 0.04))
    ax.set_xlabel("Cell line")
    ax.set_ylabel("Validation AUC")
    ax.set_title("Chemical-cold validation performance by cell line")
    sns.despine(fig)
    savefig(fig, out_dir, "fig1_base_auc_by_cell")


def plot_selected_vs_random(df, out_dir):
    long_df = prepare_long(df)
    g = sns.catplot(
        data=long_df,
        x="cell",
        y="auc_drop",
        hue="mask",
        col="target",
        kind="bar",
        errorbar="sd",
        palette={"selected": PALETTE["selected"], "random": PALETTE["random"]},
        height=4.0,
        aspect=0.9,
        sharey=False,
    )
    g.set_axis_labels("Cell line", "AUC drop")
    g.set_titles("{col_name}")
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=0)
    g.fig.suptitle("Faithfulness: selected regions vs matched random controls", y=1.05)
    savefig(g.fig, out_dir, "fig2_selected_vs_random_auc_drop")


def plot_margin(df, out_dir):
    value_vars = ["gene_margin", "atom_margin", "fragment_margin"]
    if "joint_pair_margin" in df.columns:
        value_vars.append("joint_pair_margin")
    margin_df = df.melt(
        id_vars=["cell", "fold"],
        value_vars=value_vars,
        var_name="target",
        value_name="selected_minus_random_auc_drop",
    )
    margin_df["target"] = margin_df["target"].str.replace("_margin", "", regex=False)
    margin_df = margin_df.dropna(subset=["selected_minus_random_auc_drop"])
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    sns.barplot(
        data=margin_df,
        x="cell",
        y="selected_minus_random_auc_drop",
        hue="target",
        errorbar="sd",
        ax=ax,
        palette=["#7D8FA3", "#B84A39", "#C8A45D", "#6F5E9A"][: margin_df["target"].nunique()],
    )
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xlabel("Cell line")
    ax.set_ylabel("Selected - random AUC drop")
    ax.set_title("Faithfulness margin by explanation target")
    sns.despine(fig)
    savefig(fig, out_dir, "fig3_faithfulness_margin_by_cell")


def plot_pass_heatmap(df, out_dir):
    pass_cols = ["gene_pass", "atom_pass", "fragment_pass"]
    if "joint_pair_pass" in df.columns:
        pass_cols.append("joint_pair_pass")
    pass_df = df[["cell", "fold"] + pass_cols].copy()
    pass_df["fold_label"] = pass_df["cell"] + "_F" + pass_df["fold"].astype(int).astype(str)
    mat = pass_df.set_index("fold_label")[pass_cols].fillna(False).astype(int)
    fig, ax = plt.subplots(figsize=(5.2, max(4.5, 0.34 * len(mat))))
    sns.heatmap(
        mat,
        annot=True,
        fmt="d",
        cbar=False,
        cmap=sns.color_palette(["#D8C7B2", "#5A7D3A"], as_cmap=True),
        linewidths=0.5,
        linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Explanation target")
    ax.set_ylabel("Cell line / fold")
    ax.set_title("Fold-level selected > random pass matrix")
    savefig(fig, out_dir, "fig4_pass_fail_heatmap")


def write_summary_tables(df, out_dir):
    cols = [
        "base_auc",
        "gene_selected_auc_drop",
        "gene_random_auc_drop",
        "gene_margin",
        "chem_selected_auc_drop",
        "chem_random_auc_drop",
        "atom_margin",
        "fragment_selected_auc_drop",
        "fragment_random_auc_drop",
        "fragment_margin",
    ]
    if "joint_pair_margin" in df.columns:
        cols.extend(["joint_selected_auc_drop", "joint_random_auc_drop", "joint_pair_margin"])
    per_cell = df.groupby("cell")[[c for c in cols if c in df.columns]].agg(["mean", "std", "count"])
    pass_cols = ["gene_pass", "atom_pass", "fragment_pass"]
    if "joint_pair_pass" in df.columns:
        pass_cols.append("joint_pair_pass")
    pass_counts = df.groupby("cell")[pass_cols].sum().astype(int)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_cell.to_csv(out_dir / "plot_table_per_cell_mean_std.csv")
    pass_counts.to_csv(out_dir / "plot_table_pass_counts.csv")
    print(f"Wrote: {out_dir / 'plot_table_per_cell_mean_std.csv'}")
    print(f"Wrote: {out_dir / 'plot_table_pass_counts.csv'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="main_model_exp15_01/cv5_explain/cv5_explain_summary.csv")
    parser.add_argument("--out_dir", default="main_model_exp15_01/cv5_explain/figures")
    args = parser.parse_args()

    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    df = pd.read_csv(args.summary).dropna(subset=["base_auc"]).copy()
    df = add_pass_columns(df)
    out_dir = Path(args.out_dir)

    plot_base_auc(df, out_dir)
    plot_selected_vs_random(df, out_dir)
    plot_margin(df, out_dir)
    plot_pass_heatmap(df, out_dir)
    write_summary_tables(df, out_dir)


if __name__ == "__main__":
    main()
