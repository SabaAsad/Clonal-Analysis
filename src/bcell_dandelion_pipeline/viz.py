\
from __future__ import annotations

import logging
from pathlib import Path
from copy import copy

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy.stats import mannwhitneyu


logger = logging.getLogger(__name__)


def plot_umaps(adata: sc.AnnData, fig_dir: Path) -> None:
    """
    UMAP visualisations retained from the notebook.
    Saves figures to fig_dir.
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = str(fig_dir)

    # 1) clusters + mu_count
    try:
        sc.pl.umap(adata, color=["seurat_clusters", "mu_count"], show=False)
        plt.savefig(fig_dir / "umap_clusters_mu_count.png", dpi=300, bbox_inches="tight")
        plt.close()
    except Exception as e:
        logger.warning("UMAP plot (clusters/mu_count) failed: %s", e)

    # 2) mu_count + celltype with custom colormap
    try:
        sc.set_figure_params(figsize=[8, 8])
        reds = copy(mpl.cm.Reds)
        reds.set_under("lightgray")
        sc.pl.umap(adata, color=["mu_count", "celltype"], cmap=reds, vmin=0.00001, size=9, show=False)
        plt.savefig(fig_dir / "umap_mu_count_celltype.png", dpi=300, bbox_inches="tight")
        plt.close()
    except Exception as e:
        logger.warning("UMAP plot (mu_count/celltype) failed: %s", e)


def make_shm_isotype_plots(adata_obs: pd.DataFrame, fig_dir: Path) -> dict:
    """
    Reproduces SHM / isotype plots from the notebook.
    Returns a dict with summary stats (p-value, means).
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = adata_obs.copy()

    required_cols = {"productive_VDJ", "locus_status", "celltype", "treatment", "sample_id", "c_call_B_VDJ", "mu_count"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for SHM plots: {sorted(missing)}")

    # remove unproductive BCRs
    productive = df[(df["productive_VDJ"] == "T") | (df["productive_VDJ"] == "T|T")]
    productive = productive[productive["locus_status"].isin(["IGH + IGK", "IGH + IGL", "IGH + Extra VJ"])]

    # GC only, exclude naive treatment and no-contig
    productive_gc = productive[
        (productive["celltype"] == "GC")
        & (productive["treatment"] != "Naive")
        & (productive["sample_id"] != "No_contig")
    ]

    # subset used for stats
    columns_subset = productive_gc[["sample_id", "treatment", "isotype", "mu_count_VDJ", "mu_count_VJ"]].copy()

    # Main isotype plot (strip + violin)
    plt.figure(figsize=(20, 10))
    plt.box(False)
    plt.axhline(0, color="black", linewidth=1)
    plt.axvline(-0.5, color="black", linewidth=1)

    for isotype, color in zip(
        ["IGHM", "IGHG2B", "IGHG3", "IGHG2C", "IGHG1", "IGHA"],
        ["red", "#ff13f0", "#00fff0", "#0000ff", "#66f1c2", "#00f0ff"],
    ):
        df_per_isotype = productive_gc[productive_gc["c_call_B_VDJ"] == isotype]
        sns.stripplot(
            data=df_per_isotype,
            x="sample_id",
            y="mu_count",
            hue="treatment",
            order=["D10", "D14", "D21", "D28", "D35", "D42"],
            hue_order=["Saline", "Artesunate", "Naive"],
            palette=[color] * 2,
            jitter=0.3,
            linewidth=0.5,
            alpha=0.6,
            marker="o",
            size=10,
            edgecolor="#373737",
            dodge=True,
        )

    ax1 = sns.violinplot(
        x="sample_id",
        y="mu_count",
        data=productive_gc,
        hue="treatment",
        order=["D10", "D14", "D21", "D28", "D35", "D42"],
        hue_order=["Saline", "Artesunate", "Naive"],
        linewidth=1.5,
        dodge=True,
        palette={"Saline": "#E3E5E5", "Artesunate": "#8E8E8E", "Naive": "#8E8E8E"},
    )

    handles, labels = ax1.get_legend_handles_labels()
    if len(handles) >= 5:
        handles = [handles[0], handles[2]] + handles[4:]
        labels = ["IGHM", "IGHG2B", "IGHG2C", "IGHG3", "IGHG1", "IGHA"] + labels[4:]
    ax1.legend(handles, labels, bbox_to_anchor=(1.01, 0.7), loc="upper left")
    plt.tight_layout()
    plt.ylim(-1, 50)
    plt.tick_params(bottom=False)
    plt.savefig(fig_dir / "GC_SHM_isotype_oration_figure.pdf", dpi=300, bbox_inches="tight")
    plt.close()

    # Stats: Mann-Whitney U test (Saline vs Artesunate)
    group_a = columns_subset[columns_subset["treatment"] == "Saline"]["mu_count_VDJ"].dropna()
    group_b = columns_subset[columns_subset["treatment"] == "Artesunate"]["mu_count_VDJ"].dropna()

    statistic, p_value = mannwhitneyu(group_a, group_b) if len(group_a) and len(group_b) else (None, None)

    # Simple violin comparing treatments
    plt.figure(figsize=(8, 6))
    sns.violinplot(x="treatment", y="mu_count_VDJ", data=columns_subset, capsize=0.1, ci="sd")
    sns.stripplot(x="treatment", y="mu_count_VDJ", data=columns_subset, color="black", size=3, jitter=True)
    plt.title("Comparison of Saline and Artesunate")
    plt.ylabel("mu_count_VDJ")
    plt.xlabel("treatment")

    if p_value is not None:
        plt.text(0, -14, f"p-value = {p_value:.4f}", ha="center")
        plt.text(1, -14, f"Mean Saline = {group_a.mean():.2f}", ha="center")
        plt.text(2, -14, f"Mean Artesunate = {group_b.mean():.2f}", ha="center")

    if len(group_a) and len(group_b):
        plt.ylim(min(group_a.min(), group_b.min()) - 7, max(group_a.max(), group_b.max()) + 7)

    plt.savefig(fig_dir / "treatment_mu_count_violin.png", dpi=300, bbox_inches="tight")
    plt.close()

    return {
        "mannwhitneyu_statistic": statistic,
        "mannwhitneyu_p_value": p_value,
        "mean_saline": float(group_a.mean()) if len(group_a) else None,
        "mean_artesunate": float(group_b.mean()) if len(group_b) else None,
        "n_saline": int(group_a.shape[0]),
        "n_artesunate": int(group_b.shape[0]),
    }
