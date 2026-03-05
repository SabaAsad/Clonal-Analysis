\
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import dandelion as ddl


logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    project_root: Path
    data_dir: Path
    output_dir: Path
    fig_dir: Path
    metadata_csv: Path
    samples: List[str]

    @staticmethod
    def from_args(
        project_root: Path,
        data_dir: Path,
        output_dir: Path,
        metadata_csv: Path,
        samples: Iterable[str],
    ) -> "PipelineConfig":
        project_root = project_root.resolve()
        data_dir = data_dir.resolve()
        output_dir = output_dir.resolve()
        fig_dir = output_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        return PipelineConfig(
            project_root=project_root,
            data_dir=data_dir,
            output_dir=output_dir,
            fig_dir=fig_dir,
            metadata_csv=metadata_csv.resolve(),
            samples=list(samples),
        )


def load_gex(samples: List[str], gex_dir: Path) -> sc.AnnData:
    """
    Load 10x Genomics gene expression (.h5) for multiple samples and concatenate.

    Expected layout:
        {gex_dir}/{SAMPLE}/sample_feature_bc_matrix.h5
    """
    adata_list = []
    for sample in samples:
        h5_path = gex_dir / sample / "sample_feature_bc_matrix.h5"
        logger.info("Reading GEX: %s", h5_path)
        ad = sc.read_10x_h5(str(h5_path), gex_only=True)
        ad.obs["sampleid"] = sample
        ad.obs_names = [f"{sample}_{bc}" for bc in ad.obs_names]
        ad.var_names_make_unique()
        adata_list.append(ad)

    if len(adata_list) == 1:
        adata = adata_list[0]
    else:
        adata = adata_list[0].concatenate(*adata_list[1:])

    # cleave trailing "-#" suffix (from concatenate)
    adata.obs_names = [str(x).split("-")[0] for x in adata.obs_names]
    return adata


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    """
    Load metadata and add 'New_Col' IDs to match adata.obs_names.

    This follows the logic in the original notebook:
    - metadata has columns with suffixes "1".."6" indicating D10..D42
    """
    logger.info("Reading metadata: %s", metadata_csv)
    metadata = pd.read_csv(metadata_csv, index_col=0)

    new_col = []
    for x, _ in metadata.T.iteritems():
        # Match trailing sample number -> day label
        if x and x[-1].isdigit():
            suffix = x[-1]
            base = x[:-2]  # remove "_<n>" (assumes last two chars are like "_1")
            mapping = {
                "1": "D10",
                "2": "D14",
                "3": "D21",
                "4": "D28",
                "5": "D35",
                "6": "D42",
            }
            if suffix in mapping:
                new_col.append(f"{mapping[suffix]}_{base}")
            else:
                new_col.append("Fail")
        else:
            new_col.append("Fail")

    metadata["New_Col"] = new_col
    metadata.index = metadata["New_Col"]
    metadata.index.names = ["ID"]
    return metadata


def align_and_annotate(adata: sc.AnnData, metadata: pd.DataFrame) -> sc.AnnData:
    """
    Subset adata to metadata IDs and attach metadata to adata.obs.
    """
    keep = metadata.index.tolist()
    missing = sorted(set(keep) - set(adata.obs_names))
    if missing:
        logger.warning("Metadata contains %d IDs not found in adata.obs_names (showing first 10): %s",
                       len(missing), missing[:10])

    present = [x for x in keep if x in adata.obs_names]
    adata = adata[present].copy()
    adata.obs = metadata.loc[present].copy()
    return adata


def load_bcr_contigs(samples: List[str], vdj_dir: Path) -> pd.DataFrame:
    """
    Load Dandelion filtered contigs for multiple samples and concatenate.

    Expected layout:
        {vdj_dir}/{SAMPLE}/dandelion/filtered_contig_dandelion.tsv
    """
    bcr_files = []
    for sample in samples:
        tsv_path = vdj_dir / sample / "dandelion" / "filtered_contig_dandelion.tsv"
        logger.info("Reading BCR contigs: %s", tsv_path)
        bcr_files.append(pd.read_csv(str(tsv_path), sep="\t"))
    bcr = pd.concat(bcr_files, ignore_index=True)
    bcr.reset_index(inplace=True, drop=True)
    return bcr


def run_dandelion_clonotyping(
    bcr: pd.DataFrame,
    adata: sc.AnnData,
    output_dir: Path,
    productive_only: bool = True,
) -> Tuple[ddl.Dandelion, sc.AnnData]:
    """
    Filter contigs, find clones, transfer clone info to AnnData, and persist key outputs.
    """
    logger.info("Running ddl.pp.filter_contigs (productive_only=%s)", productive_only)
    vdj, ad = ddl.pp.filter_contigs(
        bcr,
        adata,
        library_type="ig",
        filter_rna=False,
        productive_only=productive_only,
    )

    # optional: versions for reproducibility
    try:
        ddl.logging.print_versions()
    except Exception:
        logger.info("Could not print dandelion versions (non-fatal).")

    logger.info("Updating Dandelion object (update_plus)")
    vdj.update_plus()

    # Save AIRR for downstream tools
    airr_path = output_dir / "airr.tsv"
    logger.info("Writing AIRR: %s", airr_path)
    vdj.write_airr(str(airr_path))

    logger.info("Finding clones")
    ddl.tl.find_clones(vdj)

    logger.info("Updating metadata (retrieve + split/sum mu_count)")
    vdj.update_metadata(
        retrieve=[
            "mu_count",
            "sequence_id",
            "sequence",
            "sequence_alignment",
            "germline_alignment",
            "sequence_alignment_aa",
            "locus",
            "fwr1_aa",
            "fwr2_aa",
            "fwr3_aa",
            "fwr4_aa",
            "cdr1_aa",
            "cdr2_aa",
            "cdr3_aa",
        ]
    )
    vdj.update_plus()
    vdj.update_metadata(retrieve=["mu_count"], retrieve_mode="split and sum")

    logger.info("Transferring clone information to AnnData")
    ddl.tl.transfer(ad, vdj)  # includes singletons

    return vdj, ad


def ensure_umap_embedding_from_obs(adata: sc.AnnData, umap1_col: str = "UMAP_1", umap2_col: str = "UMAP_2") -> sc.AnnData:
    """
    If UMAP columns exist in adata.obs, copy them into adata.obsm['X_umap'] for Scanpy plots.
    """
    if umap1_col in adata.obs.columns and umap2_col in adata.obs.columns:
        adata.obsm["X_umap"] = adata.obs[[umap1_col, umap2_col]].to_numpy()
        logger.info("Set adata.obsm['X_umap'] from obs columns (%s, %s).", umap1_col, umap2_col)
    else:
        logger.warning("UMAP obs columns not found (%s, %s). Scanpy UMAP plots may fail.", umap1_col, umap2_col)
    return adata


def save_outputs(adata: sc.AnnData, output_dir: Path) -> None:
    """
    Save key outputs produced in the notebook.
    """
    # Export obs for antibody design / sequence selection
    obs_csv = output_dir / "antibody_bcr_seq_mutation_large_bcell_adata_vdj.csv"
    logger.info("Writing obs CSV: %s", obs_csv)
    adata.obs.to_csv(obs_csv)

    # Save AnnData
    h5ad_path = output_dir / "mutation_large_bcell_adata_vdj.h5ad"
    logger.info("Writing h5ad: %s", h5ad_path)
    adata.write_h5ad(str(h5ad_path))
