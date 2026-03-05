\
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from bcell_dandelion_pipeline.pipeline import (
    PipelineConfig,
    align_and_annotate,
    ensure_umap_embedding_from_obs,
    load_bcr_contigs,
    load_gex,
    load_metadata,
    run_dandelion_clonotyping,
    save_outputs,
)
from bcell_dandelion_pipeline.viz import plot_umaps, make_shm_isotype_plots


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="B-cell clonal analysis pipeline using Dandelion (exported + cleaned from notebook)."
    )
    p.add_argument("--project-root", type=Path, default=Path.cwd(), help="Project root (default: cwd).")
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing sample folders.")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Where to write outputs.")
    p.add_argument("--metadata-csv", type=Path, default=Path("data/large_data_new_barcode.csv"), help="Metadata CSV.")
    p.add_argument(
        "--samples",
        nargs="+",
        default=["D10", "D14", "D21", "D28", "D35", "D42"],
        help="Sample IDs / folder names under data-dir.",
    )
    p.add_argument("--skip-viz", action="store_true", help="Skip plotting steps.")
    p.add_argument("--log-level", default="INFO", help="Logging level (INFO, DEBUG, WARNING).")
    return p


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s: %(message)s")

    cfg = PipelineConfig.from_args(
        project_root=args.project_root,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        metadata_csv=args.metadata_csv,
        samples=args.samples,
    )

    gex_dir = cfg.data_dir
    vdj_dir = cfg.data_dir

    # 1) Load GEX + metadata and align
    adata = load_gex(cfg.samples, gex_dir)
    metadata = load_metadata(cfg.metadata_csv)
    adata = align_and_annotate(adata, metadata)

    # 2) Load VDJ contigs and run Dandelion clonotyping
    bcr = load_bcr_contigs(cfg.samples, vdj_dir)
    vdj, adata2 = run_dandelion_clonotyping(bcr=bcr, adata=adata, output_dir=cfg.output_dir, productive_only=True)

    # 3) Ensure UMAP embedding and save outputs
    adata2 = ensure_umap_embedding_from_obs(adata2, umap1_col="UMAP_1", umap2_col="UMAP_2")
    save_outputs(adata2, cfg.output_dir)

    # 4) Plots
    if not args.skip_viz:
        plot_umaps(adata2, cfg.fig_dir)

        try:
            stats = make_shm_isotype_plots(adata2.obs, cfg.fig_dir)
            # also write stats
            stats_path = cfg.output_dir / "stats_summary.json"
            import json
            stats_path.write_text(json.dumps(stats, indent=2))
        except Exception as e:
            logging.warning("SHM/isotype plots skipped due to error: %s", e)


if __name__ == "__main__":
    main()
