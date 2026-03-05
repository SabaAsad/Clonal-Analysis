# B-cell clonal analysis (Dandelion pipeline)

A reproducible B-cell clonal analysis pipeline using **Dandelion** + **Scanpy**, exported and cleaned from the original Jupyter notebook.

## What’s in this repo

- `scripts/run_pipeline.py` — main runnable pipeline (recommended)
- `src/bcell_dandelion_pipeline/` — modular pipeline + visualisation code
- `scripts/pipeline_from_notebook.py` — faithful export of the notebook (cell-by-cell)
- `notebooks/B_cell_clonal_analysis_dandelion_pipeline_clean.ipynb` — the cleaned notebook version (kept for exploration/figures)

> **Note on big data:** this repo is set up so `data/` and `outputs/` are ignored by git. Do **not** commit large `.h5ad` files.

## Expected input layout

Place your large inputs locally under `./data`:

```
data/
  D10/
    sample_feature_bc_matrix.h5
    dandelion/filtered_contig_dandelion.tsv
  D14/
    sample_feature_bc_matrix.h5
    dandelion/filtered_contig_dandelion.tsv
  ...
  large_data_new_barcode.csv
```

## Install

Create a fresh environment (conda or venv) and install:

```bash
pip install -r requirements.txt
```

## Run the pipeline

From the repo root:

```bash
python scripts/run_pipeline.py \
  --data-dir data \
  --metadata-csv data/large_data_new_barcode.csv \
  --output-dir outputs \
  --samples D10 D14 D21 D28 D35 D42
```

Outputs:
- `outputs/airr.tsv`
- `outputs/mutation_large_bcell_adata_vdj.h5ad`
- `outputs/antibody_bcr_seq_mutation_large_bcell_adata_vdj.csv`
- figures in `outputs/figures/`

## Notes

- If your metadata-to-barcode mapping differs, edit `load_metadata()` in `src/bcell_dandelion_pipeline/pipeline.py`.
- If your UMAP columns have different names, use `ensure_umap_embedding_from_obs()` accordingly.

