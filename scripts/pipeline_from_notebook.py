"""
B-cell clonal analysis pipeline (exported from Jupyter notebook)

This script is a cleaned export of the original analysis notebook.
It expects large input files to live under ./data (not committed to git).
"""


# ------------------------------------------------------------------------------
# # B cell clonal analysis pipeline (Dandelion)
# This notebook runs an end-to-end BCR/VDJ clonal analysis workflow with **Dandelion** and keeps the original visualisations (UMAP + SHM/isotype plots).
# ------------------------------------------------------------------------------


# --- Imports ---
import os
import sys
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
import scanpy as sc
import anndata
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
import scipy.stats
import dandelion as ddl

warnings.filterwarnings("ignore")

# Optional: print package versions for reproducibility
ddl.logging.print_versions()

# --- Project configuration (edit these paths for your machine) ---
PROJECT_ROOT = Path.cwd()

# Put large files under ./data (ignored by Git)
DATA_DIR = PROJECT_ROOT / "data"

# Assumes each sample folder (e.g., D10, D14, ...) lives inside DATA_DIR
GEX_DIR = DATA_DIR
VDJ_DIR = DATA_DIR

# Metadata table used to align barcodes / add annotations
METADATA_CSV = DATA_DIR / "large_data_new_barcode.csv"

# Outputs (safe to commit if small; recommended to ignore if large)
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("PROJECT_ROOT:", PROJECT_ROOT)
print("DATA_DIR:", DATA_DIR)
print("OUTPUT_DIR:", OUTPUT_DIR)


# ------------------------------------------------------------------------------
# ## 1) Load gene expression (GEX) data
# ------------------------------------------------------------------------------

#Import the GEX data

samples = ['D10', 'D14', 'D21', 'D28', 'D35', 'D42']

adata_list = []

for sample in samples:
    adata = sc.read_10x_h5(str(GEX_DIR / sample / 'sample_feature_bc_matrix.h5'), gex_only=True)
    adata.obs['sampleid'] = sample
    # rename cells to sample id + barcode
    adata.obs_names = [str(sample)+'_'+str(j) for j in adata.obs_names]
    adata.var_names_make_unique()
    adata_list.append(adata)
adata = adata_list[0].concatenate(adata_list[1:])
# rename the obs_names again, this time cleaving the trailing -#
adata.obs_names = [str(j).split('-')[0] for j in adata.obs_names]
adata


# ------------------------------------------------------------------------------
# ## 2) Load metadata and align barcodes
# ------------------------------------------------------------------------------

## Importing Gene expression large b cell data pre-processed by Ollie
## Load metadata
metadata = pd.read_csv(METADATA_CSV, index_col=0)

metadata

#making the id columns same for both adata and metadata
new_col=[]
for x,i in metadata.T.iteritems():
    if x[-1]=="1":
        y="D10_"+x[:-2]
        new_col.append(y)
    elif x[-1]=="2":
        y="D14_"+x[:-2]
        new_col.append(y)
    elif x[-1]=="3":
        y="D21_"+x[:-2]
        new_col.append(y)
    elif x[-1]=="4":
        y="D28_"+x[:-2]
        new_col.append(y)
    elif x[-1]=="5":
        y="D35_"+x[:-2]
        new_col.append(y)
    elif x[-1]=="6":
        y="D42_"+x[:-2]
        new_col.append(y)
    else:
        new_col.append("Fail")

metadata["New_Col"] = new_col  
print(metadata)

metadata.index = metadata['New_Col']

metadata.index.names = ['ID']

metadata

#just keeping the pre-processed seurat object
keep = metadata.index.tolist()

adata = adata[keep]

adata.obs = metadata

adata


# ------------------------------------------------------------------------------
# ## 3) Load V(D)J contigs and run clonal analysis (Dandelion)
# ------------------------------------------------------------------------------

# first we read in the 4 bcr files
bcr_files = []

for sample in samples:
    file_location = VDJ_DIR / sample / 'dandelion' / 'filtered_contig_dandelion.tsv'
    bcr_files.append(pd.read_csv(str(file_location), sep='\t'))
bcr = pd.concat(bcr_files, ignore_index=True)
bcr.reset_index(inplace = True, drop = True)
bcr

#using filter contigs method
vdj_2, adata_2 = ddl.pp.filter_contigs(bcr, adata, library_type='ig', filter_rna=False, productive_only = True)

vdj_2

pd.crosstab(adata_2.obs['sample'], adata_2.obs['has_contig'])

vdj_2.update_plus()

vdj_2

#saving the vdj airr file out to run in R
vdj_2.write_airr(str(OUTPUT_DIR / 'airr.tsv'))

ddl.tl.find_clones(vdj_2)
vdj_2

vdj_2.update_metadata(retrieve = ['mu_count','sequence_id', 'sequence', 'sequence_alignment', 'germline_alignment', 'sequence_alignment_aa', 'locus', 'fwr1_aa', 'fwr2_aa', 'fwr3_aa', 'fwr4_aa', 'cdr1_aa', 'cdr2_aa', 'cdr3_aa'])
vdj_2.update_plus()

vdj_2.update_metadata(retrieve = ['mu_count'], retrieve_mode = "split and sum")

vdj_2

#transfering the clones ids to anndata
ddl.tl.transfer(adata_2, vdj_2) # this will include singletons.
adata_2

#adding the seurat umap embeddings to adata to keep visualisation consistent
X_umap=adata_2.obs[['UMAP_1','UMAP_2']].to_numpy()
adata_2.obsm['X_umap'] = X_umap
adata_2


# ------------------------------------------------------------------------------
# ## 4) Visualisations (UMAP + SHM/isotype plots)
# ------------------------------------------------------------------------------

#Visualizing the clusters and whether or not there’s a corresponding V(D)J receptor
sc.pl.umap(adata_2, color=['seurat_clusters','mu_count'])

#saving the object for selecting the bcr sequences for antibody design
adata_2.obs.to_csv(OUTPUT_DIR / 'antibody_bcr_seq_mutation_large_bcell_adata_vdj.csv')

adata_2.write_h5ad(str(OUTPUT_DIR / 'mutation_large_bcell_adata_vdj.h5ad'))

import matplotlib as mpl
from copy import copy
sc.set_figure_params(figsize=[8, 8])

reds = copy(mpl.cm.Reds)
reds.set_under("lightgray")

sc.pl.umap(adata_2,
           color = ['mu_count', 'celltype'],cmap=reds, vmin=0.00001, size=9)


# ------------------------------------------------------------------------------
# ## 5) SHM analysis and statistics
# ------------------------------------------------------------------------------

# SHM graphs

df = adata_2.obs

df

# Remove unproductive BCRs
productive = df[(df['productive_VDJ'] == 'T') | (df['productive_VDJ'] == 'T|T')] 
productive = productive[productive['locus_status'].isin(['IGH + IGK', 'IGH + IGL', 'IGH + Extra VJ'])]

#Plotting the strip and violin plot in combination to look at SHM in GC B cells

productive_GC = productive[(productive['celltype'] == 'GC') & (productive['treatment'] != 'Naive')& (productive['sample_id'] != 'No_contig')]

#select the required columns

columns_subset = productive_GC[['sample_id','treatment', 'isotype','mu_count_VDJ', 'mu_count_VJ']]

print(columns_subset)


#plotting
plt.figure(figsize=(20, 10))
plt.box(False)

# Add x-axis and y-axis lines
plt.axhline(0, color='black', linewidth=1)  # Adds x-axis at y=0
plt.axvline(-0.5, color='black', linewidth=1)

# Violin plot with different fill and border colors for Saline and Artesunate
for isotype, color in zip(['IGHM', 'IGHG2B', 'IGHG3','IGHG2C', 'IGHG1', 'IGHA'], ['red', '#ff13f0', '#00fff0', '#0000ff','#66f1c2', '#00f0ff']):
    df_per_isotype = productive_GC[productive_GC['c_call_B_VDJ'] == isotype]
    sns.stripplot(data=df_per_isotype, x='sample_id', y='mu_count', hue='treatment',
                  order=['D10', 'D14', 'D21', 'D28', 'D35', 'D42'],
               hue_order=['Saline', 'Artesunate', 'Naive'],
                   palette=[color] * 2, jitter=0.3, linewidth=0.5, alpha=0.6,
                  marker='o', size= 10, edgecolor='#373737', dodge = True)
ax1 = sns.violinplot(x='sample_id', y='mu_count', data=productive_GC, hue='treatment',
               order=['D10', 'D14', 'D21', 'D28', 'D35', 'D42'],
               hue_order=['Saline', 'Artesunate', 'Naive'],
               linewidth=1.5, dodge=True, 
               palette={'Saline': '#E3E5E5', 'Artesunate': '#8E8E8E', 'Naive': '#8E8E8E'})


handles, labels = ax1.get_legend_handles_labels()
handles = [handles[0], handles[2]] + handles[4:]
labels = ['IGHM', 'IGHG2B', 'IGHG2C', 'IGHG3', 'IGHG1', 'IGHA'] + labels[4:]
ax1.legend(handles, labels, bbox_to_anchor=(1.01, 0.7), loc='upper left')
plt.tight_layout()
plt.ylim(-1, 50)
plt.tick_params(bottom=False)
plt.savefig(str(FIG_DIR / 'GC_SHM_isotype_oration_figure.pdf'), dpi=300)
plt.show()

# Statistical analysis
# Separate the groups
group_a = columns_subset[columns_subset['treatment'] == 'Saline']['mu_count']
group_b = columns_subset[columns_subset['treatment'] == 'Artesunate']['mu_count']

# Perform Mann-Whitney U test
statistic, p_value = mannwhitneyu(group_a, group_b)

print(f"U-statistic: {statistic}, p-value: {p_value}")

#A p-value less than or equal to α (0.05) suggests that the result is statistically significant.
#A p-value greater than α (0.05) suggests that the result is not statistically significant.

# Plot the data
plt.figure(figsize=(8, 6))
sns.violinplot(x='treatment', y='mu_count', data=columns_subset, capsize=0.1, ci='sd')
sns.stripplot(x='treatment', y='mu_count', data=columns_subset, color='black', size=3, jitter=True)
plt.title('Comparison of Saline and Artesunate')
plt.ylabel('mu_count')
plt.xlabel('treatment')

# Add p-value and mean text below the x-axis labels
plt.text(0, -14, f"p-value = {p_value:.4f}", ha='center')
plt.text(1, -14, f"Mean Group A = {group_a.mean():.2f}", ha='center')
plt.text(2, -14, f"Mean Group B = {group_b.mean():.2f}", ha='center')
# Set y-axis limits to include all values
plt.ylim(min(group_a.min(), group_b.min()) - 7, max(group_a.max(), group_b.max()) + 7)
plt.show()
