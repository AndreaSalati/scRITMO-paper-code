"""
3T3 FLASH-seq genome-wide rhythmic-gene table (feeds Fig 2 panel E).

Split out of nb/3T3/genome_explor.ipynb (the cells that build `par_gw`). It takes
the per-cell phases inferred by experiments/flash_3t3.py, fits every measured gene
with a single-harmonic NB GLM at those phases, keeps the rhythmic ones
(`quick_filtering(min_mean=-12)`) and flags the clock genes (`is_ccg`).

The resulting table is what FIGURE_CELLS_panelE_goterm.py reads to draw the polar
amplitude/phase scatter (Enrichr pathway categories + clock reference).

Standard regime: reads the kill_amps=False cmodel; output gets a matching
'_nokillamps' suffix so it does not clobber the older kill_amps=True table.

Input  (results/unsync_cells/3T3/):
  cmodel_nokillamps.pkl          fitted model from flash_3t3.py (-> post_mode_c)
Output (results/unsync_cells/3T3/):
  3t3_flash_rgenes_nokillamps.csv  per-gene phase/amp/r2/is_ccg for rhythmic genes
"""

import os
import sys as _sys
import pickle
import functools

import numpy as np
import scanpy as sc
import torch
import scritmo as sr
from scritmo import ccg

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

NOKILL = "_nokillamps"  # match the kill_amps=False cmodel produced by flash_3t3.py
MIN_MEAN = -12  # quick_filtering log-mesor floor (drops barely-expressed genes)
LAYER = "spliced"


def main():
    data_path = REPO + "data/tmp_3t3/circadian_yfp.h5ad"
    result_path = REPO + "results/unsync_cells/3T3/"

    adata = sc.read_h5ad(data_path)
    adata = adata[:, ~adata.var_names.duplicated()]

    # Load the fitted model and recover the per-cell MAP phases. Force CPU so the
    # GPU-saved tensors unpickle on any box (we only need post_mode_c, a numpy array).
    _orig_load = torch.load
    torch.load = functools.partial(_orig_load, map_location=torch.device("cpu"))
    try:
        with open(result_path + f"cmodel{NOKILL}.pkl", "rb") as f:
            cmodel = pickle.load(f)
    finally:
        torch.load = _orig_load
    post_mode_c = cmodel.post_mode_c

    # Genome-wide single-harmonic NB GLM at the inferred phases.
    rna_fit = sr.glm_gene_fit(
        adata,
        phases=post_mode_c,
        genes=None,
        layer=LAYER,
        n_jobs=-1,
        noise_model="nb",
    )
    rna_fit["r2_log"] = np.log10(rna_fit["r2"])

    # Keep the rhythmic genes and flag the clock reference set.
    par_gw = rna_fit.quick_filtering(min_mean=MIN_MEAN)
    par_gw["is_ccg"] = par_gw.index.isin(ccg)
    par_gw.index.name = "gene"
    print(
        f"genes in ccg: {par_gw['is_ccg'].sum()} out of {len(par_gw)} rhythmic genes"
    )

    out = result_path + f"3t3_flash_rgenes{NOKILL}.csv"
    par_gw.to_csv(out)
    print(f"\n SUCCESS -> {out} \n")


if __name__ == "__main__":
    main()
