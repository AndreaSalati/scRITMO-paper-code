"""
3T3 FLASH-seq phase inference (Fig 2 / S2).

Minimal run script split out of nb/3T3/run_new.ipynb: loads the FLASH-seq 3T3
Rev-Erba-Venus dataset, fits scRITMO with the Zhang reference under a soft
Von-Mises prior (k_beta=2), and writes the inferred phases + fitted cmodel that
FIGURE_CELLS_FISH / FIGURE_CELLS_S consume.

Standard regime: fix_phase=False, k_beta=2, kill_amps=False (the default). Outputs get a
'_nokillamps' suffix so they don't clobber the older kill_amps=True results.

Outputs (results/unsync_cells/3T3/):
  phases_nokillamps.csv    per-cell MAP phase (post_mode)
  cmodel_nokillamps.pkl    fitted model (the figure loads this and derives everything else)

The exploratory analysis in the notebook (Nr1d1 protein<->RNA correlation, the
CHIRAL comparison, the second unspliced fix_phase=True fit) moved to
nb/_EXTRA_marimo/flash_3t3_extra.py.
"""

import os
import sys as _sys
import pickle

import numpy as np
import scanpy as sc
import pandas as pd
import torch
import scritmo as sr
from scritmo.ml import warmup_and_train

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

K_BETA = 2.0
N_THETA = 48
N_EPOCHS = 1200
NOKILL = "_nokillamps"  # kill_amps=False (warmup default); marks outputs vs the old run


def main():
    data_path = REPO + "data/tmp_3t3/circadian_yfp.h5ad"
    par_path = REPO + "data/params_g/"
    result_path = REPO + "results/unsync_cells/3T3/"

    adata = sc.read_h5ad(data_path)
    adata = adata[:, ~adata.var_names.duplicated()]
    Nc = adata.n_obs

    # Zhang reference template (drop mitochondrial genes), restricted to measured genes
    params_g = sr.Beta(par_path + "ccg_zhang_context.csv")
    params_g = params_g[~params_g.index.str.startswith("mt-")]
    genes = np.intersect1d(adata.var_names, params_g.index)
    params_g = params_g.loc[genes]

    read_counts = adata.X.sum(1).squeeze()
    counts = read_counts
    context = np.ones(Nc)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cmodel, losses, mad_epochs, data_c, _ = warmup_and_train(
        adata,
        params_g.copy(),
        context=context,
        context_mode="none",
        fix_phase=False,
        noise_model="nb",
        batch_size=128,
        n_epochs=N_EPOCHS,
        counts=counts,
        kill_amps=False,
        init_mean=True,
        n_theta=N_THETA,
        k_beta=K_BETA,
        return_data=True,
    )

    _ = cmodel.get_inferred_phases(data_c)
    post_mode_c = cmodel.post_mode_c

    post_mode_c_series = pd.Series(post_mode_c, index=adata.obs.index)
    post_mode_c_series.to_csv(result_path + f"phases{NOKILL}.csv")
    with open(result_path + f"cmodel{NOKILL}.pkl", "wb") as f:
        pickle.dump(cmodel, f)

    print(f"\n SUCCESS -> {result_path}{{phases{NOKILL}.csv, cmodel{NOKILL}.pkl}} \n")


if __name__ == "__main__":
    main()
