"""
smFISH desynchrony experiment (Fig 2 / S2).

Minimal run script split out of nb/smFISH/smFISH_run.ipynb: loads the
Dex-synchronised SABER-FISH time series, fits scRITMO with the Zhang reference
under a soft Von-Mises prior (k_beta=5, the published value — k_beta=2 was tried for
harmonisation but its weaker prior lets phi_g refit too freely, dropping sigma_data
below the technical floor at ZT 18/29 and punching sigma_bio holes), and
writes the per-cell results, the fitted cmodel, and the desynchrony decomposition
that FIGURE_CELLS_FISH / FIGURE_CELLS_S consume.

Standard regime: fix_phase=False, k_beta=2, kill_amps=False (the default). Outputs get a
'_nokillamps' suffix so they don't clobber the older published run (k_beta=5).

Outputs (results/smFISH/):
  smFISH_results2_nokillamps.csv   per-cell phases / MAE
  smFISH_cmodel_nokillamps.pkl     fitted model
  desync_nokillamps.csv            sigma_data / sigma_tech / sigma_bio vs time  (write was
                                   commented in the notebook; activated here)

Exploratory plots (gene barplot, MAE-vs-time box, desync timecourse) moved to
nb/_EXTRA_marimo/smfish_extra.py.
"""

import argparse
import os
import sys as _sys
import pickle

import numpy as np
import anndata
import pandas as pd
import torch
import scritmo as sr
import scritmo.ml as cr
from scritmo import w

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

# the second day the cells are less synchronised; the first timepoint (ZT<=6) is
# excluded as in the published run.
USE_ONLY_DAY1 = False
EXCLUDE_FIRST_TIMEPOINT = True
K_BETA = 5.0  # published value; k_beta=2 punched sigma_bio holes (see docstring)
N_THETA = 48
N_EPOCHS = 500
NOKILL = "_nokillamps"  # kill_amps=False (warmup default); marks outputs vs the old run


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--rao",
        action="store_true",
        help="use the analytic Cramér–Rao technical floor (phase-stratified, R1-4) "
        "for the desync decomposition; writes desync_rao_<phase>.csv (the default "
        "simulation-twin desync.csv is not overwritten)",
    )
    ap.add_argument(
        "--rao-phase",
        dest="rao_phase",
        choices=["map", "ext_time"],
        default="map",
        help="per-cell CRB phase: 'map' (phase-stratified, the fix) or 'ext_time'",
    )
    args = ap.parse_args()

    data_path = REPO + "data/smFISH/"
    result_path = REPO + "results/smFISH/"

    adata = anndata.read_h5ad(data_path + "smFISH.h5ad")
    adata.obs["celltype"] = "smFISH"
    if USE_ONLY_DAY1:
        adata = adata[adata.obs["day"] == 1, :]
    if EXCLUDE_FIRST_TIMEPOINT:
        adata = adata[adata.obs.ZT > 6, :]

    adata.obs["ccounts"] = adata.X.sum(axis=1)
    adata.layers["spliced"] = adata.X.copy()

    ZT = adata.obs.ZT.values
    ext_phase = ZT * w
    genes = adata.var_names
    area = adata.obs.Area.values  # area-corrected library size

    par_zhang = cr.get_ccg_pars()
    par_zhang = par_zhang.loc[genes]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    library_size_vec = area

    cmodel, losses, mad_epochs = cr.warmup_and_train(
        adata=adata,
        params_g=par_zhang,
        context=adata.obs["celltype"].values,
        context_mode="none",
        fix_phase=False,
        counts=library_size_vec,
        true_phase=ext_phase,
        n_epochs=N_EPOCHS,
        n_theta=N_THETA,
        device=device,
        n_theta_post=100,
        k_beta=K_BETA,
    )

    res_df = cmodel.create_results_df(adata=adata, ext_phase=ext_phase)
    res_df["true_phase"] = ext_phase
    res_df["ext_time_hours"] = ZT

    res_df.to_csv(result_path + f"smFISH_results2{NOKILL}.csv")
    with open(result_path + f"smFISH_cmodel{NOKILL}.pkl", "wb") as f:
        pickle.dump(cmodel, f)

    # --- desynchrony decomposition (sigma_data / sigma_tech / sigma_bio) ---
    # default = simulation twin (sigma_tech_method='simulation'); --rao swaps in the analytic
    # Cramér–Rao phase-stratified floor and writes a separate file (twin desync.csv untouched).
    desync_df = cmodel.estimate_phase_desynchrony(
        adata=adata,
        ext_phase=ext_phase,
        context_col="celltype",
        sample_col="ZT",
        n_cells=1000,
        n_epochs_training=100,
        library_size_vec=library_size_vec,
        # seed=5,
        device=device,
        sigma_tech_method=("cramer_rao" if args.rao else "simulation"),
        rao_phase=args.rao_phase,
        # circular mean (not point estimate) for the simulated twin's population means
        # -> better-matched technical floor at synchronized timepoints (avoids sigma_tech
        # overshooting sigma_data and forcing sigma_bio to 0/NaN there).
        use_circular_mean=True,
        n_sim_runs=5,
    )
    out_name = (f"desync_rao_{args.rao_phase}" if args.rao else "desync") + NOKILL
    desync_df.to_csv(result_path + out_name + ".csv")

    print(f"\n SUCCESS -> {result_path}{{smFISH_results2{NOKILL},{out_name}}}.csv \n")


if __name__ == "__main__":
    main()
