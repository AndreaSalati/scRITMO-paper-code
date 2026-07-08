"""
Immune-cell phase inference (Fig S4) — soft-prior (k_beta) experiment.

Minimal run script split out of nb/MAMMAL/Immune/celltype_nb.ipynb: loads the
SKIN immune + AORTA macrophage cells, fits scRITMO per cell type with phi_g
anchored by a Von-Mises prior (soft mode, k_beta=2 by default), and writes the
per-cell results CSV that FIGURE_IMMUNE consumes.

Output (regime-suffixed so the three modes don't clobber each other):
  soft  (fix_phase=False, k_beta set)  -> results/immune/spliced_soft.csv      [default]
  unfix (fix_phase=False, k_beta=None) -> results/immune/spliced_unfixed.csv
  fixed (fix_phase=True)               -> results/immune/spliced.csv

The exploratory QC / per-gene-fit / desynchrony plots that lived in the notebook
moved to nb/_EXTRA_marimo/immune_extra.py (they load this CSV, they don't refit).
"""

import os
import sys as _sys
import argparse
import pickle

import numpy as np
import scanpy as sc
import pandas as pd
import scritmo as sr
import scritmo.ml as cr
from scritmo import w, rh

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO


def simplify_celltype(celltype):
    if "Macrophage" in celltype:
        return "Macrophage"
    elif "T-cell" in celltype or "NK" in celltype or "Lymphocyte" in celltype:
        return "Lymphocyte"
    elif celltype == "Dendritic":
        return "Dendritic"
    else:
        return "Other"


def main(fix_phase=False, k_beta=2.0, kill_amps=False):
    # A non-None k_beta means "soft" mode: phi_g is unfixed (refit) but anchored
    # to the reference template by a Von-Mises prior of concentration k_beta.
    if k_beta is not None:
        fix_phase = False
    if not fix_phase and k_beta is not None:
        suffix = "_soft"
    elif not fix_phase:
        suffix = "_unfix"
    else:
        suffix = ""
    out_name = {"": "spliced", "_soft": "spliced_soft", "_unfix": "spliced_unfixed"}[
        suffix
    ]
    # kill_amps=False is the standard regime; mark its outputs so they don't clobber
    # the older kill_amps=True results (matches the sim '_nokillamps' convention).
    if not kill_amps:
        suffix += "_nokillamps"
        out_name += "_nokillamps"
    print(
        f"phase regime: {'fixed' if fix_phase else ('soft (k_beta=%g)' % k_beta if k_beta is not None else 'unfix')}"
        f"  ->  results/immune/{out_name}.csv"
    )

    data_path = REPO + "data/"
    results_path = REPO + "results/immune/"

    # --- Load + combine (SKIN immune + AORTA macrophage) ---
    adata = sc.read_h5ad(data_path + "SKIN/adata_immune_only.h5ad")
    adata = adata[adata.obs["celltype"] != "?"]

    adata_aorta = sc.read_h5ad(data_path + "AORTA/concatenated.h5ad")
    adata_aorta = adata_aorta[adata_aorta.obs["celltype"] == "Macrophage"]
    adata_aorta.obs["celltype"] = "Aorta Macrophage"
    adata = adata.concatenate(adata_aorta)

    ccg = np.intersect1d(sr.ccg, adata.var_names)
    ccounts = np.array(adata[:, ccg].layers["spliced"].sum(1)).squeeze()
    print("number of cells ", adata.n_obs)
    print("median counts per cell ", np.median(adata.obs.n_counts))

    # keep only cells with non-zero circadian counts
    adata = adata[ccounts > 0, :].copy()
    ext_phase = adata.obs.ZTmod.values * w
    ccounts = ccounts[ccounts > 0]

    params_g_ref = sr.Beta(data_path + "params_g/ccg_zhang_context.csv")
    ccg = params_g_ref.index
    params_g_ref = params_g_ref.loc[ccg, :].copy()

    adata.obs["simple_celltype"] = [
        simplify_celltype(ct) for ct in adata.obs["celltype"]
    ]

    celltypes = adata.obs["celltype"].values
    ctu = np.unique(celltypes)

    # --- Fit each cell type (soft phi_g) ---
    cmodels = {}
    for ct in ctu:
        mask = celltypes == ct
        n_cells = np.sum(mask)
        print(f"\n {ct} with {n_cells} cells \n")

        if n_cells < 500:
            n_epochs, batch_size = 1200, 32
        else:
            n_epochs, batch_size = 600, 128

        (cmodel, losses, mad_epochs) = cr.warmup_and_train(
            adata[mask],
            params_g=params_g_ref,
            context=adata.obs["celltype"].values[mask],
            context_mode="none",
            fix_phase=fix_phase,
            k_beta=k_beta,
            batch_size=batch_size,
            n_epochs=n_epochs,
            true_phase=ext_phase[mask],
            n_theta=24,
            n_theta_post=100,
            kill_amps=kill_amps,
        )
        cmodels[ct] = cmodel

    # --- Per-cell results dataframe (same columns FIGURE_IMMUNE reads) ---
    df_res_list = []
    for ct in ctu:
        mask = celltypes == ct
        cmodel = cmodels[ct]
        post_mode = cmodel.post_mode_c
        post_std = cmodel.post_std_c

        # gauge-aligned MAE (allow_flip=True: refit phi_g can land in the mirror gauge)
        phi_aligned, best_mad = sr.optimal_shift(
            post_mode, ext_phase[mask], allow_flip=True
        )
        cad = sr.circular_deviation(ext_phase[mask], phi_aligned, period=2 * np.pi) * rh

        df_res = pd.DataFrame()
        df_res["true_phase"] = ext_phase[mask]
        df_res["context"] = ct
        df_res["simple_context"] = simplify_celltype(ct)
        df_res["pred_phase"] = phi_aligned
        df_res["post_std_c"] = post_std * rh
        df_res["MAE"] = cad
        df_res["ccounts"] = ccounts[mask]
        df_res["sample_name"] = adata.obs["sample_name"].values[mask]
        df_res_list.append(df_res)

    df_res_spliced = pd.concat(df_res_list, axis=0)
    df_res_spliced["mode"] = "spliced"
    df_res_spliced.to_csv(results_path + out_name + ".csv")

    # cmodels kept for downstream desync / extra plots
    with open(results_path + f"cmodels{suffix}.pkl", "wb") as f:
        pickle.dump(cmodels, f)

    print(f"\n SUCCESS -> {results_path}{out_name}.csv \n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Immune soft-prior phase inference.")
    parser.add_argument(
        "--k-beta",
        "--k_beta",
        dest="k_beta",
        type=float,
        default=2.0,
        help="Von-Mises phase-prior concentration (default 2.0 = soft). "
        "Pass --fix-phase for a hard-clamped run instead.",
    )
    parser.add_argument(
        "--fix-phase",
        "--fix_phase",
        dest="fix_phase",
        action="store_true",
        help="Hard-clamp phi_g (fixed mode) and write results/immune/spliced.csv.",
    )
    parser.add_argument(
        "--unfix-phase",
        "--unfix_phase",
        dest="unfix_phase",
        action="store_true",
        help="Fully free phi_g (no prior) -> results/immune/spliced_unfixed.csv.",
    )
    parser.add_argument(
        "--kill-amps",
        dest="kill_amps",
        action="store_true",
        default=False,
        help="Zero the template harmonics before training (old behaviour). Default is "
        "False (standard regime): keep the template amplitudes; outputs get a "
        "'_nokillamps' suffix so they don't clobber the older kill_amps=True results.",
    )
    parser.add_argument(
        "--no-kill-amps",
        dest="kill_amps",
        action="store_false",
        help="Explicit form of the default: keep template amplitudes (kill_amps=False).",
    )
    args = parser.parse_args()
    _k_beta = None if (args.fix_phase or args.unfix_phase) else args.k_beta
    main(fix_phase=args.fix_phase, k_beta=_k_beta, kill_amps=args.kill_amps)
