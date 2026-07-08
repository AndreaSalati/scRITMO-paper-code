import numpy as np
import scanpy as sc
import anndata
import pandas as pd

import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
import torch
import scritmo as sr
from scritmo import w, rh

from scritmo import (
    compute_posterior_statistics,
    circular_deviation,
)
import os

import scritmo.ml as cr
from scritmo.ml.utils import assemble_mp, get_params_g
from scipy.stats import vonmises
import pickle
from statannotations.Annotator import Annotator

from scritmo.ml.analysis_utils import (
    create_results_dataframe,
)

from scritmo.ml.misc.tempo_wrappers import *
from scritmo import median_dispersion
import time
import traceback
import argparse
import sys as _sys

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

# ----------------------------------------------------------------------------
# OPEN DECISION (soft-prior switch) — NOT yet applied here, needs author's call.
# This script runs scRITMO (warmup_and_train, fix_phase=True below) AND TEMPO per
# cell type to benchmark accuracy + RUNTIME (time_ritmo vs time_tempo). Two points:
#   (1) It re-runs scRITMO rather than reusing experiments/mammal_separate.py — but
#       a timing benchmark inherently needs a co-located run, and this script
#       SUBSAMPLES large cell types to 1/4 (see ~line 145), so its scRITMO arm is
#       not byte-identical to the mammal run anyway.
#   (2) The published main figures are moving to soft phi_g (k_beta=2). For an
#       apples-to-apples Fig 3/S3 TEMPO panel, the scRITMO arm here should probably
#       also be soft (fix_phase=False, k_beta=2). Left as-is (fix_phase=True) until
#       the author confirms whether to (a) make this arm soft, (b) reuse mammal-soft
#       MAE + a lightweight timing-only run, or (c) keep the published fixed benchmark.
# ----------------------------------------------------------------------------


def main(set_name):
    # set_name = "big"  # "ccg" or "big"
    main_path = REPO
    data_path = main_path + "data/"
    plot_path = main_path + "plot/separate/"
    result_path = main_path + f"results/tempo/{set_name}/"
    folder_out_base = main_path + "tempo/tempo_results/"

    # change stuff from here
    adata = sc.read_h5ad(data_path + "MEGA_data2.h5ad")
    # remove "?" from celltype annotations

    # Remove cells with duplicated obs_names (index)
    adata = adata[~adata.obs.index.duplicated(keep=False)].copy()
    adata = adata[adata.obs["new_celltype"] != "?"]
    adata = adata[~adata.obs["new_celltype"].str.contains("NK")].copy()
    print(f"After removing duplicated obs_names: {adata.shape}")

    mask_immune = adata.obs.celltype == "Immune"
    adata.obs["celltype"] = adata.obs["celltype"].astype(str)
    adata.obs["celltype"][mask_immune] = adata.obs["immune_celltype"][mask_immune]

    adata = adata[adata.obs["celltype"] != "?"]

    organ_celltype = adata.obs.organ.astype(str) + "_" + adata.obs.celltype.astype(str)
    organ_celltype = [x.split("_SKIN")[0] for x in organ_celltype]
    organ_celltype = [x.split("_AORTA")[0] for x in organ_celltype]
    adata.obs["organ_celltype"] = organ_celltype

    ccg = np.intersect1d(sr.ccg, adata.var_names)
    # print median number of UMI
    print("number of cells ", adata.n_obs)
    print("median counts per cell ", np.median(adata.obs.n_counts))

    ccounts = np.array(adata[:, ccg].layers["spliced"].sum(1)).squeeze()
    # cells with zero ccounts
    zero_cc = np.where(ccounts == 0)[0]
    print(f"Number of cells with zero counts: {len(zero_cc)}")
    print(f"Number of cells with >1 ccounts: {np.sum(ccounts>1)}")

    # filter out zero ccg cells
    adata = adata[ccounts > 0, :].copy()
    ext_phase = adata.obs.ZTmod.values * w
    ccounts = ccounts[ccounts > 0]

    # params_g_ref = cr.get_ccg_pars()
    params_g_ref = sr.Beta(data_path + "params_g/ccg_zhang_context.csv")
    ccg = params_g_ref.index

    params_g_ref = params_g_ref.loc[ccg, :].copy()
    celltypes = adata.obs["celltype"].values
    ctu = np.unique(celltypes)

    # # barplots
    ccounts = np.array(adata[:, ccg].layers["spliced"].sum(1)).squeeze()
    ccounts_u = np.array(adata[:, ccg].layers["unspliced"].sum(1)).squeeze()
    adata.obs["Circadian Counts"] = ccounts
    adata.obs["Circadian Counts Unspliced"] = ccounts_u

    # Melt the columns Circadian Counts and Circadian Counts Unspliced
    df_counts_ = adata.obs[
        ["Circadian Counts", "Circadian Counts Unspliced", "celltype"]
    ]

    df_counts_ = df_counts_.melt(
        id_vars=["celltype"],
        value_vars=["Circadian Counts", "Circadian Counts Unspliced"],
        var_name="count_type",
        value_name="count",
    )

    # RUN

    context_col = "organ_ncelltype"
    context_celltype = adata.obs[context_col]
    context_celltype_u = adata.obs[context_col].unique()
    loop_over = context_celltype_u

    fix_phase = True

    cmodels = {}
    times = []

    post_estimator = "post_mode"

    df_res_list = []
    df_tempo_list = []

    failed_cts = []
    failed_msgs = {}

    for ct in loop_over:
        try:
            mask = context_celltype == ct
            organ = ct.split("_")[0]
            celltype = ct.split("_")[1:]
            celltype = "_".join(celltype)
            n_cells = np.sum(mask)
            print(f"\n {ct} with {n_cells} cells \n")

            if set_name == "ccg":
                par = params_g_ref.copy()
            else:
                par = cr.get_params_g(
                    organ, celltype, fname_list="gene_set_BIG_withImmune.json"
                )

            if n_cells > 10000:
                # Subset mask to half of the cells (randomly select half)
                idx = np.where(mask)[0]
                half_idx = np.random.choice(idx, size=len(idx) // 4, replace=False)
                mask = np.zeros_like(mask, dtype=bool)
                mask[half_idx] = True
                n_cells = np.sum(mask)

            if n_cells < 500:
                n_epochs = 1200
                batch_size = 32
            elif n_cells < 3000:
                n_epochs = 600
                batch_size = 128
            else:
                n_epochs = 150
                batch_size = 128

            # Ritmo inference
            # Measure time for warmup_and_train
            start_train = time.time()
            (cmodel, losses, mad_epochs) = cr.warmup_and_train(
                adata[mask],
                params_g=par,
                context=np.array([ct] * n_cells),
                context_mode="none",
                fix_phase=fix_phase,
                batch_size=batch_size,
                n_epochs=n_epochs,
                true_phase=ext_phase[mask],
                n_theta=24,
                n_theta_post=100,
                kill_amps=True,
                fix_disp_val="gene",
            )
            end_train = time.time()
            time_ritmo = end_train - start_train

            cmodels[ct] = cmodel
            sr.plot_dual_loss(losses, mad_epochs)
            plt.show()

            ###################
            # run tempo
            ###################
            # tempo inference
            folder_out = folder_out_base + f"{organ}/{celltype}/"
            start_tempo = time.time()
            tempo_wrapper(
                adata=adata[mask],
                folder_out=folder_out,
                params_g=par.copy(),
                fix_phase=fix_phase,
            )
            end_tempo = time.time()
            time_tempo = end_tempo - start_tempo

            # record times in a simple tabular form
            times.append(
                {"celltype": ct, "time_ritmo": time_ritmo, "time_tempo": time_tempo}
            )

            # Create RITMO results dataframe for this celltype
            cmodel.context_u = [str(cmodel.context_u[0])]
            df_res = create_results_dataframe(
                cmodel,
                context_col=context_col,
                adata=adata[mask],
                ext_phase=ext_phase[mask],
                post_estimator=post_estimator,
                other_obs_cols=["organ", "organ_celltype", "celltype"],
            )
            df_res["method"] = "RITMO"
            df_res_list.append(df_res)

            # Create TEMPO results dataframe for this celltype
            l_xc = get_cell_posterior(folder_out)
            true_phi = adata[mask].obs["ZTmod"].values * w
            par_tempo = transform_tempo_df(folder_out)

            df_res_tempo = create_tempo_results_dataframe(
                l_xc,
                adata=adata[mask],
                context_col=context_col,
                ext_phase=true_phi,
                genes=par_tempo.index,
                post_estimator=post_estimator,
                other_obs_cols=["organ", "organ_celltype", "celltype"],
            )
            df_res_tempo["method"] = "TEMPO"
            df_tempo_list.append(df_res_tempo)

            # save per-celltype concatenated comparison
            df_conc_ct = pd.concat([df_res, df_res_tempo], axis=0)
            os.makedirs(result_path, exist_ok=True)
            out_fp = os.path.join(result_path, f"{organ}_{celltype}_comparison_df.csv")
            df_conc_ct.to_csv(out_fp)
            print(f"Saved per-celltype comparison to {out_fp}")

        except Exception as e:
            tb = traceback.format_exc()
            failed_cts.append(ct)
            failed_msgs[ct] = str(e)
            # os.makedirs(result_path, exist_ok=True)
            # log_fp = os.path.join(result_path, f"failed_{ct}.log")
            # with open(log_fp, "w") as fh:
            #     fh.write(tb)
            print(f"Skipped {ct} due to error: {e}")
            continue

    # After loop: record failed celltypes and print summary
    if len(failed_cts) > 0:
        df_failed = pd.DataFrame(
            {"celltype": failed_cts, "error": [failed_msgs[c] for c in failed_cts]}
        )
        os.makedirs(result_path, exist_ok=True)
        df_failed.to_csv(os.path.join(result_path, "failed_celltypes.csv"), index=False)
        print("Celltypes that failed:", failed_cts)
    else:
        print("No celltypes failed.")

    # After loop: aggregate all celltypes and save final combined files
    if len(df_res_list) > 0:
        df_ritmo = pd.concat(df_res_list, axis=0)
    else:
        df_ritmo = pd.DataFrame()

    if len(df_tempo_list) > 0:
        df_tempo = pd.concat(df_tempo_list, axis=0)
    else:
        df_tempo = pd.DataFrame()

    df_conc = pd.concat([df_ritmo, df_tempo], axis=0)
    df_conc.to_csv(os.path.join(result_path, "comparison_df.csv"))

    time_df = pd.DataFrame(times)
    time_df.to_csv(os.path.join(result_path, "comparison_times.csv"))
    print("Saved final aggregated comparison and timing files.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run MEGA separate analysis.")
    parser.add_argument(
        "--set_name",
        type=str,
        default="big",
        choices=["big", "ccg"],
        help="Type of gene set to use (default: big)",
    )
    args = parser.parse_args()
    main(args.set_name)
