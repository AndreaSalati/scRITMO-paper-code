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
from scritmo.ml.analysis_utils import (
    create_results_dataframe,
    aggregate_real_results,
    aggregate_simulated_results,
    desync_results,
)
import argparse
import sys as _sys

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO


def main(set_type, fix_phase=True, k_beta=None, kill_amps=False):
    # A non-None k_beta means "soft" mode: phi_g is unfixed (refit) but anchored
    # to the reference template by a Von-Mises prior of concentration k_beta.
    # Soft therefore implies fix_phase=False regardless of the flag passed in.
    if k_beta is not None:
        fix_phase = False

    main_path = REPO
    data_path = main_path + "data/"
    result_path = main_path + "results/liver_set/"

    # suffix to keep the three phase regimes from clobbering each other's outputs:
    #   fixed (fix_phase=True)                 -> ""        hard-pinned phi_g
    #   unfix (fix_phase=False, k_beta=None)   -> "_unfix"  fully free phi_g
    #   soft  (fix_phase=False, k_beta set)    -> "_soft"   refit phi_g + Von-Mises prior
    if not fix_phase and k_beta is not None:
        suffix = "_soft"
    elif not fix_phase:
        suffix = "_unfix"
    else:
        suffix = ""
    # kill_amps=False is the standard regime; mark its outputs so they don't clobber
    # the older kill_amps=True ("_soft") results (matches the sim '_nokillamps' convention).
    suffix += "" if kill_amps else "_nokillamps"
    print(
        f"phase regime: {'fixed' if fix_phase else ('soft (k_beta=%g)' % k_beta if k_beta is not None else 'unfix')}"
        f", kill_amps={kill_amps}  ->  output suffix '{suffix}'"
    )

    adata = sc.read_h5ad(data_path + "MEGA_data2.h5ad")
    adata = adata[adata.obs["new_celltype"] == "Hepatocyte"].copy()
    # remove "?" from celltype annotations

    # Remove cells with duplicated obs_names (index)
    adata = adata[~adata.obs.index.duplicated(keep=False)].copy()
    print(f"After removing duplicated obs_names: {adata.shape}")

    adata = adata[adata.obs.new_celltype != "?"].copy()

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
    # adata = adata[ccounts > 0, :].copy()
    ext_phase = adata.obs.ZTmod.values * w
    # ccounts = ccounts[ccounts > 0]

    # params_g_ref = cr.get_ccg_pars()
    params_g_ref = sr.Beta(data_path + "params_g/ccg_zhang_context.csv")

    celltypes = adata.obs["new_celltype"].values
    ctu = np.unique(celltypes)

    # barplots
    ccounts = np.array(adata[:, ccg].layers["spliced"].sum(1)).squeeze()
    ccounts_u = np.array(adata[:, ccg].layers["unspliced"].sum(1)).squeeze()
    adata.obs["Circadian Counts"] = ccounts
    adata.obs["Circadian Counts Unspliced"] = ccounts_u

    ctp_org = adata.obs.celltype_organ
    ctp_org_u = adata.obs.celltype_organ.unique()

    # RUN
    context_col = "organ_ncelltype"
    context_celltype = adata.obs[context_col]
    context_celltype_u = adata.obs[context_col].unique()

    base_par_path = "/home/maxine/Documents/andrea/context_repo/data/params_g/LIVER/"

    ct = "LIVER_Hepatocyte"
    mask = context_celltype == ct
    organ = ct.split("_")[0]
    celltype = ct.split("_")[1:]
    celltype = "_".join(celltype)
    n_cells = np.sum(mask)
    print(f"\n{ct} with {n_cells} cells \n")

    if set_type == "KO_1":
        par = sr.Beta(base_par_path + "weger_KO_1.csv")
        context_mode = "none"

    if set_type == "dry":
        par = sr.Beta(base_par_path + "weger_dry.csv")
        context_mode = "none"

    elif set_type == "cedric":
        par = sr.Beta(base_par_path + "weger_cedric_list.csv")
        context_mode = "none"

    if n_cells < 500:
        n_epochs = 1200
        batch_size = 32
    elif n_cells < 3000:
        n_epochs = 600
        batch_size = 128
    else:
        n_epochs = 150
        batch_size = 128

    (cmodel, losses, mad_epochs) = cr.warmup_and_train(
        adata[mask],
        params_g=par,
        context=np.array([ct] * n_cells),
        context_mode=context_mode,
        fix_phase=fix_phase,
        k_beta=k_beta,
        batch_size=batch_size,
        n_epochs=n_epochs,
        true_phase=ext_phase[mask],
        n_theta=24,
        n_theta_post=100,
        kill_amps=kill_amps,
        fix_disp_val="gene",
    )

    n_replicates_y = {}

    # setting up the metrics median dispersion or cSTD
    disp_function = sr.cSTD
    ESTIMATOR_TYPE = "post_mode"

    df_res_list = []
    params_inferred = {}
    mads = {}
    df_desync_list = []

    cmodel.context_u = [str(cmodel.context_u[0])]

    #############
    # RES DF
    #############

    df_res = create_results_dataframe(
        cmodel,
        context_col=context_col,
        adata=adata[mask],
        ext_phase=ext_phase[mask],
        post_estimator=ESTIMATOR_TYPE,
        other_obs_cols=["organ", "organ_celltype", "celltype"],
    )

    #############
    # TECHNICAL DESYNCHRONIZATION
    #############

    df_sync = cmodel.simulate_cell_populations(
        adata[mask],
        context_col=context_col,
        n_cells=5000,
        sample_label="sample_name",
        n_epochs_training=0,
        device=cmodel.dev,
        # n_replicates=n_replicates_y[ct],
    )

    df_desync = desync_results(
        df_res,
        df_sync,
        # n_replicates=n_replicates_y[ct],
        post_estimator=ESTIMATOR_TYPE,
    )

    #############
    # STORE RESULTS
    ##############

    df_res_list.append(df_res)
    params_inferred[ct] = cmodel.get_parameter_dataframe()
    mads[ct] = np.median(df_res["MAE"].values)
    df_desync_list.append(df_desync)

    df_res = pd.concat(df_res_list, axis=0)
    df_desync = pd.concat(df_desync_list, axis=0)

    df_desync["organ"] = df_desync["context"].apply(lambda x: x.split("_")[0])
    df_desync["celltype"] = df_desync["context"].apply(
        lambda x: "_".join(x.split("_")[1:])
    )

    # save results
    df_res.to_csv(result_path + f"{set_type}{suffix}_run.csv")
    df_desync.to_csv(result_path + f"{set_type}{suffix}_desync_run.csv")
    with open(result_path + f"params_{set_type}{suffix}.pkl", "wb") as f:
        pickle.dump(params_inferred, f)

    print("\n\n SUCCESS \n\n")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Run MEGA separate analysis.")
    parser.add_argument(
        "--set_type",
        type=str,
        default="KO_1",
        choices=["KO_1", "cedric", "dry"],
        help="Type of gene set to use (default: zero)",
    )
    parser.add_argument(
        "--unfix-phase",
        dest="unfix_phase",
        action="store_true",
        help="If set, train with fix_phase=False (phi_g fully free, no prior). "
        "Outputs get a '_unfix' suffix so they don't overwrite the fixed-phase run.",
    )
    parser.add_argument(
        "--k-beta",
        "--k_beta",
        dest="k_beta",
        type=float,
        default=None,
        help="Von-Mises phase-prior concentration. If set, phases are automatically "
        "unfixed (fix_phase=False) and refit under this prior. Outputs get a '_soft' "
        "suffix. Recommended soft value: 2.0.",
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
    main(
        args.set_type,
        fix_phase=not args.unfix_phase,
        k_beta=args.k_beta,
        kill_amps=args.kill_amps,
    )
