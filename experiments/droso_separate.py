import numpy as np
import scanpy as sc
import pandas as pd
import scritmo as sr
import seaborn as sns
import scritmo.ml as cr
from scritmo import rh, w
from scritmo.ml import ContextModel, train_ritmo, warmup_and_train
from scritmo.ml import MI
from statannotations.Annotator import Annotator
import pickle
from scritmo.ml.analysis_utils import create_results_dataframe
import argparse
import os
import sys as _sys

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO


def main(set_type, desync_only=False, fix_phase=True, k_beta=None, kill_amps=False):
    # A non-None k_beta means "soft" mode: phi_g is unfixed (refit) but anchored
    # to the reference template by a Von-Mises prior of concentration k_beta.
    # Soft therefore implies fix_phase=False regardless of the flag passed in.
    if k_beta is not None:
        fix_phase = False

    main_path = REPO
    result_path = main_path + "results/droso/separate/"
    path = main_path + "data/DROSOPHILA/MA_2021_DRO/"
    path_params = main_path + "data/params_g/DROSOPHILA/"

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

    # Load data
    adata_full = sc.read_h5ad(path + "021225_MA_2021.h5ad")

    # Preprocessing
    adata_full.obs["celltype"] = adata_full.obs.cell_name.copy()
    adata_full.obs["ZTmod"] = adata_full.obs["ZT"].astype(float) % 24
    adata_full.layers["spliced"] = adata_full.layers["counts"].copy()
    adata_full.obs["celltype_condition"] = (
        adata_full.obs["celltype"].astype(str)
        + "_"
        + adata_full.obs["condition"].astype(str)
    )

    cellt_cond = adata_full.obs.celltype_condition.values
    cellt_cond_u = np.unique(cellt_cond)

    adata = adata_full.copy()
    library_size = adata.X.sum(axis=1).A1

    adata.layers["s_norm"] = sc.pp.normalize_total(
        adata.copy(), inplace=False, target_sum=1
    )["X"]
    adata.layers["s_norm_log1p"] = np.log1p(adata.layers["s_norm"])

    sc.pp.filter_genes(adata, min_cells=0)

    true_phase = adata.obs["ZT"].astype(float).values * w
    adata.obs["true_phase"] = true_phase
    adata.obs["ZTmod"] = adata.obs["ZT"].astype(float).values % 24

    celltype_family_map = {
        "DN1a": "DN1a",
        "DN1p": "DN1p",
        "DN1p_AstA": "DN1p",
        "DN1p_CNMa": "DN1p",
        "DN1p_CNMa_AstC": "DN1p",
        "DN1p_Rh7": "DN1p",
        "DN1p_sNPF": "DN1p",
        "DN2": "DN2",
        "LN_ITP": "LN",
        "LNd_NPF": "LNd",
        "LNd_Trissin": "LNd",
        "l-LNv": "LNv",
        "s-LNv": "LNv",
    }
    adata.obs["celltype_family"] = adata.obs["celltype"].map(celltype_family_map)

    # Set selection
    if set_type == "cedric":
        params_g = sr.Beta(path_params + "cedric_best_FULL.csv")
        params_g = params_g[params_g.index != "Pdp1"]
    elif set_type == "andrea":
        params_g = sr.Beta(path_params + "andrea_best_common.csv")
    elif set_type == "dry":
        params_g = sr.Beta(path_params + "dry_best.csv")

    par_genes = params_g.index
    ccounts = np.array(adata[:, par_genes].layers["spliced"].sum(1)).squeeze()
    adata.obs["Circadian Counts"] = ccounts
    adata.obs["pct_Circadian"] = ccounts / adata.obs.total_counts * 100

    context_col = "celltype_condition"
    good_ct_cond = cellt_cond_u
    model_file_path = f"{result_path}{set_type}{suffix}_cmodels.pkl"

    # --- Training or Loading Models ---
    if desync_only:
        print(f"Loading existing models from {model_file_path}...")
        with open(model_file_path, "rb") as f:
            cmodels = pickle.load(f)
    else:
        cmodels = {}
        for ct in good_ct_cond:
            mask = adata.obs["celltype_condition"] == ct
            n_cells = np.sum(mask)
            print(f"\n Training {ct} with {n_cells} cells \n")

            if n_cells < 500:
                n_epochs, batch_size = 2400, 32
            elif n_cells < 3000:
                n_epochs, batch_size = 1200, 128
            else:
                n_epochs, batch_size = 300, 128

            (cmodel, losses, mad_epochs) = cr.warmup_and_train(
                adata[mask],
                params_g=params_g,
                context=np.array([ct] * n_cells),
                context_mode="none",
                fix_phase=fix_phase,
                k_beta=k_beta,
                batch_size=batch_size,
                n_epochs=n_epochs,
                true_phase=true_phase[mask],
                n_theta=24,
                n_theta_post=100,
                kill_amps=kill_amps,
                fix_disp_val="gene",
                device="cpu",
            )
            cmodels[ct] = cmodel

        with open(model_file_path, "wb") as f:
            pickle.dump(cmodels, f)
        print("Models saved.")

    # --- Metrics and Desync Analysis ---
    ESTIMATOR_TYPE = "post_mode"
    df_res_list = []
    df_desync_list = []
    adata.obs["sample_name"] = adata.obs["ZTmod"].astype(int).astype(str)
    batch_col = "sample_name"

    from scritmo.ml.analysis_utils import (
        create_results_dataframe,
        desync_results,
    )

    for ct in good_ct_cond:
        if ct not in cmodels:
            continue

        print(f"Analyzing: {ct}")
        mask = adata.obs["celltype_condition"] == ct
        cmodel = cmodels[ct]
        cmodel.context_u = [str(cmodel.context_u[0])]

        # Results Dataframe
        df_res = create_results_dataframe(
            cmodel,
            context_col=context_col,
            adata=adata[mask],
            ext_phase=true_phase[mask],
            post_estimator=ESTIMATOR_TYPE,
            other_obs_cols=["condition", "celltype_condition", "celltype", batch_col],
        )

        # # Technical Desynchronization
        # df_sync = cmodel.simulate_cell_populations(
        #     adata[mask],
        #     context_col=context_col,
        #     n_cells=5000,
        #     sample_label=batch_col,
        #     n_epochs_training=100,
        #     device=cmodel.dev,
        #     n_replicates=None,
        # )

        # df_desync = desync_results(
        #     df_res,
        #     df_sync,
        #     group_cols=None,
        #     n_replicates=None,
        #     post_estimator=ESTIMATOR_TYPE,
        # )

        df_desync = cmodel.estimate_phase_desynchrony(
            adata=adata[mask],
            ext_phase=true_phase[mask],
            context_col=context_col,
            n_sim_runs=20,
            n_epochs_training=0,
        )

        df_res_list.append(df_res)
        df_desync_list.append(df_desync)

    df_res_final = pd.concat(df_res_list, axis=0)
    df_desync_final = pd.concat(df_desync_list, axis=0)

    df_res_final.to_csv(result_path + f"{set_type}{suffix}_run.csv")
    df_desync_final.to_csv(result_path + f"{set_type}{suffix}_desync_run.csv")
    print("Analysis complete and results saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MEGA separate analysis.")
    parser.add_argument(
        "--set_type",
        type=str,
        default="andrea",
        choices=["andrea", "cedric", "dry"],
        help="Type of gene set to use",
    )
    parser.add_argument(
        "--desync_only",
        action="store_true",
        help="Skip training and load existing models to run desync analysis",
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
        desync_only=args.desync_only,
        fix_phase=not args.unfix_phase,
        k_beta=args.k_beta,
        kill_amps=args.kill_amps,
    )
