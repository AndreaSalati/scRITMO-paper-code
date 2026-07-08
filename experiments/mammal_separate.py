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
import gc
import sys as _sys

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO


# ----------------------------------------------------------------------------
# GPU-memory guard (ported from Heart_snRNAseq/scripts/run_ALL_separate.py)
# The posterior log-likelihood tensor scales as (n_theta x n_cells x n_genes);
# for big gene sets / large cell types the full-population pass blows past GPU
# memory, so posteriors are computed in cell chunks sized so one
# (n_theta, chunk, n_genes) tensor stays ~0.5 GB.
# ----------------------------------------------------------------------------
# Posterior grid for the FINAL per-cell phase inference (post_mode_c -> pred_phase
# -> MAE). This runs on CPU: warmup_and_train moves the model + data to CPU before
# get_inferred_phases(n_theta=n_theta_post), so the grid size does NOT affect GPU
# memory (training keeps its own n_theta=24 on GPU). 100 matches every sibling
# experiment (liver_sets/droso_separate/immune/smfish/tempo all use 100); the old
# value of 24 quantized Fig 3 phases to a 1 h lattice. The chunk helper still sizes
# (n_theta x chunk x n_genes) for the CPU tensor, so it shrinks the chunk to match.
N_THETA_POST = 100
_CHUNK_ELEMS = 1.2e8


def posterior_cell_chunk(n_genes, n_theta=N_THETA_POST):
    """Cells per posterior chunk so (n_theta x chunk x n_genes) stays bounded."""
    return max(128, int(_CHUNK_ELEMS / (n_theta * max(n_genes, 1))))


def free_gpu():
    """Release a finished cell type's GPU footprint before the next one."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(set_type, desync_only=False, fix_phase=True, k_beta=None, kill_amps=False):

    # A non-None k_beta means "soft" mode: phi_g is unfixed (refit) but anchored
    # to the reference template by a Von-Mises prior of concentration k_beta.
    # Soft therefore implies fix_phase=False regardless of the flag passed in.
    if k_beta is not None:
        fix_phase = False

    main_path = REPO
    data_path = main_path + "data/"
    plot_path = main_path + "plot/separate/"
    result_path = main_path + "results/separate/"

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
    # remove "?" from celltype annotations
    adata = adata[adata.obs["new_celltype"] != "?"]
    adata = adata[~adata.obs["new_celltype"].str.contains("NK")].copy()
    print(adata.shape)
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
    model_file_path = result_path + f"{set_type}{suffix}_cmodels.pkl"

    if desync_only:
        print(f"Loading existing models from {model_file_path}...")
        with open(model_file_path, "rb") as f:
            cmodels = pickle.load(f)

    else:
        cmodels = {}
        for ct in context_celltype_u:
            # for ct in ["SKIN_Dendritic"]:

            mask = context_celltype == ct
            organ = ct.split("_")[0]
            celltype = ct.split("_")[1:]
            celltype = "_".join(celltype)
            n_cells = np.sum(mask)
            print(f"\n{ct} with {n_cells} cells \n")

            if set_type == "big":
                try:
                    par = cr.get_params_g(
                        organ, celltype, fname_list="gene_set_BIG_withImmune.json"
                    )
                    context_mode = "none"
                except:
                    continue

            elif set_type == "ccg":
                par = params_g_ref.copy()
                context_mode = "none"

            elif set_type == "zero":
                par = cr.get_params_g(
                    organ, celltype, fname_list="gene_set_BIG_withImmune.json"
                )
                context_mode = "disp_only"

            elif set_type == "ccg_zero":
                par = cr.get_params_g(
                    organ, celltype, fname_list="gene_set_BIG_withImmune.json"
                )
                context_mode = "disp_only"
                ccg = np.intersect1d(params_g_ref.index, par.index)
                par = par.loc[ccg].copy()

            if n_cells < 500:
                n_epochs = 1200
                batch_size = 32
            elif n_cells < 3000:
                n_epochs = 600
                batch_size = 128
            else:
                n_epochs = 150
                batch_size = 128

            try:
                chunk = posterior_cell_chunk(par.shape[0])
                cmodel, losses, mad_epochs = cr.warmup_and_train(
                    adata[mask],
                    params_g=par,
                    context=np.array([ct] * n_cells),
                    context_mode=context_mode,
                    fix_phase=fix_phase,
                    k_beta=k_beta,
                    batch_size=batch_size,
                    n_epochs=n_epochs,
                    # true_phase=None on purpose -> skips the per-epoch
                    # full-population posterior diagnostic (which OOMs on big
                    # gene sets / large cell types). The real MAE is computed
                    # afterwards by create_results_dataframe from ext_phase.
                    true_phase=None,
                    n_theta=24,
                    n_theta_post=N_THETA_POST,
                    kill_amps=kill_amps,
                    fix_disp_val="gene",
                    posterior_cell_chunk=chunk,
                )

                cmodels[ct] = cmodel

            except Exception as e:
                print(f"Skipping {ct}: Training failed with error: {e}")
                # Optional: cmodels[ct] = None # To keep track of failures
                continue
            finally:
                free_gpu()

        with open(model_file_path, "wb") as f:
            pickle.dump(cmodels, f)
        print("Models saved.")

    n_replicates_y = {}

    for ct in context_celltype_u:
        if "AORTA" in ct:
            n_replicates_y[ct] = 3
        else:
            n_replicates_y[ct] = None

    # setting up the metrics median dispersion or cSTD
    disp_function = sr.cSTD
    ESTIMATOR_TYPE = "post_mode"

    df_res_list = []
    params_inferred = {}
    mads = {}
    df_desync_list = []

    # iterate over a static key list so we can drop each model from the dict
    # (and its GPU footprint) the moment its results are computed
    for ct in list(cmodels.keys()):

        print(f"\n{ct}\n")
        mask = context_celltype == ct
        cmodel = cmodels[ct]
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

        df_desync = cmodel.estimate_phase_desynchrony(
            adata=adata[mask],
            ext_phase=ext_phase[mask],
            context_col=context_col,
            n_sim_runs=20,
            n_epochs_training=0,
            # the simulation posterior runs on a 100-point grid (not N_THETA_POST),
            # so size the chunk for n_theta=100 to keep the tensor within budget
            posterior_cell_chunk=posterior_cell_chunk(cmodel.Ng, n_theta=100),
        )

        #############
        # STORE RESULTS
        ##############

        df_res_list.append(df_res)
        params_inferred[ct] = cmodel.get_parameter_dataframe()
        mads[ct] = np.median(df_res["MAE"].values)
        df_desync_list.append(df_desync)

        # release this cell type's GPU memory before the next one
        del cmodels[ct], cmodel
        free_gpu()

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
        default="zero",
        choices=["zero", "big", "ccg", "ccg_zero"],
        help="Type of gene set to use (default: zero)",
    )
    parser.add_argument(
        "--desync_only",
        action="store_true",
        help="If set, only compute desynchrony using existing models.",
    )
    parser.add_argument(
        "--unfix-phase",
        dest="unfix_phase",
        action="store_true",
        help="If set, train with fix_phase=False (φ_g fully free, no prior). "
        "Outputs get a '_unfix' suffix so they don't overwrite the fixed-phase run.",
    )
    parser.add_argument(
        "--k-beta",
        "--k_beta",
        dest="k_beta",
        type=float,
        default=None,
        help="Von-Mises prior concentration anchoring φ_g to the reference (soft mode). "
        "If set, phases are automatically unfixed (fix_phase=False) and refit under this "
        "prior. Outputs get a '_soft' suffix. Recommended soft value: 2.0.",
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
