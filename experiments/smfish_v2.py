"""
smFISH desynchrony experiment, v2 (Fig 2G-H) -- R2.3 rebuttal regime.

Same dataset and same FIT as `smfish.py`; only the **desynchrony decomposition**
changes. The v1 call used `n_epochs_training=100, n_sim_runs=5`, which the R2.3
ablation showed to be the wrong configuration: the twin refit inflates the
technical floor at the late timepoints (50 h: sigma_tech 3.18 -> 3.61 h), which
collapses sigma_bio there and flattens the slope that sigma_T is derived from.

  desync config                                  sigma_w (10 h excl.)   sigma_T
  ---------------------------------------------  --------------------  --------
  v1  nep=100, n_sim_runs=5   (desync_nokillamps)        0.043           1.03 h
  v2  nep=0,   n_sim_runs=20  (this script)              0.054           1.32 h

`n_epochs_training=0` is the scritmo default; it was dropped as an ablation axis
because it costs 80x and its effect is inconsistent (see review/CLAUDE.md, "R2-3
ablation of the decomposition knobs"). This matches condition **c2** of
`review/scripts/run_fig2g_ablation.py` (simulation floor, use_circular_mean=True,
clamp_bio_variance=True), whose 20-seed result is sigma_T = 1.32 +/- 0.07 h.

WHY THE FIT IS REUSED, NOT REDONE
  FIGURE_CELLS_S panels C/D/E and FIGURE_CELLS_FISH panels A-F read only the fit
  outputs (`smFISH_results2*.csv`, `smFISH_cmodel*.pkl`); nothing there touches the
  desync table. Loading the cached `smFISH_cmodel_nokillamps.pkl` therefore
  *guarantees* that panels G and H are the only things that move. `--refit` runs
  the fit again (identical hyperparameters) and writes its own `_v2` copies.

SEEDS
  `--seeds N` repeats the decomposition with N independent `seed_sim` values. A
  seed is applied ONCE before the `n_sim_runs` inner loop, so each seed is a fresh
  independent set of `n_sim_runs` twin simulations. The spread across seeds is
  **twin-simulation jitter only** -- cells, fit and timepoints are held fixed. It
  is NOT the cell-sampling uncertainty; that comes from the end-to-end bootstrap
  in `review/scripts/run_fig2g_bootstrap.py`.

Outputs (results/smFISH/, nothing overwritten):
  desync_v2_seeds.csv     long form, one row per (seed, timepoint)
  desync_v2.csv           seed-pooled table, same schema as desync_nokillamps.csv
  smFISH_results2_v2.csv  per-cell phases; written in BOTH modes, because the figure
                          notebook reads them and they must match the desync table
  smFISH_cmodel_v2.pkl    only with --refit

REPRODUCING THIS FROM SCRATCH
  Everything downstream needs only `data/smFISH/smFISH.h5ad` plus the Clock-Reference
  template that ships with scritmo (`cr.get_ccg_pars()`). With no cached fit present,
  run with --refit:
      conda run -n torch python experiments/smfish_v2.py --refit --seeds 50
  That does the inference as well, so it is the single entry point for the whole
  panel. Default mode (no --refit) skips the ~90 s fit by loading the cached pickle,
  which is what keeps panels A-F of the figure byte-identical.

Run (~12 min on the beast GPU at the default 50 seeds; add ~90 s for --refit):
  conda run -n torch python experiments/smfish_v2.py --seeds 50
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

# --- dataset handling: identical to smfish.py ---
USE_ONLY_DAY1 = False
EXCLUDE_FIRST_TIMEPOINT = True
K_BETA = 5.0  # published value; k_beta=2 punches sigma_bio holes (see smfish.py)
N_THETA = 48
N_EPOCHS = 500

# --- desync configuration: ablation condition c2 ---
TWIN_N_EPOCHS = 0  # scritmo default; v1 used 100 -- that is the bug this fixes
N_SIM_RUNS = 20  # v1 used 5
SIGMA_TECH_METHOD = "simulation"
USE_CIRCULAR_MEAN = True
CLAMP_BIO_VARIANCE = True

FIT_SUFFIX_IN = "_nokillamps"  # the cached fit we reuse
SUFFIX = "_v2"

# columns fixed by the fit + the cells, so they are identical across seeds
FIT_COLS = ["context", "sample_name", "MAE", "post_std_c", "Data_cSTD",
            "ext_time_hours", "Data_R", "group_size"]


def load_adata(data_path):
    adata = anndata.read_h5ad(data_path + "smFISH.h5ad")
    adata.obs["celltype"] = "smFISH"
    if USE_ONLY_DAY1:
        adata = adata[adata.obs["day"] == 1, :]
    if EXCLUDE_FIRST_TIMEPOINT:
        adata = adata[adata.obs.ZT > 6, :]
    adata.obs["ccounts"] = adata.X.sum(axis=1)
    adata.layers["spliced"] = adata.X.copy()
    return adata


def fit_model(adata, ext_phase, library_size_vec, device):
    par_zhang = cr.get_ccg_pars().loc[adata.var_names]
    cmodel, _, _ = cr.warmup_and_train(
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
    return cmodel


def pool_seeds(long_df):
    """Collapse the per-seed table to one row per timepoint.

    The technical floor is averaged on the **variance** scale, matching how
    `simulate_cell_populations` already averages its `n_sim_runs` twin runs -- so
    50 seeds x 20 runs pool into a single floor estimate. sigma_bio is then
    recomputed from that pooled floor with ONE subtraction.

    Averaging the 50 already-clamped `Bio_cSTD` values instead would inherit the
    clamp's positive bias 50 times over (the clamp rectifies the negative half of
    an over-correction to 0 and keeps the positive half). `Bio_cSTD_seedmean` is
    kept alongside so the two can be compared -- the review-side ablation numbers
    are that plain mean.
    """
    rows = []
    for tp, grp in long_df.groupby("sample_name", sort=True):
        rec = {c: grp[c].iloc[0] for c in FIT_COLS if c in grp.columns}
        tech2 = float(np.mean(grp["Technical_cSTD"].to_numpy(float) ** 2))
        data2 = float(rec["Data_cSTD"]) ** 2
        bio_var = data2 - tech2
        if CLAMP_BIO_VARIANCE:
            bio_var = max(bio_var, 0.0)
        rec.update(
            Technical_cSTD=np.sqrt(tech2),
            Technical_R=float(grp["Technical_R"].mean()),
            Bio_cSTD=np.sqrt(bio_var),
            Bio_R=float(grp["Bio_R"].mean()),
            # diagnostics, not read by the figure notebook
            Bio_cSTD_seedmean=float(grp["Bio_cSTD"].mean()),
            Bio_cSTD_seedsd=float(grp["Bio_cSTD"].std(ddof=1)) if len(grp) > 1 else 0.0,
            Technical_cSTD_seedsd=float(grp["Technical_cSTD"].std(ddof=1))
            if len(grp) > 1 else 0.0,
            n_seeds=int(len(grp)),
            # signed root, so an over-correction stays visible under the clamp
            bio_signed=float(np.sign(data2 - tech2) * np.sqrt(abs(data2 - tech2))),
        )
        rows.append(rec)
    return pd.DataFrame(rows).sort_values("sample_name").reset_index(drop=True)


def report_slope(df, label):
    """Unconstrained least-squares slope of sigma_bio(t), with and without 10 h."""
    from scipy.stats import norm

    t = df["sample_name"].to_numpy(float)
    y = df["Bio_cSTD"].to_numpy(float)

    def sigma_T(slope):
        if not np.isfinite(slope) or slope <= 0:
            return np.nan
        mu, so = 2 * np.pi / 24.0, slope * w
        T = np.linspace(2 * np.pi / (mu + 4 * so), 2 * np.pi / max(1e-3, mu - 4 * so), 4000)
        pdf = norm.pdf(2 * np.pi / T, loc=mu, scale=so) * (2 * np.pi / T**2)
        pdf /= np.trapezoid(pdf, T)
        mT = np.trapezoid(T * pdf, T)
        return float(np.sqrt(np.trapezoid(T**2 * pdf, T) - mT**2))

    out = []
    for tag, keep in [("all 12 pts", np.isfinite(y)), ("10 h excluded", (t != 10.0) & np.isfinite(y))]:
        slope = float(np.polyfit(t[keep], y[keep], 1)[0])
        out.append(f"{tag}: sigma_w={slope:.4f} h/h  sigma_T={sigma_T(slope):.2f} h")
    print(f"  [{label}] " + "  |  ".join(out))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seeds", type=int, default=50,
                    help="number of independent seed_sim values (default 50)")
    ap.add_argument("--seed0", type=int, default=3000, help="first seed (default 3000)")
    ap.add_argument("--n-sim-runs", type=int, default=N_SIM_RUNS)
    ap.add_argument("--n-cells", type=int, default=1000, help="cells per twin population")
    ap.add_argument("--refit", action="store_true",
                    help="refit the model instead of loading smFISH_cmodel%s.pkl "
                         "(the cached fit is what keeps panels A-F and the supp "
                         "figure byte-identical)" % FIT_SUFFIX_IN)
    ap.add_argument("--suffix", default=SUFFIX, help="output suffix (default '_v2')")
    ap.add_argument("--device", default=None, help="cuda/cpu (default: auto)")
    args = ap.parse_args()

    data_path = REPO + "data/smFISH/"
    result_path = REPO + "results/smFISH/"
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    adata = load_adata(data_path)
    ZT = adata.obs.ZT.values
    ext_phase = ZT * w
    library_size_vec = adata.obs.Area.values  # area-corrected library size

    if args.refit:
        print("refitting (identical hyperparameters to smfish.py) ...")
        cmodel = fit_model(adata, ext_phase, library_size_vec, device)
        with open(result_path + f"smFISH_cmodel{args.suffix}.pkl", "wb") as f:
            pickle.dump(cmodel, f)
    else:
        fit_pkl = result_path + f"smFISH_cmodel{FIT_SUFFIX_IN}.pkl"
        print(f"reusing cached fit {fit_pkl}")
        with open(fit_pkl, "rb") as f:
            cmodel = pickle.load(f)

    # ALWAYS write the per-cell phases, not only on --refit. The figure notebook
    # reads them for panel F and for the bootstrap bands, so they must come from the
    # SAME model that produced the desync table below. Writing them only on --refit
    # left a silent mismatch: a --refit run wrote desync_v2.csv from the new fit
    # while the notebook still read the per-cell phases of the old one.
    res_df = cmodel.create_results_df(adata=adata, ext_phase=ext_phase)
    res_df["true_phase"] = ext_phase
    res_df["ext_time_hours"] = ZT
    res_df.to_csv(result_path + f"smFISH_results2{args.suffix}.csv")

    print(
        f"desync config: method={SIGMA_TECH_METHOD} circmean={USE_CIRCULAR_MEAN} "
        f"n_epochs_training={TWIN_N_EPOCHS} n_sim_runs={args.n_sim_runs} "
        f"clamp={CLAMP_BIO_VARIANCE} | {args.seeds} seeds from {args.seed0}"
    )

    seeds_out = result_path + f"desync{args.suffix}_seeds.csv"
    frames = []
    for i in range(args.seeds):
        seed = args.seed0 + i
        df = cmodel.estimate_phase_desynchrony(
            adata=adata,
            ext_phase=ext_phase,
            context_col="celltype",
            sample_col="ZT",
            n_cells=args.n_cells,
            n_epochs_training=TWIN_N_EPOCHS,
            library_size_vec=library_size_vec,
            device=device,
            sigma_tech_method=SIGMA_TECH_METHOD,
            use_circular_mean=USE_CIRCULAR_MEAN,
            clamp_bio_variance=CLAMP_BIO_VARIANCE,
            n_sim_runs=args.n_sim_runs,
            seed_sim=seed,
        )
        df["seed"] = seed
        frames.append(df)
        # checkpoint every seed: the run is long and the notebook reads partial files
        pd.concat(frames, ignore_index=True).to_csv(seeds_out, index=False)
        print(f"  seed {seed} ({i + 1}/{args.seeds}) done")

    long_df = pd.concat(frames, ignore_index=True)
    long_df["sample_name"] = long_df["sample_name"].astype(int)

    pooled = pool_seeds(long_df)
    pooled_out = result_path + f"desync{args.suffix}.csv"
    pooled.to_csv(pooled_out)

    print(f"\n{pooled[['sample_name', 'Data_cSTD', 'Technical_cSTD', 'Bio_cSTD', 'Bio_cSTD_seedmean', 'Bio_cSTD_seedsd']].round(3).to_string(index=False)}\n")
    report_slope(pooled, "pooled floor")
    report_slope(pooled.assign(Bio_cSTD=pooled.Bio_cSTD_seedmean), "seed-mean sigma_bio")
    print(
        "\n  reference: review ablation c2 (20 seeds) = sigma_T 1.32 +/- 0.07 h "
        "with 10 h excluded"
    )
    print(f"\n SUCCESS -> {pooled_out} + {seeds_out}\n")


if __name__ == "__main__":
    main()
