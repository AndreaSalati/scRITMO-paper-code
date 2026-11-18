# COPY of review2/scripts/run_sim_deconv.py, kept here for the final sync to scRITMO-paper-code.
# Supplementary Figure S1H (few vs many samples at 4 timepoints, R2.4). Results go to
# results/simulations/replicates_4tp/ (the review2/results copy is the original run, not re-run).
# Only the output folder (RESULTS2) was changed.
"""
R2 (round 2), simulation arm: does the DECONVOLUTION sigma_bio estimator beat the twin?

Math: Obsidian `⏰ scRITMO/Review_2/variance_decomposition_two_shells.md`.
Shell 1 (one population b): V_b = T_b + B_b exactly, T_b = E_{theta~p_b}[f(theta)].
  twin  (Eq. 14)   sigma^2 = V_b - f(mu_b)                 (reads f at ONE point)
  deconv vector    solve |rho_bar_b(sigma)|^2 + (1-|rho_bar_b(sigma)|^2)/n_b = |z_bar_b|^2 with the
                   complex grid resultant rho(phi_k) (keeps the attractor direction; contains the
                   A2/A3 bias and circular log-Jensen terms the variance forms ignore)
  oracle           DIAGNOSTIC floor, not an estimator: each population re-simulated at its
                   ACTUAL true phases with the fitted model (constant library size), re-inferred
                   like the twin (--n-oracle-runs runs); eps_b = V_b - V_oracle,b and the
                   oracle "estimate" is sqrt(sigma_true^2 + eps_b)
Shell 2 (pooled over the 6 populations around the clock, Eq. 16):
  sqrt(sum_b w_b Data_b^2 - sum_b w_b Tech_b^2) over the identified populations.

The exact and taylor variance forms and the "common-sigma" solve were purged from scritmo
(they model only the smoothing of f); their rows stay in the saved results.

SETTING = review/scripts/run_sim_sigma_tech_models.py (shared code: distorted_template,
fit_cmodel, _sim_common.build_sim_adata), with the axes changed:
  seq_depth   3000 | 10000 | 30000
  desync      zero (exact delta, sigma_bio = 0) | low (kappa 15, ~1 h) | high (kappa 3, ~2.4 h)
  rho         0.25 (fixed distortion of the generating template)
  6 populations at 6 phases, n_cells = 6000 (n_b = 1000), --replicates (default 5).
  seed = seed0 + 1000 * setting_id + replicate  (pure function of (setting, replicate)).

ONE fit per (setting, replicate) (standard regime fix_phase=False, k_beta=2,
kill_amps=False) feeds every estimator:
  twin           sigma_tech_method="simulation", use_circular_mean=False   (reference)
  deconv_vector  sigma_tech_method="deconvolution", use_circular_mean=False
  oracle         (see above; seeded with seed+2 after all estimators, so it cannot perturb them)
The sigma=0 twin GRID (n_grid=24, n_cells_per_gridpoint = n_b, n_sim_runs runs) is simulated
ONCE per shard and passed to every deconvolution estimator via `tech_grid=`.
clamp_bio_variance=False everywhere (NaN + flag, never 0).

Library sizes: the constant genome-wide seq_depth (`_sim_common.sim_counts_vec`) is passed to
warmup_and_train(counts=), estimate_phase_desynchrony(library_size_vec=) AND
simulate_technical_grid(library_size_vec=) -- never left to default (CLAUDE.md, recurrent bug).

Added for R2.4 (4 timepoints 6 h apart, prefix sim_deconv_4tp):
  --n-pop 4           simulate_data places the populations at linspace(0, 2pi, n_pop+1)[:-1]
                      = 0/6/12/18 h (evenly spaced; population_means_hours gives the same)
  twin_circ,          use_circular_mean=True variants of twin / deconv_vector (the published
  deconv_vector_circ  real-data config); opt-in via --models, the default set is unchanged
  desync "ramp"       sigma_bio differs across populations: wrapped normal with SD
                      --ramp-sigmas (h, one per population; default 1.0,1.8,2.6,3.4)
  [size-factor] log   every estimator / the grid / the oracle is checked to use the constant
                      genome-wide seq_depth that the fit used (cmodel.counts)

Added for R2.4, biological replicates (prefix sim_deconv_reps):
  --samples-per-tp S  S independent samples at each of the n_pop timepoints. Each sample is
                      one group b (sample_name "ZTxx_rN"), with phases drawn VonMises(ZT,
                      kappa) like simulate_data; --n-cells is then the TOTAL, so n_b =
                      n_cells / (n_pop * S). Replicates differ only by the draw of the cells
                      and counts. Shell 2 pools over all n_pop * S samples.
  --sample-phase-sd-h D  each sample's mean phase is shifted by N(0, D) hours (its own RNG
                      stream, seed + 7); ZTmod stays the nominal timepoint, so the twin is placed
                      at the nominal time (tests the A3 placement error). Truth = each sample's
                      spread around its own mean. Level "mid": kappa 7, sigma_bio 1.5 h.

Outputs (results/simulations/replicates_4tp/, prefix --out, default sim_deconv_v2; v1 = sim_deconv, 3 models):
  <prefix>_shell1.csv   one row per (setting, replicate, model, population)
  <prefix>_shell2.csv   one row per (setting, replicate, model)
  <prefix>_grid.csv     raw twin grid: one row per (setting, replicate, grid_idx, run)
  <prefix>_fourier.csv  Fourier coefficients of f per (setting, replicate, j)
  <prefix>_rho.csv      complex grid resultant rho(phi_k) per (setting, replicate, grid_idx)
All *_h columns are HOURS; f_mu is rad^2, f2_mu dimensionless (rad^2/rad^2).

Usage:
  conda run -n torch python run_sim_deconv.py --list
  conda run -n torch python run_sim_deconv.py --setting-ids 4 --replicate-ids 0 \
      --n-epochs 30 --n-sim-runs 2 --out ../results/_smoke/sim_deconv
Parallel over (setting, replicate): run_sim_deconv_parallel.py
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# shared review/ helpers (machine-aware paths, sim wrappers): context_repo/review/scripts
REVIEW_SCRIPTS = os.path.join(os.path.dirname(HERE), "review")  # experiments/review
sys.path.insert(0, REVIEW_SCRIPTS)
from paths import CONTEXT_REPO  # noqa: E402
from _sim_common import (  # noqa: E402
    DEFAULT_DISP,
    build_sim_adata,
    load_true_beta,
    pick_device,
    save_result,
    sim_counts_vec,
)
from run_disease_disentangle import distorted_template, fit_cmodel  # noqa: E402
from hierarchical import solve_hierarchical, solve_hierarchical_shared  # noqa: E402

import scritmo as sr  # noqa: E402
from scritmo import rh  # noqa: E402
from scritmo.circular.von_mises import kappa2circular_std  # noqa: E402
from scritmo.ml.simulations import simulations  # noqa: E402
from scritmo.ml.simulations.simulations import simulate_data_no_context  # noqa: E402
from scritmo.ml.simulations.simulate_populations import (  # noqa: E402
    _infer_phases_for_context,
)
from scritmo.ml.utils import nmp  # noqa: E402
from scritmo.ml.analysis_utils import desync_means  # noqa: E402
from scritmo.ml.deconvolution import (  # noqa: E402
    f_at,
    grid_fourier_coefficients,
    grid_resultant_curve,
    grid_variance_curve,
)


def f_second_derivative(mu, coef):
    """f''(mu) from the Fourier series of the grid variance curve (saved as f2_mu)."""
    j = coef["j"]
    return float(-np.sum(j**2 * (coef["a"] * np.cos(j * mu) + coef["b"] * np.sin(j * mu))))

RESULTS2 = os.path.join(CONTEXT_REPO, "results", "simulations", "replicates_4tp")

MODELS = [
    dict(model="twin", sigma_tech_method="simulation", use_circular_mean=False),
    dict(model="deconv_vector", sigma_tech_method="deconvolution", use_circular_mean=False),
    # use_circular_mean=True variants (the published real-data configuration: the group phase
    # mu_b is the circular mean of the group's inferred phases, not the known ext time)
    dict(model="twin_circ", sigma_tech_method="simulation", use_circular_mean=True),
    dict(model="deconv_vector_circ", sigma_tech_method="deconvolution",
         use_circular_mean=True),
    # diagnostic-only floor: the populations' own true phases re-simulated with the fitted
    # model (not an estimator -- it uses the truth)
    dict(model="oracle", sigma_tech_method="oracle", use_circular_mean=False),
    # hierarchical likelihood estimator (no twin): full per-cell posterior on a fine grid.
    # Opt-in via --models; runs after the other estimators, from the same fit.
    dict(model="hier_wn", sigma_tech_method="hier", use_circular_mean=False),
]
# vector-form / oracle columns carried into the Shell-1 CSV when present
EXTRA_COLS = ["pred_dir_h", "data_dir_h", "dir_err_h", "rho0_abs", "neg_tech", "sigma_hat_h",
              "eps_rad2", "V_oracle_rad2", "V_data_rad2",
              "hier_flag", "ci_lo_h", "ci_hi_h", "covered", "mu_hat_h", "loglik_max",
              "weights_g_min", "weights_g_max"]

USE_CIRCULAR_MEAN = False
CLAMP_BIO_VARIANCE = False
N_EPOCHS_TRAINING = 0
K_BETA = 2.0
KILL_AMPS = False
KAPPA_OF = {"zero": None, "low": 15.0, "mid": 7.0, "high": 3.0, "ramp": None}
# kappa 7.0 -> circular SD 1.50 h (about the median sigma_bio of the mammal tissues)
# "ramp": sigma_bio differs across populations (wrapped normal, SD --ramp-sigmas hours, one per
# population in population order); set in main() from the CLI
RAMP_SIGMAS_H = None


def gen_sigma_bio_h(kappa):
    """Generating sigma_bio (h): circular std of VonMises(kappa); None -> exact delta -> 0."""
    return 0.0 if kappa is None else float(kappa2circular_std(float(kappa)) * rh)


def build_grid(depths, levels, rho):
    return [
        dict(
            setting_id=i * len(levels) + j,
            seq_depth=int(d),
            desync_level=lvl,
            rho=float(rho),
            population_kappa_gen=KAPPA_OF[lvl],
            gen_sigma_bio_h=(float(np.mean(RAMP_SIGMAS_H)) if lvl == "ramp"
                             else gen_sigma_bio_h(KAPPA_OF[lvl])),
            condition=f"d{int(d)}_{lvl}",
        )
        for i, d in enumerate(depths)
        for j, lvl in enumerate(levels)
    ]


def ramp_phases(n_cells, n_pop, sigmas_h, rng):
    """Per-population wrapped normal around simulate_data's population means (linspace), SD
    sigmas_h[i] hours; returns (phi_sim, population labels) in simulate_data's layout."""
    if len(sigmas_h) != n_pop:
        raise ValueError(f"--ramp-sigmas needs {n_pop} values, got {len(sigmas_h)}")
    n_b = n_cells // n_pop
    means = np.linspace(0, 2 * np.pi, n_pop + 1)[:-1]
    phi = np.concatenate([(m + rng.normal(0.0, s / rh, size=n_b)) % (2 * np.pi)
                          for m, s in zip(means, sigmas_h)])
    pop = [str(i) for i in range(n_pop) for _ in range(n_b)]
    return phi, pop


def replicate_phases(n_cells, n_pop, spt, kappa, rng, offset_sd_h=0.0, rng_offset=None):
    """spt samples per population mean (simulate_data's linspace layout). Each sample draws
    its phases VonMises(mean + offset, kappa) (kappa None -> exact delta). The offset of each
    sample is N(0, offset_sd_h) hours, drawn from rng_offset (its own stream, so the cells
    are the same as with offset_sd_h = 0, only shifted). The estimators still get the nominal
    timepoint (ZTmod). Returns (phi_sim, zt index label per cell, sample label per cell)."""
    n_b = n_cells // (n_pop * spt)
    means = np.linspace(0, 2 * np.pi, n_pop + 1)[:-1]
    phi, zt_lab, samp_lab = [], [], []
    for i, m in enumerate(means):
        for r in range(spt):
            off = (rng_offset.normal(0.0, offset_sd_h / rh) if offset_sd_h > 0 else 0.0)
            ph = (np.full(n_b, m) if kappa is None
                  else rng.vonmises(m, kappa, size=n_b)) % (2 * np.pi)
            ph = (ph + off) % (2 * np.pi)
            phi.append(ph)
            zt_lab += [str(i)] * n_b
            samp_lab += [f"ZT{int(round(m * rh)):02d}_r{r}"] * n_b
    return np.concatenate(phi), zt_lab, samp_lab


def signed_root(d):
    return float(np.sign(d) * np.sqrt(abs(d))) if np.isfinite(d) else np.nan


def simulate_and_fit(setting, rep, seed, args, device, beta_true):
    """STAGE 1: simulate the dataset and fit scRITMO once, plus the sigma=0 twin grid. Everything the
    estimators need afterwards (they run on the saved fit, no refit)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    t_shard = time.time()
    seq_depth = setting["seq_depth"]

    # --- data: distorted template x desync ---
    gen_template = distorted_template(beta_true, setting["rho"], rng)
    phi_explicit, pop_explicit, samp_explicit = None, None, None
    spt = args.samples_per_tp
    if setting["desync_level"] == "ramp":
        if spt != 1:
            raise ValueError("--samples-per-tp > 1 is not implemented for the ramp level")
        phi_explicit, pop_explicit = ramp_phases(args.n_cells, args.n_pop, RAMP_SIGMAS_H, rng)
    elif spt > 1 or args.sample_phase_sd_h > 0:
        phi_explicit, pop_explicit, samp_explicit = replicate_phases(
            args.n_cells, args.n_pop, spt, setting["population_kappa_gen"], rng,
            offset_sd_h=args.sample_phase_sd_h, rng_offset=np.random.default_rng(seed + 7))
    _mp0, data_c, phi_sim, population = simulations.simulate_data(
        n_cells=args.n_cells,
        seq_depth=seq_depth,
        genes_parameters=gen_template,
        device=device,
        n_theta=args.n_theta,
        dispersion=args.dispersion,
        population_kappa=setting["population_kappa_gen"],
        n_pop=args.n_pop,
        phi_sim=phi_explicit,
    )
    if pop_explicit is not None:
        population = pop_explicit
    adata = build_sim_adata(
        data_c, phi_sim, population, beta_true.index, args.n_pop, seq_depth,
        context=setting["condition"],
    )
    if samp_explicit is not None:  # ZTmod came from the ZT index; now split into samples
        adata.obs["sample_name"] = samp_explicit
    counts_vec = sim_counts_vec(adata.n_obs, seq_depth)
    n_b = adata.n_obs // (args.n_pop * spt)
    n_cpg = args.n_cells_per_gridpoint or n_b

    # --- ONE fit ---
    t0 = time.time()
    cmodel = fit_cmodel(
        adata, beta_true, fix_phase=False, k_beta=K_BETA, n_epochs=args.n_epochs,
        batch_size=args.batch_size, n_theta=args.n_theta, dispersion=args.dispersion,
        seq_depth=seq_depth, device=device, kill_amps=KILL_AMPS,
        fix_disp_val=args.fix_disp_val,
    )
    fit_s = time.time() - t0

    # library-size guard: every size factor in play must be the constant genome-wide depth
    mc = np.unique(np.round(nmp(cmodel.counts).reshape(-1), 3))
    cv = np.unique(counts_vec)
    print(f"  [lib-guard] cmodel.counts unique={mc[:5]}  counts_vec unique={cv}  "
          f"seq_depth={seq_depth}")
    if not (len(cv) == 1 and cv[0] == seq_depth and len(mc) == 1 and mc[0] == seq_depth):
        raise RuntimeError("library-size guard failed: size factors are not the constant "
                           "seq_depth")


    # --- the shared sigma=0 grid (simulated ONCE, used by both deconv forms) ---
    t0 = time.time()
    df_grid = cmodel.simulate_technical_grid(
        adata=adata, context_col="context", layer_to_use="spliced", n_grid=args.n_grid,
        n_cells_per_gridpoint=n_cpg, device=device, n_sim_runs=args.n_sim_runs,
        library_size_vec=counts_vec, seed_sim=seed + 1,
        posterior_cell_chunk=args.posterior_cell_chunk,
    )
    grid_s = time.time() - t0
    print(f"  [size-factor] grid library_size_vec = constant {seq_depth}: "
          f"{bool(np.all(counts_vec == seq_depth))}")
    return dict(adata=adata, cmodel=cmodel, df_grid=df_grid, counts_vec=counts_vec,
                n_b=n_b, n_cpg=n_cpg, fit_s=fit_s, grid_s=grid_s)


def estimate_from_fit(fit, setting, rep, seed, args, device):
    """STAGE 2: every sigma_bio estimator on one fitted dataset (adata, cmodel, twin grid)."""
    t_shard = time.time()
    seq_depth = setting["seq_depth"]
    adata, cmodel, df_grid = fit["adata"], fit["cmodel"], fit["df_grid"]
    counts_vec, n_b, n_cpg = fit["counts_vec"], fit["n_b"], fit["n_cpg"]
    fit_s, grid_s = fit["fit_s"], fit["grid_s"]
    spt = args.samples_per_tp

    # --- per-population ground truth (realized) ---
    obs = adata.obs
    truth = {}
    for pop, g in obs.groupby("sample_name", observed=True):
        tp = g["true_phase"].values.astype(float)
        R = float(np.abs(np.mean(np.exp(1j * tp))))
        truth[str(pop)] = dict(
            pop_mean_h=float(g["ZTmod"].iloc[0]),
            realized_sigma_bio_h=float(np.sqrt(max(-2 * np.log(min(R, 1.0)), 0.0)) * rh),
            true_circmean_h=float(
                (np.angle(np.mean(np.exp(1j * tp))) % (2 * np.pi)) * rh
            ),
            n_cells=int(len(g)),
            gen_sigma_bio_h=(float(RAMP_SIGMAS_H[int(pop)]) if setting["desync_level"] == "ramp"
                             else setting["gen_sigma_bio_h"]),
        )

    common = dict(
        seed_sim=seed, n_sim_runs=args.n_sim_runs, n_epochs_training=N_EPOCHS_TRAINING,
        library_size_vec=counts_vec, device=device,
        clamp_bio_variance=CLAMP_BIO_VARIANCE, posterior_cell_chunk=args.posterior_cell_chunk,
    )
    desync_kw = dict(
        adata=adata, ext_phase=obs["true_phase"].values, context_col="context",
        sample_col="sample_name", ext_time_col="ZTmod", post_estimator="post_mode",
        allow_flip=True,
    )

    curve, per_run = grid_variance_curve(df_grid)
    coef = grid_fourier_coefficients(curve["grid_phase"].values, curve["f"].values)

    base = dict(
        handle="sim_deconv", condition=setting["condition"],
        setting_id=setting["setting_id"], seq_depth=seq_depth,
        desync=setting["desync_level"], rho=setting["rho"],
        population_kappa_gen=(np.nan if setting["population_kappa_gen"] is None
                              else setting["population_kappa_gen"]),
        gen_sigma_bio_h=setting["gen_sigma_bio_h"], replicate=rep, seed=seed,
        n_cells_total=adata.n_obs, n_pop=args.n_pop, samples_per_tp=spt,
        n_samples=args.n_pop * spt, n_cells_per_sample=n_b,
        sample_phase_sd_h=args.sample_phase_sd_h, n_epochs=args.n_epochs,
        n_sim_runs=args.n_sim_runs, n_grid=args.n_grid, n_cells_per_gridpoint=n_cpg,
        use_circular_mean=USE_CIRCULAR_MEAN,  # overwritten per model row (record)
        clamp_bio_variance=CLAMP_BIO_VARIANCE,
        fit_seconds=round(fit_s, 1), grid_seconds=round(grid_s, 1),
    )

    grid_rows = [dict(base, **r) for r in per_run.to_dict("records")]
    for r in grid_rows:
        r["f_mean"] = float(curve.loc[curve.grid_idx == r["grid_idx"], "f"].iloc[0])
    # complex grid resultant rho(phi_k) (runs pooled): the input of the vector form, saved so
    # that other aggregations of the vector form can be computed offline
    rho_rows = [dict(base, **r) for r in grid_resultant_curve(df_grid).to_dict("records")]
    fourier_rows = [dict(base, j=0, a=coef["f0"], b=0.0)] + [
        dict(base, j=int(j), a=float(a), b=float(b))
        for j, a, b in zip(coef["j"], coef["a"], coef["b"])
    ]

    shell1, shell2 = [], []

    def record(model_name, tab, el, is_twin=False, circ=False):
        """tab: one row per population with sample_name, Data_cSTD, Technical_cSTD,
        Bio_cSTD (h), flag, D_h2 (the per-population sigma^2 estimate in h^2 that Shell 2
        pools; NaN if not identified), group_size, MAE and optional extra columns."""
        rows_m = []
        for _, r in tab.iterrows():
            pop = str(r["sample_name"])
            t = truth[pop]
            data_h = float(r["Data_cSTD"])
            tech_h = float(r["Technical_cSTD"])
            bio_h = float(r["Bio_cSTD"])
            mu = t["pop_mean_h"] / rh  # use_circular_mean=False -> the sample's ext time
            flag = str(r["flag"])
            D = float(r["D_h2"])
            if is_twin:
                bio_filled = float(np.sqrt(max(D, 0.0)))
            else:
                bio_filled = bio_h if flag == "ok" else (0.0 if flag == "below_floor"
                                                         else np.nan)
            row = dict(
                base, model=model_name, population=pop, use_circular_mean=circ,
                pop_mean_h=t["pop_mean_h"], true_circmean_h=t["true_circmean_h"],
                n_cells=t["n_cells"], group_size=float(r["group_size"]),
                realized_sigma_bio_h=t["realized_sigma_bio_h"],
                Data_cSTD_h=data_h, Technical_cSTD_h=tech_h, Bio_cSTD_h=bio_h,
                bio_signed_h=signed_root(D), bio_filled_h=bio_filled, flag=flag,
                # the grid series at mu_b (for every model, so twin vs grid can be compared)
                f_mu=f_at(mu, coef), f_mu_h=float(np.sqrt(max(f_at(mu, coef), 0)) * rh),
                f2_mu=f_second_derivative(mu, coef),
                MAE_h=float(r.get("MAE", np.nan)),
                error_h=bio_h - t["realized_sigma_bio_h"],
                error_filled_h=bio_filled - t["realized_sigma_bio_h"],
                error_signed_h=signed_root(D) - t["realized_sigma_bio_h"],
                error_gen_h=bio_h - t["gen_sigma_bio_h"],
                pop_gen_sigma_bio_h=t["gen_sigma_bio_h"],
                seconds=round(el, 1),
            )
            for c in EXTRA_COLS:
                if c in tab.columns:
                    row[c] = r[c]
            rows_m.append(row)
        s1 = pd.DataFrame(rows_m)
        shell1.extend(rows_m)

        # --- Shell 2: pool the per-population sigma^2 estimates D_b (h^2) ---
        w = s1["group_size"].values
        Db = tab["D_h2"].values.astype(float)
        tru2 = s1["realized_sigma_bio_h"].values ** 2
        ident = np.isfinite(s1["Bio_cSTD_h"].values)

        def wmean(x, mask):
            return float(np.sum(w[mask] * x[mask]) / np.sum(w[mask])) if mask.any() else np.nan

        allm = np.ones_like(ident)
        D_id = wmean(Db, ident)
        pooled = float(np.sqrt(D_id)) if np.isfinite(D_id) and D_id >= 0 else np.nan
        D_all = wmean(Db, allm) if is_twin else np.nan
        filled = s1["bio_filled_h"].values
        fm = np.isfinite(filled)
        truth_all = float(np.sqrt(wmean(tru2, allm)))
        truth_id = float(np.sqrt(wmean(tru2, ident))) if ident.any() else np.nan
        row2 = dict(
            base, model=model_name, use_circular_mean=circ, n_populations=len(s1),
            n_dropped=int((~ident).sum()),
            n_below_floor=int((s1["flag"] == "below_floor").sum()),
            pooled_est_h=pooled, pooled_D=D_id,
            pooled_truth_h=truth_all, pooled_truth_ident_h=truth_id,
            pooled_error_h=pooled - truth_all,
            pooled_signed_all_h=signed_root(D_all),  # twin only: Eq. 16 over all groups
            pooled_signed_all_error_h=signed_root(D_all) - truth_all,
            pooled_filled_h=float(np.sqrt(wmean(filled**2, fm))) if fm.any() else np.nan,
            mean_data_h=float(np.mean(s1["Data_cSTD_h"])),
            mean_tech_h=float(np.nanmean(s1["Technical_cSTD_h"])),
            mean_MAE_h=float(np.nanmean(s1["MAE_h"])),
            seconds=round(el, 1),
        )
        row2["pooled_filled_error_h"] = row2["pooled_filled_h"] - truth_all
        shell2.append(row2)
        print(
            f"  [{setting['condition']:12s} rep {rep}] {model_name:13s} "
            f"realized={np.mean(s1.realized_sigma_bio_h):.2f} "
            f"bio(mean ident)={np.nanmean(s1.Bio_cSTD_h):.2f} "
            f"err={np.nanmean(s1.error_h):+.2f} rmse={np.sqrt(np.nanmean(s1.error_h**2)):.2f} "
            f"pooled={pooled:.2f} (truth {truth_all:.2f}) dropped={int((~ident).sum())}/{len(s1)} "
            f"flags={s1.flag.value_counts().to_dict()} ({el:.0f}s)"
        )
        return s1, row2, truth_all

    for m in args.models:
        if m["sigma_tech_method"] in ("oracle", "hier"):
            continue  # run after the estimators (oracle: own RNG stream)
        t0 = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        kw = dict(common, sigma_tech_method=m["sigma_tech_method"],
                  use_circular_mean=m["use_circular_mean"])
        sf_ok = (np.asarray(kw["library_size_vec"]) is counts_vec
                 and np.all(counts_vec == seq_depth))
        print(f"  [size-factor] {m['model']:18s} library_size_vec = constant {seq_depth} "
              f"(the fit's counts): {sf_ok}")
        if not sf_ok:
            raise RuntimeError("size-factor guard failed")
        if m["sigma_tech_method"] == "deconvolution":
            kw.update(tech_grid=df_grid, n_grid=args.n_grid,
                      n_cells_per_gridpoint=n_cpg)
        df_d = cmodel.estimate_phase_desynchrony(**desync_kw, **kw)
        el = time.time() - t0
        tab = df_d.copy()
        is_twin = m["sigma_tech_method"] == "simulation"
        if is_twin:
            tab["D_h2"] = tab["Data_cSTD"] ** 2 - tab["Technical_cSTD"] ** 2
            tab["flag"] = np.where(tab["D_h2"] >= 0, "ok", "below_floor")
        else:
            tab["flag"] = tab["deconv_flag"].astype(str)
            tab["D_h2"] = np.where(tab["flag"] == "ok", tab["Bio_cSTD"] ** 2, np.nan)
            tab["pred_dir_h"] = tab["deconv_pred_dir"] * rh
            tab["data_dir_h"] = tab["deconv_data_dir"] * rh
            tab["dir_err_h"] = (np.angle(np.exp(1j * (tab["deconv_pred_dir"]
                                                     - tab["deconv_data_dir"]))) * rh)
            tab["rho0_abs"] = tab["deconv_rho0_abs"]
            tab["neg_tech"] = tab["deconv_neg_tech"].astype(bool)
            tab["sigma_hat_h"] = tab["deconv_sigma_h"]
        s1, row2, truth_all = record(m["model"], tab, el, is_twin=is_twin,
                                     circ=m["use_circular_mean"])
        # cross-check against scritmo's own Shell-2 aggregator
        dm = desync_means(df_d.copy(), clamp_bio_variance=False)
        row2["desync_means_bio_h"] = float(dm["Bio_cSTD"].iloc[0])

    # --- HIERARCHICAL likelihood estimator: needs no twin, uses the full posterior of each real
    # cell on a fine grid (cmodel.get_phase_posteriors), constant genome-wide library size.
    if any(m["sigma_tech_method"] == "hier" for m in args.models):
        t0 = time.time()
        y_h = torch.tensor(np.asarray(adata.layers["spliced"]), dtype=torch.float32,
                           device=cmodel.m_g.device).unsqueeze(0)
        c_h = torch.tensor(counts_vec[:, None], dtype=torch.float32, device=cmodel.m_g.device)
        if y_h.shape[2] != cmodel.Ng:
            raise RuntimeError(f"gene mismatch: adata {y_h.shape[2]} vs model {cmodel.Ng}")
        post = cmodel.get_phase_posteriors(
            y_h, counts=c_h, n_theta=args.n_theta_hier,
            cell_chunk=args.posterior_cell_chunk)
        phi_h = np.arange(args.n_theta_hier) * 2 * np.pi / args.n_theta_hier
        wg = nmp(cmodel.weights_g).reshape(-1)
        print(f"  [hier] posterior {post.shape}, weights_g min/mean/max = "
              f"{wg.min():.3f}/{wg.mean():.3f}/{wg.max():.3f}")
        ref = pd.DataFrame([r for r in shell1 if r["model"] == args.models[0]["model"]])
        hrows = []
        names = obs["sample_name"].astype(str).values
        for pop in sorted(truth):
            e = solve_hierarchical(post[:, names == pop], phi_h)
            rr = ref[ref.population == pop].iloc[0]
            tr = truth[pop]["realized_sigma_bio_h"]
            hrows.append(dict(
                sample_name=pop, Data_cSTD=rr["Data_cSTD_h"], Technical_cSTD=np.nan,
                Bio_cSTD=e["sigma"] * rh, flag="ok" if np.isfinite(e["sigma"]) else "fail",
                D_h2=(e["sigma"] * rh) ** 2, group_size=rr["group_size"], MAE=rr["MAE_h"],
                hier_flag=e["flag"], ci_lo_h=e["ci_lo"] * rh, ci_hi_h=e["ci_hi"] * rh,
                covered=bool(e["ci_lo"] * rh <= tr <= e["ci_hi"] * rh),
                mu_hat_h=e["mu"] * rh, loglik_max=e["loglik_max"],
                weights_g_min=wg.min(), weights_g_max=wg.max(),
            ))
        _, row2_h, truth_h = record("hier_wn", pd.DataFrame(hrows), time.time() - t0)
        # shared sigma_bio: one sigma for all groups, each group keeps its own free mu_b
        sh = solve_hierarchical_shared([post[:, names == pop] for pop in sorted(truth)], phi_h)
        row2_h.update(
            shared_hier_h=sh["sigma"] * rh, shared_hier_ci_lo_h=sh["ci_lo"] * rh,
            shared_hier_ci_hi_h=sh["ci_hi"] * rh, shared_hier_flag=sh["flag"],
            shared_hier_error_h=sh["sigma"] * rh - truth_h,
            shared_hier_covered=bool(sh["ci_lo"] * rh <= truth_h <= sh["ci_hi"] * rh))
        print(f"  [hier] shared sigma = {sh['sigma'] * rh:.2f} h "
              f"[{sh['ci_lo'] * rh:.2f}, {sh['ci_hi'] * rh:.2f}] (truth {truth_h:.2f})")

    # --- ORACLE (diagnostic only): re-simulate every population at its ACTUAL true phases
    # with the FITTED model + constant library size, re-infer exactly like the twin.
    # eps_b = V_b - V_oracle,b is the error floor no twin-based method can beat.
    if any(m["sigma_tech_method"] == "oracle" for m in args.models):
        t0 = time.time()
        torch.manual_seed(seed + 2)
        np.random.seed(seed + 2)
        ctx = setting["condition"]
        fc = cmodel.get_parameter_dataframe_context(np.arange(cmodel.Ng))[ctx]
        gen, libs, names = [], [], []
        pops = sorted(truth)
        print(f"  [size-factor] oracle seq_depths = constant {seq_depth} (np.full)")
        for run in range(args.n_oracle_runs):
            for pop in pops:
                ph = obs.loc[obs["sample_name"].astype(str) == pop, "true_phase"].values
                lib = np.full(len(ph), float(seq_depth))
                gen.append(simulate_data_no_context(
                    phases=ph.astype(float), seq_depths=lib, fourier_coefficients=fc,
                    context_label=ctx, noise_model=cmodel.noise_model,
                    dispersion=cmodel.disp,
                ))
                libs.append(lib)
                names.extend([f"{pop}_run{run}"] * len(ph))
        res = _infer_phases_for_context(
            generated_data=np.concatenate(gen, axis=0),
            library_sizes=np.concatenate(libs, axis=0),
            fourier_coefficients=fc, cmodel=cmodel, device=device, context_label=ctx,
            simulated_sample_names=names, s_ext_time=[0.0] * len(names),
            s_true_time=[0.0] * len(names), n_epochs_training=0,
            posterior_cell_chunk=args.posterior_cell_chunk,
        )
        df_o = pd.DataFrame(res)
        df_o["pop"] = df_o["sample_name"].str.replace(r"_run\d+$", "", regex=True)
        df_o["run"] = df_o["sample_name"].str.extract(r"run(\d+)$")[0]
        v_or = (df_o.groupby(["pop", "run"])["post_mode"]
                .apply(lambda x: float(sr.cSTD(x.values) ** 2))
                .groupby("pop").mean())
        # the twin's per-population Data_cSTD / group_size / MAE (identical in every model)
        ref = pd.DataFrame([r for r in shell1 if r["model"] == args.models[0]["model"]])
        orows = []
        for pop in pops:
            rr = ref[ref.population == pop].iloc[0]
            V_b = (rr["Data_cSTD_h"] / rh) ** 2
            s2_true = (truth[pop]["realized_sigma_bio_h"] / rh) ** 2
            eps = V_b - float(v_or[pop])
            est2 = s2_true + eps  # rad^2
            ok = est2 >= 0
            orows.append(dict(
                sample_name=pop, Data_cSTD=rr["Data_cSTD_h"],
                Technical_cSTD=float(np.sqrt(max(float(v_or[pop]) - s2_true, 0.0)) * rh),
                Bio_cSTD=float(np.sqrt(est2) * rh) if ok else np.nan,
                flag="ok" if ok else "below_floor", D_h2=est2 * rh**2,
                group_size=rr["group_size"], MAE=rr["MAE_h"],
                eps_rad2=eps, V_oracle_rad2=float(v_or[pop]), V_data_rad2=V_b,
            ))
        record("oracle", pd.DataFrame(orows), time.time() - t0, is_twin=True)
        # is_twin=True: fill uses sqrt(max(D, 0)), like the twin's signed quantity

    print(f"  [timing] shard {setting['condition']} rep {rep}: fit {fit_s:.0f}s, "
          f"grid {grid_s:.0f}s, total {time.time() - t_shard:.0f}s")
    del cmodel
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return shell1, shell2, grid_rows, fourier_rows, rho_rows


def run_setting(setting, rep, seed, args, device, beta_true):
    fit = simulate_and_fit(setting, rep, seed, args, device, beta_true)
    return estimate_from_fit(fit, setting, rep, seed, args, device)


# ---- two-stage workflow: fit once (--stage fit), estimate many times (--stage estimate) ----
FIT_FILES = ("adata.h5ad", "params.csv", "grid.csv", "meta.pkl")
# CLI args that define the simulated dataset / fit; at stage "estimate" they come from the saved fit
FIT_ARGS = ("n_cells", "n_pop", "samples_per_tp", "sample_phase_sd_h", "n_epochs", "n_theta",
            "dispersion", "n_grid", "n_cells_per_gridpoint", "fix_disp_val", "batch_size",
            "ramp_sigmas", "rho")


def fit_dir(root, setting, rep):
    return os.path.join(root, f"s{setting['setting_id']}_r{rep}")


def fit_done(root, setting, rep):
    d = fit_dir(root, setting, rep)
    return all(os.path.exists(os.path.join(d, f)) for f in FIT_FILES)


def save_fit(fit, setting, rep, seed, args, root):
    """Save what the estimators need, NOT the pickled model: the fitted gene table (a_0, a_i, b_i,
    amp, phase, disp: the whole fitted state, cells carry no parameters) and the simulated
    AnnData. The model is rebuilt from the table with no training (load_fit), so the files stay
    valid when the package changes."""
    d = fit_dir(root, setting, rep)
    os.makedirs(d, exist_ok=True)
    fit["adata"].write_h5ad(os.path.join(d, "adata.h5ad"))
    fit["df_grid"].to_csv(os.path.join(d, "grid.csv"), index=False)
    pd.DataFrame(fit["cmodel"].get_parameter_dataframe()).to_csv(os.path.join(d, "params.csv"))
    meta = dict(setting=setting, rep=rep, seed=seed, counts_vec=fit["counts_vec"],
                n_b=fit["n_b"], n_cpg=fit["n_cpg"], fit_s=fit["fit_s"], grid_s=fit["grid_s"],
                args={k: getattr(args, k) for k in FIT_ARGS})
    with open(os.path.join(d, "meta.pkl"), "wb") as f:  # written last: marks the fit as done
        pickle.dump(meta, f)


def rebuild_cmodel(adata, params, counts_vec, args, device):
    """The fitted model from its gene table: warmup_and_train with the table as the start, no mean
    re-estimation and zero epochs (nothing is trained)."""
    from scritmo.ml import warmup_and_train
    fix_disp = float(args.dispersion) if args.fix_disp_val == "scalar" else args.fix_disp_val
    # the table's amp/phase columns are rounded: rebuild them from the exact a_1, b_1
    # (one harmonic, as in every simulation here)
    assert "a_2" not in params.columns, "rebuild_cmodel assumes one harmonic"
    params = params.copy()
    params["amp"] = np.hypot(params["a_1"], params["b_1"])
    params["phase"] = np.arctan2(params["b_1"], params["a_1"]) % (2 * np.pi)
    cmodel, _l, _m = warmup_and_train(
        adata, params_g=sr.Beta(params), context=adata.obs["context"].values,
        context_mode="none", fix_phase=False, k_beta=K_BETA, kill_amps=KILL_AMPS,
        fix_disp_val=fix_disp, init_mean=False, counts=np.asarray(counts_vec, dtype=np.float32),
        n_epochs=0, batch_size=min(args.batch_size, adata.n_obs), n_theta=args.n_theta,
        n_theta_post=100, true_phase=adata.obs["true_phase"].values, device=device)
    return cmodel


def load_fit(setting, rep, root, device):
    import anndata as ad
    d = fit_dir(root, setting, rep)
    with open(os.path.join(d, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    adata = ad.read_h5ad(os.path.join(d, "adata.h5ad"))
    params = pd.read_csv(os.path.join(d, "params.csv"), index_col=0)
    sa = argparse.Namespace(**meta["args"])
    cmodel = rebuild_cmodel(adata, params, meta["counts_vec"], sa, device)
    fit = dict(adata=adata, cmodel=cmodel, df_grid=pd.read_csv(os.path.join(d, "grid.csv")),
               counts_vec=np.asarray(meta["counts_vec"]), n_b=meta["n_b"], n_cpg=meta["n_cpg"],
               fit_s=meta["fit_s"], grid_s=meta["grid_s"])
    return fit, meta


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seq-depths", default="3000,10000,30000")
    p.add_argument("--desync-levels", default="zero,low,high")
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--models", default=None,
                   help=f"subset of {','.join(m['model'] for m in MODELS)}")
    p.add_argument("--replicates", type=int, default=5)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--setting-ids", default=None)
    p.add_argument("--replicate-ids", default=None)
    p.add_argument("--n-epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-pop", type=int, default=6)
    p.add_argument("--ramp-sigmas", default="1.0,1.8,2.6,3.4",
                   help="desync level 'ramp': per-population sigma_bio (h), one per population")
    p.add_argument("--samples-per-tp", type=int, default=1,
                   help="independent samples (biological replicates) per timepoint")
    p.add_argument("--sample-phase-sd-h", type=float, default=0.0,
                   help="SD (h) of a random mean phase offset per sample; the estimators "
                        "still get the nominal timepoint")
    p.add_argument("--n-cells", type=int, default=6000,
                   help="TOTAL cells (n_b = n_cells / (n_pop * samples_per_tp))")
    p.add_argument("--dispersion", type=float, default=DEFAULT_DISP)
    p.add_argument("--n-theta", type=int, default=24)
    p.add_argument("--n-theta-hier", type=int, default=240,
                   help="phase grid of the posterior fed to the hierarchical estimator")
    p.add_argument("--n-sim-runs", type=int, default=10)
    p.add_argument("--n-oracle-runs", type=int, default=5,
                   help="oracle: independent re-simulations of each population's true phases")
    p.add_argument("--n-grid", type=int, default=24)
    p.add_argument("--n-cells-per-gridpoint", type=int, default=None,
                   help="default: n_b = n_cells / n_pop (match the population size)")
    p.add_argument("--posterior-cell-chunk", type=int, default=20000)
    p.add_argument("--fix-disp-val", default="gene")
    p.add_argument("--device", default="auto")
    p.add_argument("--stage", choices=["all", "fit", "estimate"], default="all",
                   help="fit: simulate + fit + twin grid, save to --fits-dir, no estimators; "
                        "estimate: load the saved fit and run --models; all: both, nothing saved")
    p.add_argument("--fits-dir", default=None,
                   help="root of the saved fits (one folder per setting/replicate; use one root "
                        "per rho)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--out", default=os.path.join(RESULTS2, "sim_deconv_v2"),
                   help="output PREFIX; writes <prefix>_{shell1,shell2,grid,fourier,rho}.csv")
    return p.parse_args()


def main():
    args = parse_args()
    global RAMP_SIGMAS_H
    RAMP_SIGMAS_H = [float(x) for x in args.ramp_sigmas.split(",") if x.strip()]
    depths = [int(s) for s in args.seq_depths.split(",") if s.strip()]
    levels = [s.strip() for s in args.desync_levels.split(",") if s.strip()]
    if args.models:
        known = {m["model"]: m for m in MODELS}
        args.models = [known[s.strip()] for s in args.models.split(",")]
    else:  # default = the v2 set (the *_circ variants must be requested explicitly)
        args.models = [m for m in MODELS if not m["use_circular_mean"] and m["model"] != "hier_wn"]
    grid = build_grid(depths, levels, args.rho)
    if args.list:
        print(pd.DataFrame(grid).to_string(index=False))
        return
    if args.setting_ids:
        wanted = {int(x) for x in args.setting_ids.split(",")}
        grid = [s for s in grid if s["setting_id"] in wanted]
    reps = ([int(x) for x in args.replicate_ids.split(",")] if args.replicate_ids
            else list(range(args.replicates)))
    k = args.n_pop * args.samples_per_tp
    args.n_cells = (args.n_cells // k) * k
    device = pick_device(args.device)
    beta_true = load_true_beta()
    prefix = args.out[:-4] if args.out.endswith(".csv") else args.out
    print(f"[sim-deconv] {len(grid)} setting(s) x {len(reps)} replicate(s) | device={device} "
          f"| n_cells={args.n_cells} n_pop={args.n_pop} samples_per_tp={args.samples_per_tp} "
          f"n_epochs={args.n_epochs} "
          f"n_sim_runs={args.n_sim_runs} n_grid={args.n_grid}")

    out = {k: [] for k in ("shell1", "shell2", "grid", "fourier", "rho")}
    t_start = time.time()
    for setting in grid:
        for rep in reps:
            seed = args.seed0 + 1000 * setting["setting_id"] + rep
            if args.stage == "fit":
                if fit_done(args.fits_dir, setting, rep):
                    print(f"[sim-deconv] fit s{setting['setting_id']} r{rep} exists, skipped")
                    continue
                fit = simulate_and_fit(setting, rep, seed, args, device, beta_true)
                save_fit(fit, setting, rep, seed, args, args.fits_dir)
                del fit
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                continue
            if args.stage == "estimate":
                fit, meta = load_fit(setting, rep, args.fits_dir, device)
                for k, v in meta["args"].items():
                    setattr(args, k, v)
                res = estimate_from_fit(fit, setting, rep, seed, args, device)
            else:
                res = run_setting(setting, rep, seed, args, device, beta_true)
            for k, v in zip(out, res):
                out[k].extend(v)
            for k, v in out.items():
                save_result(pd.DataFrame(v), f"{prefix}_{k}.csv")
    print(f"\n[sim-deconv] SUCCESS ({time.time() - t_start:.0f}s) -> {prefix}_*.csv")


if __name__ == "__main__":
    main()
