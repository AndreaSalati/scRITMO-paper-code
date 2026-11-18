"""
R2 (round 2) point 3c: SABER-FISH "digital twin" with a sigma_bio that CHANGES across ZTs.

The reviewer asks for "simulations where ground truth sigma_bio increases across ZTs within a
single simulation ... analyzed with scRitmo and benchmarked for accuracy". This driver builds a
simulated copy of the real SABER-FISH experiment, gives it a known sigma_bio(t), and runs the
full real-data pipeline on it (refit + decomposition), so the fit error is included.

GENERATOR (the digital twin of the experiment)
  genes / template   the 4-gene FITTED smFISH model (results/smFISH/smFISH_cmodel_nokillamps.pkl):
                     a_0, a_1, b_1 per gene (get_parameter_dataframe_context) and its fitted
                     per-gene NB dispersion (cmodel.disp) -- the same generator the technical twin
                     uses (simulate_data_no_context).
  design             the real timepoints (ZT > 6, as in experiments/smfish.py: 10,14,18,22,26,29,
                     34,38,42,46,50,54 h), the real number of cells per timepoint.
  library size       the size factor of the real fit is the cell AREA (counts=Area in
                     experiments/smfish.py; cmodel.counts == obs.Area). Per timepoint, the areas
                     are resampled with replacement from that timepoint's real cells. The SAME
                     vector is passed to warmup_and_train(counts=), estimate_phase_desynchrony(
                     library_size_vec=), simulate_technical_grid(library_size_vec=) and the oracle
                     (CLAUDE.md recurrent bug: never the sum over the modelled genes).
  true phases        wrapped normal around mu_t with SD sigma_bio(t); the circular SD
                     sqrt(-2 ln R) of a wrapped normal equals its sigma exactly.
                     mu_t = ZT_t * omega + delta, delta = circmean(post_mode - ZT*omega) over all
                     cells of the real fit (= 10.48 h). This places each timepoint where the real
                     fit places it, in the model frame of the generating template, with a strict
                     24 h clock (the real per-ZT offsets scatter 9.0-12.2 h around delta).
  scenarios          ramp: sigma_bio(t) linear from 1.0 h at 10 h to 3.5 h at 54 h
                     null: constant sigma_bio = mean of the ramp over the 12 design timepoints
                           (2.24 h) -- tests that no false trend appears.
  truth              the REALIZED circular SD of each timepoint's true phases.

PIPELINE (per scenario x replicate; seed = seed0 + 1000 * scenario_id + replicate)
  fit      warmup_and_train with the hyperparameters of experiments/smfish.py: Zhang template
           (cr.get_ccg_pars), context_mode="none", fix_phase=False, k_beta=5, n_theta=48,
           n_epochs=500, n_theta_post=100, kill_amps=False, counts=Area.
  twin     estimate_phase_desynchrony(sigma_tech_method="simulation", n_cells=1000,
           n_sim_runs=20, n_epochs_training=0)  -- the smfish_v2.py configuration.
  vector   estimate_phase_desynchrony(sigma_tech_method="deconvolution")
           in two variants of the sigma=0 grid (n_grid=24, n_sim_runs=20):
             deconv_vector_pooled  ONE grid, library sizes resampled from the Area of ALL cells
                                   (simulate_technical_grid default; n_cells_per_gridpoint =
                                   median n_t), passed via tech_grid=
             deconv_vector_pertp   ONE grid PER timepoint, simulate_technical_grid on that
                                   timepoint's cells with library_size_vec = its own Area and
                                   n_cells_per_gridpoint = n_t; contexts relabelled "tp<ZT>" and
                                   estimate_phase_desynchrony(context_col="ctx_tp",
                                   tech_grid=<all per-tp grids>) pairs each group with its grid.
           The real Area distribution differs strongly across timepoints (Kruskal-Wallis
           p = 2.5e-35; per-timepoint median 0.80x-1.19x the pooled median, rising with time).
  size factors  size_factor_guard() asserts and logs, at every call site (generation, fit /
           cmodel.counts, pooled grid, every per-tp grid, every estimator call, both oracles),
           that the size factor is the simulated Area vector (or its per-timepoint subset).
  both with use_circular_mean=True (published real-data config, PRIMARY) and False (mu_b = the
  known generator-frame phase of the timepoint; only possible in a sim). clamp_bio_variance=False.
  oracle   diagnostic floor: every timepoint re-simulated at its ACTUAL true phases and library
           sizes with the REFIT model, re-inferred like the twin (n_oracle_runs runs);
           eps_t = V_t - V_oracle,t, oracle estimate = sqrt(sigma_true^2 + eps_t).
           V_oracle = T_bar + B_bar (LTV terms at the true phases, up to Monte Carlo), so the
           oracle differs from the twin estimate only by A1 + A2 (twin uses f(mu) instead).
  oracle_gen  same, but the TRUE generator (real-fit template + dispersion) generates and the
           refit model infers. V_oracle_gen has the same expectation as V, so this oracle is
           sigma_true plus noise BY CONSTRUCTION (sanity check, not an estimate). The gap
           oracle - oracle_gen isolates the fit (model-mismatch) error.

  hier_wn  (--hier / --hier-only) hierarchical likelihood estimator (hierarchical.py): no twin,
           no grid, no use_circular_mean switch (circ = "na"). Per timepoint the full posterior of
           the cells (n_theta 240, size factor = Area) is integrated over a wrapped normal of
           free (mu, sigma); sigma_hat is the profile maximum, with a 95% profile interval
           (columns ci_lo_h, ci_hi_h, covered). --hier-only reuses the same seeds, hence the
           same simulated data, and is cheap (refit + posterior only); run it with
           --out ../../results/sigma_bio_ramp/sim_ramp_fish_hier.

OUTPUTS (results/sigma_bio_ramp/<prefix>_*.csv, prefix default sim_ramp_fish)
  _shell1  one row per (scenario, replicate, model, circ, timepoint)
  _shell2  one row per (scenario, replicate, model, circ, scope)   scope in {all, excl10}
  _trend   one row per (scenario, replicate, model, circ, scope, fit)
           fits: paper      = scipy curve_fit, slope >= 0, unweighted, on sigma_hat_filled
                              (the FIGURE_CELLS_FISH / smfish_v2 protocol; filled = the clamp:
                              below-floor groups -> 0, other unidentified groups dropped)
                 paper_nan  = same, but on Bio_cSTD with every NaN dropped (clamp=False regime)
                 lin_sigma  = unconstrained OLS of sigma_hat_filled on t
                 lin_var    = unconstrained OLS of the variance estimate on t (twin/oracle: the
                              signed D = Data^2 - Tech^2; vector: sigma_hat^2, 0 if below_floor)
           each paired with the SAME fit applied to the realized truth (truth_slope, ...) and
           the sigma_T conversion of the paper (omega ~ N(2pi/24, (slope*omega)^2)).
  _frame   one row per (scenario, replicate): refit frame offset vs the generator, MAE, fit time,
           per-gene refit/generator amplitude and dispersion ratios, phase differences
  _grid    one row per (scenario, replicate, grid point): f(phi_k), |rho(phi_k)|, arg rho(phi_k)
All *_h columns are HOURS.

Usage
  conda run -n torch python run_sim_ramp_fish.py --list
  conda run -n torch python run_sim_ramp_fish.py --scenario-ids 0 --replicate-ids 0 \
      --n-epochs 30 --n-sim-runs 2 --n-oracle-runs 1 --out ../../results/sigma_bio_ramp/_smoke/sim_ramp_fish
Parallel: run_sim_ramp_fish_parallel.py
"""

import argparse
import os
import pickle
import sys
import time

import anndata
import numpy as np
import pandas as pd
import torch
from scipy.optimize import curve_fit
from scipy.stats import circmean, norm

HERE = os.path.dirname(os.path.abspath(__file__))
CONTEXT_REPO = os.path.dirname(os.path.dirname(HERE))  # repo root
RESULTS2 = os.path.join(CONTEXT_REPO, "results", "sigma_bio_ramp")
DATA_H5AD = os.path.join(CONTEXT_REPO, "data", "smFISH", "smFISH.h5ad")
FIT_PKL = os.path.join(CONTEXT_REPO, "results", "smFISH", "smFISH_cmodel_nokillamps.pkl")

sys.path.insert(0, HERE)
from hierarchical import solve_hierarchical  # noqa: E402

import scritmo as sr  # noqa: E402
import scritmo.ml as cr  # noqa: E402
from scritmo import rh, w  # noqa: E402
from scritmo.ml.analysis_utils import desync_means  # noqa: E402
from scritmo.ml.deconvolution import (  # noqa: E402
    grid_resultant_curve,
    grid_variance_curve,
)
from scritmo.ml.simulations.simulate_populations import _infer_phases_for_context  # noqa: E402
from scritmo.ml.simulations.simulations import simulate_data_no_context  # noqa: E402
from scritmo.ml.utils import nmp  # noqa: E402

# --- real-fit hyperparameters (experiments/smfish.py) ---
K_BETA = 5.0
N_THETA = 48
N_EPOCHS = 500
N_THETA_POST = 100
# --- decomposition configuration (experiments/smfish_v2.py) ---
TWIN_N_CELLS = 1000
TWIN_N_EPOCHS = 0
N_SIM_RUNS = 20
CLAMP = False
CTX = "smFISH"
EXCL_T = 10.0  # the paper excludes the first post-Dex sample from the slope fit

SCENARIOS = [
    dict(scenario_id=0, scenario="ramp", sigma_start_h=1.0, sigma_end_h=3.5),
    dict(scenario_id=1, scenario="null", sigma_start_h=None, sigma_end_h=None),
]
ESTIMATORS = [
    dict(model="twin", sigma_tech_method="simulation", grid=None),
    # one sigma=0 grid whose library sizes are pooled over ALL timepoints (scritmo default)
    dict(model="deconv_vector_pooled", sigma_tech_method="deconvolution",
         grid="pooled"),
    # one grid PER timepoint from that timepoint's own Area (the twin's library-size matching)
    dict(model="deconv_vector_pertp", sigma_tech_method="deconvolution",
         grid="pertp"),
]


def size_factor_guard(where, used, ref, log):
    """Every size factor in play must be the SAME Area vector (or its per-timepoint subset)."""
    used = np.asarray(used, dtype=float).reshape(-1)
    ref = np.asarray(ref, dtype=float).reshape(-1)
    ok = used.shape == ref.shape and np.allclose(used, ref)
    msg = (f"  [size-factor] {where:28s} n={used.size:5d} median={np.median(used):9.0f} "
           f"sum={used.sum():.6e}  == Area vector: {ok}")
    print(msg)
    log.append(dict(where=where, n=int(used.size), median=float(np.median(used)),
                    total=float(used.sum()), match=bool(ok)))
    if not ok:
        raise RuntimeError(f"size-factor guard failed at {where}")


# ---------------------------------------------------------------------------
# the real experiment: design, template, frame offset
# ---------------------------------------------------------------------------
def load_design():
    adata = anndata.read_h5ad(DATA_H5AD)
    adata = adata[adata.obs.ZT > 6].copy()  # experiments/smfish.py EXCLUDE_FIRST_TIMEPOINT
    with open(FIT_PKL, "rb") as fh:
        cmodel = pickle.load(fh)
    genes = list(cmodel.genes)
    assert list(adata.var_names) == genes, (adata.var_names, genes)
    counts = nmp(cmodel.counts).reshape(-1).astype(float)
    area = adata.obs["Area"].values.astype(float)
    if not np.allclose(counts, area):
        raise RuntimeError("the real fit's size factor is not obs.Area -- check smfish.py")
    zt = adata.obs["ZT"].values.astype(float)
    delta = float(circmean(np.mod(cmodel.post_mode_c - zt * w, 2 * np.pi), high=2 * np.pi,
                           low=0))
    fc = cmodel.get_parameter_dataframe_context(np.arange(cmodel.Ng))[CTX]
    times = np.sort(np.unique(zt))
    design = dict(
        times=times,
        n_t={float(t): int((zt == t).sum()) for t in times},
        area_t={float(t): area[zt == t] for t in times},
        delta=delta,
        fc=fc,
        disp=np.asarray(cmodel.disp, dtype=float),
        noise_model=cmodel.noise_model,
        genes=genes,
    )
    return design


def sigma_profile(scn, times):
    """Generating sigma_bio(t) in hours for one scenario."""
    t = np.asarray(times, dtype=float)
    ramp = SCENARIOS[0]
    slope = (ramp["sigma_end_h"] - ramp["sigma_start_h"]) / (t.max() - t.min())
    ramp_vals = ramp["sigma_start_h"] + slope * (t - t.min())
    if scn["scenario"] == "ramp":
        return ramp_vals
    return np.full_like(t, float(np.mean(ramp_vals)))


def simulate_experiment(design, sig_h, rng):
    """One simulated SABER-FISH dataset -> AnnData (+ per-cell truth in obs)."""
    X, obs = [], []
    for t, s_h in zip(design["times"], sig_h):
        n = design["n_t"][float(t)]
        lib = rng.choice(design["area_t"][float(t)], size=n, replace=True).astype(float)
        mu = (t * w + design["delta"]) % (2 * np.pi)
        theta = (mu + rng.normal(0.0, s_h / rh, size=n)) % (2 * np.pi)
        X.append(simulate_data_no_context(
            phases=theta, seq_depths=lib, fourier_coefficients=design["fc"],
            noise_model=design["noise_model"], context_label=CTX, dispersion=design["disp"],
        ))
        obs.append(pd.DataFrame(dict(
            ZT=np.full(n, int(t)), ZTmod=np.full(n, float(t % 24)), Area=lib,
            true_phase=theta, mu_known_h=np.full(n, mu * rh), gen_sigma_bio_h=s_h,
        )))
    X = np.concatenate(X, axis=0).astype(np.float32)
    obs = pd.concat(obs, ignore_index=True)
    obs.index = [f"c{i}" for i in range(len(obs))]
    obs["celltype"] = CTX
    adata = anndata.AnnData(X=X, obs=obs)
    adata.var_names = design["genes"]
    adata.layers["spliced"] = X.copy()
    return adata


def fit_model(adata, lib, device, n_epochs):
    par_zhang = cr.get_ccg_pars().loc[adata.var_names]
    cmodel, _, _ = cr.warmup_and_train(
        adata=adata, params_g=par_zhang, context=adata.obs["celltype"].values,
        context_mode="none", fix_phase=False, counts=lib,
        true_phase=adata.obs["ZT"].values * w, n_epochs=n_epochs, n_theta=N_THETA,
        device=device, n_theta_post=N_THETA_POST, k_beta=K_BETA,
    )
    return cmodel


# ---------------------------------------------------------------------------
# trend fits (the paper's Fig 2G-H protocol + plain linear fits)
# ---------------------------------------------------------------------------
def paper_fit(t, y):
    """FIGURE_CELLS_FISH.fit_sigma_w: curve_fit of y = s*t + b with s >= 0, unweighted."""
    m = np.isfinite(y)
    if m.sum() < 3:
        return np.nan, np.nan
    popt = curve_fit(lambda x, s, b: s * x + b, t[m], y[m], p0=[0.01, 0.0],
                     bounds=([0, -np.inf], [np.inf, np.inf]))[0]
    return float(popt[0]), float(popt[1])


def ols_fit(t, y):
    m = np.isfinite(y)
    if m.sum() < 3:
        return np.nan, np.nan
    s, b = np.polyfit(t[m], y[m], 1)
    return float(s), float(b)


def sigma_T_of(slope, n_points=1000):
    """sigma_w [h/h] -> sigma_T [h], as FIGURE_CELLS_FISH (compute_period_pdf/variance)."""
    if not np.isfinite(slope) or slope <= 0:
        return np.nan
    sf = slope * w
    mu = 2 * np.pi / 24.0
    T = np.linspace(2 * np.pi / (mu + 4 * sf), 2 * np.pi / max(0.001, mu - 4 * sf), n_points)
    pdf = norm.pdf(2 * np.pi / T, loc=mu, scale=sf) * (2 * np.pi / T**2)
    mT = np.trapezoid(T * pdf, T)
    return float(np.sqrt(np.trapezoid(T**2 * pdf, T) - mT**2))


def signed_root(d):
    return float(np.sign(d) * np.sqrt(abs(d))) if np.isfinite(d) else np.nan


# ---------------------------------------------------------------------------
# one shard
# ---------------------------------------------------------------------------
def run_shard(scn, rep, seed, args, design, device):
    t_shard = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    times = design["times"]
    sig_h = sigma_profile(scn, times)

    adata = simulate_experiment(design, sig_h, rng)
    lib = adata.obs["Area"].values.astype(float)
    area_ref = np.array(adata.obs["Area"].values, dtype=float, copy=True)  # guard reference
    obs = adata.obs

    # --- fit (fit error included) ---
    t0 = time.time()
    cmodel = fit_model(adata, lib, device, args.n_epochs)
    fit_s = time.time() - t0
    sf_log = []
    size_factor_guard("generation (per-cell Area)", adata.obs["Area"].values, lib, sf_log)
    size_factor_guard("fit counts= / cmodel.counts", nmp(cmodel.counts), area_ref, sf_log)

    # --- frame diagnostics: refit frame vs generator frame ---
    pm = np.asarray(cmodel.post_mode_c, dtype=float)
    th = obs["true_phase"].values.astype(float)
    z_shift = np.mean(np.exp(1j * (pm - th)))
    z_flip = np.mean(np.exp(1j * (pm + th)))
    _, best_mad = sr.optimal_shift(pm, th, allow_flip=True)
    frame = dict(
        scenario=scn["scenario"], scenario_id=scn["scenario_id"], replicate=rep, seed=seed,
        frame_offset_h=float(np.angle(z_shift) * rh), R_shift=float(np.abs(z_shift)),
        R_flip=float(np.abs(z_flip)), MAE_aligned_h=float(best_mad * rh),
        n_cells=int(adata.n_obs), n_epochs=args.n_epochs, fit_seconds=round(fit_s, 1),
    )
    fc_fit0 = cmodel.get_parameter_dataframe_context(np.arange(cmodel.Ng))[CTX]
    gen_c = design["fc"]["a_1"].values + 1j * design["fc"]["b_1"].values
    fit_c = fc_fit0["a_1"].values + 1j * fc_fit0["b_1"].values
    for g, zg, zf, dg, df_ in zip(design["genes"], gen_c, fit_c, design["disp"],
                                   np.asarray(cmodel.disp, dtype=float)):
        frame[f"amp_ratio_{g}"] = float(np.abs(zf) / np.abs(zg))
        # phase difference after removing the global frame offset (the gauge)
        frame[f"dphase_{g}_h"] = float(np.angle(zf / zg * np.exp(-1j * np.angle(z_shift))) * rh)
        frame[f"disp_ratio_{g}"] = float(df_ / dg)
    print(f"  [frame] offset {frame['frame_offset_h']:+.2f} h  R_shift {frame['R_shift']:.2f} "
          f"R_flip {frame['R_flip']:.2f}  MAE {frame['MAE_aligned_h']:.2f} h  (fit {fit_s:.0f}s)"
          f"  amp ratios " + " ".join(f"{frame[f'amp_ratio_{g}']:.2f}" for g in design["genes"])
          + "  disp ratios " + " ".join(f"{frame[f'disp_ratio_{g}']:.2f}"
                                        for g in design["genes"]))

    # --- realized truth per timepoint ---
    truth = {}
    for t, g in obs.groupby("ZT", observed=True):
        tp = g["true_phase"].values.astype(float)
        z = np.mean(np.exp(1j * tp))
        truth[str(int(t))] = dict(
            t=float(t), n=int(len(g)), gen_sigma_bio_h=float(g["gen_sigma_bio_h"].iloc[0]),
            realized_sigma_bio_h=float(np.sqrt(max(-2 * np.log(min(abs(z), 1.0)), 0)) * rh),
            mu_true_h=float(g["mu_known_h"].iloc[0]),
            true_circmean_h=float((np.angle(z) % (2 * np.pi)) * rh),
            # circular mean of the inferred phases (what use_circular_mean=True uses), and its
            # error against the true group mean phase, after removing the global frame offset
            mu_hat_h=float(circmean(pm[(obs["ZT"] == t).values], high=2 * np.pi, low=0) * rh),
        )
    for k, v in truth.items():
        d = (v["mu_hat_h"] - v["true_circmean_h"]) / rh - np.angle(z_shift)
        v["mu_hat_err_h"] = float(np.angle(np.exp(1j * d)) * rh)

    base = dict(scenario=scn["scenario"], scenario_id=scn["scenario_id"], replicate=rep,
                seed=seed, n_epochs=args.n_epochs, n_sim_runs=args.n_sim_runs,
                n_grid=args.n_grid)

    grid_s = grid_tp_s = 0.0
    grid_rows, df_grid, df_grid_tp = [], None, None
    if not args.hier_only:  # (the hierarchical estimator needs no sigma=0 grid)
        # --- the sigma=0 grid, simulated ONCE per shard, shared by both circ settings ---
        n_cpg = args.n_cells_per_gridpoint or int(np.median(list(design["n_t"].values())))
        t0 = time.time()
        df_grid = cmodel.simulate_technical_grid(
            adata=adata, context_col="celltype", layer_to_use="spliced", n_grid=args.n_grid,
            n_cells_per_gridpoint=n_cpg, device=device, n_sim_runs=args.n_sim_runs,
            library_size_vec=lib, seed_sim=seed + 1, posterior_cell_chunk=args.posterior_cell_chunk,
        )
        size_factor_guard("grid pooled library_size_vec", lib, area_ref, sf_log)
        grid_s = time.time() - t0
        # per-timepoint grids: simulate_technical_grid on the timepoint's cells only, so the twin
        # grid resamples THAT timepoint's Area; relabel its context to the timepoint and call the
        # deconvolution with context_col="ctx_tp", which pairs each group with its own grid
        # (calling estimate_phase_desynchrony on an adata subset is not possible: its results frame
        # reads the full cmodel.post_mode_c).
        t0 = time.time()
        tp_grids = []
        for t in times:
            m = (obs["ZT"].values == t)
            sub = adata[m].copy()
            size_factor_guard(f"grid tp{int(t)} library_size_vec", lib[m], area_ref[m], sf_log)
            g = cmodel.simulate_technical_grid(
                adata=sub, context_col="celltype", layer_to_use="spliced", n_grid=args.n_grid,
                n_cells_per_gridpoint=int(m.sum()), device=device, n_sim_runs=args.n_sim_runs,
                library_size_vec=lib[m], seed_sim=seed + 100 + int(t),
                posterior_cell_chunk=args.posterior_cell_chunk,
            )
            g["context"] = f"tp{int(t)}"
            tp_grids.append(g)
        df_grid_tp = pd.concat(tp_grids, ignore_index=True)
        adata.obs["ctx_tp"] = ["tp%d" % int(z) for z in obs["ZT"].values]
        grid_tp_s = time.time() - t0
        curve, _ = grid_variance_curve(df_grid)
        rcurve = grid_resultant_curve(df_grid)
        grid_rows = [
            dict(base, grid_idx=int(r.grid_idx), grid_phase_h=float(r.grid_phase * rh),
                 f_rad2=float(r.f), f_h=float(np.sqrt(r.f) * rh),
                 rho_abs=float(rr.rho_abs), rho_dir_h=float(rr.rho_dir * rh),
                 n_cells_per_gridpoint=n_cpg)
            for r, rr in zip(curve.itertuples(), rcurve.itertuples())
        ]

    shell1, shell2, trend = [], [], []
    desync_kw = dict(
        adata=adata, ext_phase=th, context_col="celltype", sample_col="ZT",
        ext_time_col="mu_known_h", n_cells=TWIN_N_CELLS, n_epochs_training=TWIN_N_EPOCHS,
        library_size_vec=lib, device=device, clamp_bio_variance=CLAMP,
        n_sim_runs=args.n_sim_runs, posterior_cell_chunk=args.posterior_cell_chunk,
        post_estimator="post_mode",
    )

    def record(model, circ, tab, seconds):
        """tab: one row per timepoint with sample_name, Data_cSTD, Technical_cSTD, Bio_cSTD,
        flag, D_h2 (variance estimate in h^2; twin/oracle signed), group_size, extras."""
        rows = []
        for _, r in tab.iterrows():
            tk = str(int(float(r["sample_name"])))
            tr = truth[tk]
            flag = str(r["flag"])
            D = float(r["D_h2"])
            bio = float(r["Bio_cSTD"])
            if model in ("twin", "oracle", "oracle_gen"):
                filled = float(np.sqrt(max(D, 0.0))) if np.isfinite(D) else np.nan
                var_est = D
            else:
                filled = bio if flag == "ok" else (0.0 if flag == "below_floor" else np.nan)
                var_est = bio**2 if flag == "ok" else (0.0 if flag == "below_floor" else np.nan)
            row = dict(
                base, model=model, circ=circ, t=tr["t"], n_cells=tr["n"],
                group_size=float(r["group_size"]), gen_sigma_bio_h=tr["gen_sigma_bio_h"],
                realized_sigma_bio_h=tr["realized_sigma_bio_h"], mu_true_h=tr["mu_true_h"],
                mu_hat_h=tr["mu_hat_h"], mu_hat_err_h=tr["mu_hat_err_h"],
                Data_cSTD_h=float(r["Data_cSTD"]), Technical_cSTD_h=float(r["Technical_cSTD"]),
                Bio_cSTD_h=bio, flag=flag, D_h2=D, var_est_h2=var_est,
                bio_signed_h=signed_root(D), bio_filled_h=filled,
                error_h=bio - tr["realized_sigma_bio_h"],
                error_filled_h=filled - tr["realized_sigma_bio_h"],
                error_signed_h=signed_root(D) - tr["realized_sigma_bio_h"],
                MAE_h=float(r.get("MAE", np.nan)), seconds=round(seconds, 1),
            )
            for c in ("deconv_mu_h", "deconv_f_mu_h", "deconv_rho0_abs", "deconv_pred_dir",
                      "deconv_data_dir", "deconv_neg_tech", "deconv_sigma_h", "eps_rad2",
                      "V_oracle_rad2", "hier_flag", "ci_lo_h", "ci_hi_h", "covered",
                      "hier_mu_h", "loglik_max"):
                if c in tab.columns:
                    row[c] = r[c]
            rows.append(row)
        s1 = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
        shell1.extend(s1.to_dict("records"))

        # --- Shell 2 (Eq. 16), pooled over timepoints, weights = group sizes ---
        for scope, keep in (("all", np.ones(len(s1), bool)), ("excl10", s1["t"].values != EXCL_T)):
            ss = s1[keep]
            wts = ss["group_size"].values
            tru2 = ss["realized_sigma_bio_h"].values ** 2
            ident = np.isfinite(ss["Bio_cSTD_h"].values) & (ss["flag"].values == "ok")
            if model in ("twin", "oracle", "oracle_gen"):
                ident = np.isfinite(ss["D_h2"].values) & (ss["D_h2"].values >= 0)
            D = ss["D_h2"].values.astype(float)
            fm = np.isfinite(ss["var_est_h2"].values)

            def wmean(x, m):
                return float(np.sum(wts[m] * x[m]) / np.sum(wts[m])) if m.any() else np.nan

            D_id = wmean(D, ident)
            truth_all = float(np.sqrt(wmean(tru2, np.ones(len(ss), bool))))
            pooled = float(np.sqrt(D_id)) if np.isfinite(D_id) and D_id >= 0 else np.nan
            pooled_filled = signed_root(wmean(ss["var_est_h2"].values, fm))
            row2 = dict(
                base, model=model, circ=circ, scope=scope, n_timepoints=len(ss),
                n_unidentified=int((~ident).sum()),
                pooled_est_h=pooled, pooled_truth_h=truth_all,
                pooled_truth_ident_h=(float(np.sqrt(wmean(tru2, ident))) if ident.any()
                                      else np.nan),
                pooled_error_h=pooled - truth_all,
                pooled_filled_h=pooled_filled, pooled_filled_error_h=pooled_filled - truth_all,
                mean_realized_h=float(np.mean(ss["realized_sigma_bio_h"])),
                mean_est_filled_h=float(np.nanmean(ss["bio_filled_h"])),
            )
            if model == "twin":
                allm = np.isfinite(D)
                row2["pooled_signed_all_h"] = signed_root(wmean(D, allm))
                row2["pooled_signed_all_error_h"] = row2["pooled_signed_all_h"] - truth_all
            shell2.append(row2)

            # --- trend fits on the same subset ---
            t = ss["t"].values.astype(float)
            tru = ss["realized_sigma_bio_h"].values
            ys = dict(
                paper=(ss["bio_filled_h"].values, tru, paper_fit),
                paper_nan=(ss["Bio_cSTD_h"].values, tru, paper_fit),
                lin_sigma=(ss["bio_filled_h"].values, tru, ols_fit),
                lin_var=(ss["var_est_h2"].values, tru**2, ols_fit),
            )
            gen_s = ols_fit(t, ss["gen_sigma_bio_h"].values)[0]
            for fit_name, (y, ytrue, fn) in ys.items():
                s, b = fn(t, y.astype(float))
                st, bt = fn(t, ytrue.astype(float))
                trend.append(dict(
                    base, model=model, circ=circ, scope=scope, fit=fit_name,
                    n_pts=int(np.isfinite(y).sum()), slope=s, intercept=b,
                    truth_slope=st, truth_intercept=bt, slope_error=s - st,
                    gen_slope=gen_s if fit_name != "lin_var" else np.nan,
                    sigma_T=sigma_T_of(s) if fit_name != "lin_var" else np.nan,
                    truth_sigma_T=sigma_T_of(st) if fit_name != "lin_var" else np.nan,
                ))
        err = s1["error_filled_h"].values
        print(f"  [{scn['scenario']} r{rep}] {model:13s} circ={circ!s:5s} "
              f"MAE(filled)={np.nanmean(np.abs(err)):.2f} bias={np.nanmean(err):+.2f} "
              f"flags={s1.flag.value_counts().to_dict()} ({seconds:.0f}s)")
        return s1

    ref_s1 = None
    for circ in (True, False):
        for est in ([] if args.hier_only else ESTIMATORS):
            torch.manual_seed(seed)
            np.random.seed(seed)
            t0 = time.time()
            kw = dict(desync_kw, sigma_tech_method=est["sigma_tech_method"],
                      use_circular_mean=circ, seed_sim=seed)
            size_factor_guard(f"{est['model']} circ={circ} lib_vec", kw["library_size_vec"],
                              area_ref, sf_log)
            if est["grid"] == "pooled":
                kw.update(tech_grid=df_grid,
                          n_grid=args.n_grid, n_cells_per_gridpoint=n_cpg)
            elif est["grid"] == "pertp":
                kw.update(tech_grid=df_grid_tp,
                          n_grid=args.n_grid, context_col="ctx_tp")
            df_d = cmodel.estimate_phase_desynchrony(**kw)
            el = time.time() - t0
            tab = df_d.copy()
            if est["sigma_tech_method"] == "simulation":
                tab["D_h2"] = tab["Data_cSTD"] ** 2 - tab["Technical_cSTD"] ** 2
                tab["flag"] = np.where(tab["D_h2"] >= 0, "ok", "below_floor")
            else:
                tab["flag"] = tab["deconv_flag"].astype(str)
                tab["D_h2"] = np.where(tab["flag"] == "ok", tab["Bio_cSTD"] ** 2, np.nan)
            s1 = record(est["model"], circ, tab, el)
            # cross-check vs scritmo's own Shell-2 aggregator (all 12 timepoints)
            if est["grid"] != "pertp":  # (pertp: one context per timepoint -> no single pool)
                dm = desync_means(df_d.copy(), clamp_bio_variance=False)
                shell2[-2]["desync_means_bio_h"] = float(dm["Bio_cSTD"].iloc[0])
            if ref_s1 is None:
                ref_s1 = s1
    # --- HIERARCHICAL likelihood estimator (hierarchical.py): no twin, no grid, no circ switch.
    # Full per-cell posterior on a fine grid, the Area passed explicitly as the size factor.
    # mu_b and sigma_b are fitted jointly per timepoint; sigma is the wrapped normal SD of the
    # group's true phases, the same quantity as the realized truth.
    if args.hier or args.hier_only:
        t0 = time.time()
        size_factor_guard("hier posterior counts=", lib, area_ref, sf_log)
        dev_h = cmodel.m_g.device
        y_h = torch.tensor(np.asarray(adata.layers["spliced"]), dtype=torch.float32,
                           device=dev_h).unsqueeze(0)
        c_h = torch.tensor(lib[:, None], dtype=torch.float32, device=dev_h)
        post = cmodel.get_phase_posteriors(y_h, counts=c_h, n_theta=args.n_theta_hier,
                                           cell_chunk=args.posterior_cell_chunk)
        phi_h = np.arange(args.n_theta_hier) * 2 * np.pi / args.n_theta_hier
        hrows = []
        for tk in sorted(truth, key=lambda k: truth[k]["t"]):
            m = (obs["ZT"].astype(int).astype(str) == tk).values
            e = solve_hierarchical(post[:, m], phi_h)
            tr_h = truth[tk]["realized_sigma_bio_h"]
            lo, hi = e["ci_lo"] * rh, e["ci_hi"] * rh
            hrows.append(dict(
                sample_name=tk, Data_cSTD=float(sr.cSTD(pm[m]) * rh), Technical_cSTD=np.nan,
                Bio_cSTD=e["sigma"] * rh, flag="ok" if np.isfinite(e["sigma"]) else "fail",
                D_h2=(e["sigma"] * rh) ** 2, group_size=int(m.sum()), MAE=np.nan,
                hier_flag=e["flag"], ci_lo_h=lo, ci_hi_h=hi, covered=bool(lo <= tr_h <= hi),
                hier_mu_h=e["mu"] * rh, loglik_max=e["loglik_max"],
            ))
        record("hier_wn", "na", pd.DataFrame(hrows), time.time() - t0)

    # every estimator saw the same data: Data_cSTD must agree across models and circ settings
    _rows = [r for r in shell1 if r["model"] != "hier_wn"]  # (hier_wn: its own Data_cSTD)
    if _rows:
        _chk = pd.DataFrame(_rows).groupby("t")["Data_cSTD_h"].agg(lambda x: x.max() - x.min())
        assert float(_chk.max()) < 1e-6, f"Data_cSTD differs across estimators: {_chk.max()}"

    # --- ORACLES: each timepoint re-simulated at its ACTUAL true phases + library sizes ---
    #   oracle      the REFIT model generates (the floor the task defines: what a perfect twin
    #               built from the fitted model could reach; contains the fit/model mismatch)
    #   oracle_gen  the TRUE generator generates, the refit model infers -> V_oracle_gen has the
    #               same expectation as V_t (T_bar + B_bar of the data), so V_t - V_oracle_gen is
    #               zero mean noise and oracle_gen = sigma_true + noise by construction. The gap
    #               oracle - oracle_gen isolates the fit error.
    fc_fit = cmodel.get_parameter_dataframe_context(np.arange(cmodel.Ng))[CTX]
    tkeys = sorted(truth, key=lambda k: truth[k]["t"])
    for oname, fc_gen, disp_gen, oseed in ([] if args.hier_only else [
        ("oracle", fc_fit, cmodel.disp, seed + 2),
        ("oracle_gen", design["fc"], design["disp"], seed + 3),
    ]):
        t0 = time.time()
        torch.manual_seed(oseed)
        np.random.seed(oseed)
        gen, libs, names = [], [], []
        for run in range(args.n_oracle_runs):
            for tk in tkeys:
                m = (obs["ZT"].astype(int).astype(str) == tk).values
                if run == 0:
                    size_factor_guard(f"{oname} tp{tk} seq_depths", lib[m], area_ref[m], sf_log)
                gen.append(simulate_data_no_context(
                    phases=th[m], seq_depths=lib[m], fourier_coefficients=fc_gen,
                    context_label=CTX, noise_model=cmodel.noise_model, dispersion=disp_gen,
                ))
                libs.append(lib[m])
                names.extend([f"{tk}_run{run}"] * int(m.sum()))
        res = _infer_phases_for_context(
            generated_data=np.concatenate(gen, axis=0), library_sizes=np.concatenate(libs),
            fourier_coefficients=fc_fit, cmodel=cmodel, device=device, context_label=CTX,
            simulated_sample_names=names, s_ext_time=[0.0] * len(names),
            s_true_time=[0.0] * len(names), n_epochs_training=0,
            posterior_cell_chunk=args.posterior_cell_chunk,
        )
        df_o = pd.DataFrame(res)
        df_o["tk"] = df_o["sample_name"].str.replace(r"_run\d+$", "", regex=True)
        df_o["run"] = df_o["sample_name"].str.extract(r"run(\d+)$")[0]
        v_or = (df_o.groupby(["tk", "run"])["post_mode"]
                .apply(lambda x: float(sr.cSTD(x.values) ** 2)).groupby("tk").mean())
        orows = []
        for tk in tkeys:
            rr = ref_s1[ref_s1["t"] == truth[tk]["t"]].iloc[0]
            V = (rr["Data_cSTD_h"] / rh) ** 2
            s2 = (truth[tk]["realized_sigma_bio_h"] / rh) ** 2
            eps = V - float(v_or[tk])
            est2 = s2 + eps
            orows.append(dict(
                sample_name=tk, Data_cSTD=rr["Data_cSTD_h"],
                Technical_cSTD=float(np.sqrt(max(float(v_or[tk]) - s2, 0.0)) * rh),
                Bio_cSTD=float(np.sqrt(est2) * rh) if est2 >= 0 else np.nan,
                flag="ok" if est2 >= 0 else "below_floor", D_h2=est2 * rh**2,
                group_size=rr["group_size"], MAE=rr["MAE_h"], eps_rad2=eps,
                V_oracle_rad2=float(v_or[tk]),
            ))
        record(oname, "na", pd.DataFrame(orows), time.time() - t0)

    frame["grid_seconds"] = round(grid_s, 1)
    frame["grid_tp_seconds"] = round(grid_tp_s, 1)
    frame["size_factor_checks"] = len(sf_log)
    frame["size_factor_all_match"] = bool(all(r["match"] for r in sf_log))
    frame["shard_seconds"] = round(time.time() - t_shard, 1)
    print(f"  [timing] {scn['scenario']} r{rep}: fit {fit_s:.0f}s grid {grid_s:.0f}s "
          f"grid_tp {grid_tp_s:.0f}s "
          f"total {time.time() - t_shard:.0f}s")
    del cmodel
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return shell1, shell2, trend, [frame], grid_rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario-ids", default=None, help="0=ramp, 1=null (default both)")
    p.add_argument("--replicates", type=int, default=10)
    p.add_argument("--replicate-ids", default=None)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--n-epochs", type=int, default=N_EPOCHS)
    p.add_argument("--n-sim-runs", type=int, default=N_SIM_RUNS)
    p.add_argument("--n-oracle-runs", type=int, default=5)
    p.add_argument("--n-grid", type=int, default=24)
    p.add_argument("--n-cells-per-gridpoint", type=int, default=None,
                   help="default: median cells per timepoint (match n_b)")
    p.add_argument("--posterior-cell-chunk", type=int, default=50000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--hier", action="store_true",
                   help="also run the hierarchical likelihood estimator (model hier_wn)")
    p.add_argument("--hier-only", action="store_true",
                   help="refit and run ONLY the hierarchical estimator (no twin, grids, oracles); "
                        "use a separate --out prefix")
    p.add_argument("--n-theta-hier", type=int, default=240,
                   help="phase grid of the posterior fed to the hierarchical estimator")
    p.add_argument("--list", action="store_true")
    p.add_argument("--out", default=os.path.join(RESULTS2, "sim_ramp_fish"),
                   help="output PREFIX; writes <prefix>_{shell1,shell2,trend,frame,grid}.csv")
    return p.parse_args()


KINDS = ("shell1", "shell2", "trend", "frame", "grid")


def main():
    args = parse_args()
    design = load_design()
    if args.list:
        print(f"frame offset delta = {design['delta'] * rh:.3f} h")
        for scn in SCENARIOS:
            s = sigma_profile(scn, design["times"])
            print(scn["scenario_id"], scn["scenario"],
                  dict(zip(design["times"].astype(int), np.round(s, 3))))
        print("n_t:", design["n_t"])
        return
    scns = SCENARIOS
    if args.scenario_ids:
        wanted = {int(x) for x in args.scenario_ids.split(",")}
        scns = [s for s in SCENARIOS if s["scenario_id"] in wanted]
    reps = ([int(x) for x in args.replicate_ids.split(",")] if args.replicate_ids
            else list(range(args.replicates)))
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    prefix = args.out[:-4] if args.out.endswith(".csv") else args.out
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    print(f"[ramp-fish] {len(scns)} scenario(s) x {len(reps)} replicate(s) | device={device} "
          f"| delta={design['delta'] * rh:.2f} h | n_epochs={args.n_epochs} "
          f"n_sim_runs={args.n_sim_runs}")
    out = {k: [] for k in KINDS}
    t_start = time.time()
    for scn in scns:
        for rep in reps:
            seed = args.seed0 + 1000 * scn["scenario_id"] + rep
            res = run_shard(scn, rep, seed, args, design, device)
            for k, v in zip(KINDS, res):
                out[k].extend(v)
            for k, v in out.items():
                pd.DataFrame(v).to_csv(f"{prefix}_{k}.csv", index=False)
    print(f"\n[ramp-fish] SUCCESS ({time.time() - t_start:.0f}s) -> {prefix}_*.csv")


if __name__ == "__main__":
    main()
