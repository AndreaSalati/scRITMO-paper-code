"""
R2 (round 2) points 3b/3c, RNA-seq arm: scRNA-seq simulation with a sigma_bio that CHANGES across
time points inside ONE simulation, refit and decomposed with the production pipeline.

Sibling of run_sim_ramp_fish.py (SABER-FISH digital twin). Same outputs, same estimators, but the
data are 15 clock genes at a genome wide sequencing depth (3k / 10k / 30k UMI per cell) instead of
4 smFISH genes with cell Area as size factor.

GENERATOR   scritmo.ml.simulations.simulations.simulate_data(phi_sim=...) with the Clock Reference
            template (ccg_zhang_context.csv) distorted by N(0, rho) on a_1, b_1 (rho = 0.25, as in
            run_sim_deconv.py), NB noise, scalar dispersion. Nothing is hand rolled.
DESIGN      12 time points x n_cells_per_tp cells (default 500).
              day12     ZT 0, 2, ..., 22            (one day, every phase once)
              twoday12  ZT 0, 4, ..., 44            (two days, 6 phases twice; the FISH layout)
TRUE PHASES wrapped normal around mu_t = ZT_t * omega with SD sigma_bio(t); its circular SD
            sqrt(-2 ln R) equals sigma exactly. Truth = the REALIZED circular SD per time point.
SCENARIOS   zero       sigma = 0 everywhere (sanity: Bio must be about 0 at every depth)
            null       constant 2.25 h (the mean of the ramp)
            ramp       linear 1.0 h -> 3.5 h in ZT order
            cos_pk10   1.5 * (1 + cos(2 pi (ZT - 10) / 24)): 0 to 3 h, peak at the peak of the
                       aggregate circadian counts (ZT10), 0 h at ZT22
            cos_pk22   same, peak at ZT22 (trough of the aggregate counts), 0 h at ZT10
            The cosine ties sigma_bio to the clock phase, which is the case where the Shell 2
            cancellation of the Twin error is NOT expected to hold (framework note, Section 5.3).
LIBRARY SIZE the constant genome wide seq_depth, passed EXPLICITLY (np.full) to the generator,
            warmup_and_train(counts=), estimate_phase_desynchrony(library_size_vec=),
            simulate_technical_grid(library_size_vec=) and both oracles. size_factor_guard() asserts it
            at every call site and the shard fails if any of them differs. The data are generated
            at seq_depth, the twin uses seq_depth, so data and twin are on the same basis.
PIPELINE    one refit per (setting, replicate): fix_phase=False, k_beta=2, kill_amps=False,
            per-gene trainable dispersion (the production regime). Estimators, each with
            use_circular_mean True (published real data config, PRIMARY) and False (known phase):
              twin            sigma_tech_method="simulation" (Eq. 14)
              deconv_vector   sigma_tech_method="deconvolution", one
                              sigma=0 grid (library size is constant, so one grid is the pooled
                              and the per time point grid)
              oracle          diagnostic floor: each time point re-simulated at its ACTUAL true
                              phases with the REFIT model, re-inferred like the twin
              oracle_gen      same with the TRUE generating template; V_oracle_gen has the same
                              expectation as V, so it is sigma_true + noise by construction
OUTPUTS     results/sigma_bio_ramp/<prefix>_{shell1,shell2,trend,frame,grid}.csv (same schema as
            sim_ramp_fish_*, plus setting columns design / scenario / seq_depth). *_h = HOURS.

Usage
  conda run -n xatlas python run_sim_ramp_rnaseq.py --list
  conda run -n xatlas python run_sim_ramp_rnaseq.py --setting-ids 0 --replicate-ids 0 \
      --n-epochs 30 --n-sim-runs 2 --n-oracle-runs 1 --out /tmp/smoke/sim_ramp_rnaseq
Parallel: run_sim_ramp_rnaseq_parallel.py
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
import scanpy as sc
import torch

import scritmo as sr
import scritmo.ml as cr
from scritmo import rh, w
from scritmo.circular.von_mises import kappa2circular_std  # noqa: F401  (kept for --list docs)
from scritmo.ml.analysis_utils import desync_means
from scritmo.ml.deconvolution import grid_resultant_curve, grid_variance_curve
from scritmo.ml.simulations import simulations
from scritmo.ml.simulations.simulate_populations import _infer_phases_for_context
from scritmo.ml.simulations.simulations import simulate_data_no_context
from scritmo.ml.utils import nmp

from run_sim_ramp_fish import (  # shared trend / guard helpers (same protocol as the FISH twin)
    ols_fit,
    paper_fit,
    sigma_T_of,
    signed_root,
    size_factor_guard,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CONTEXT_REPO = os.path.dirname(os.path.dirname(HERE))  # repo root
RESULTS2 = os.path.join(CONTEXT_REPO, "results", "sigma_bio_ramp")
# the Clock Reference template (same file as <scRITMO>/ccg_zhang_context.csv)
CCG_PATH = os.path.join(CONTEXT_REPO, "data", "params_g", "ccg_zhang_context.csv")

CTX = "sim"
K_BETA = 2.0
N_THETA = 24
DISPERSION = 0.071  # csv `disp`, generation
CLAMP = False
DESIGNS = {
    "day12": list(range(0, 24, 2)),
    "twoday12": list(range(0, 48, 4)),
}
SCENARIOS = ["zero", "null", "ramp", "cos_pk10", "cos_pk22"]
RAMP_LO, RAMP_HI = 1.0, 3.5
ESTIMATORS = [
    dict(model="twin", sigma_tech_method="simulation"),
    dict(model="deconv_vector", sigma_tech_method="deconvolution"),
]


def sigma_profile(scenario, zt):
    """Generating sigma_bio(t) in hours for one scenario at the design ZTs."""
    zt = np.asarray(zt, dtype=float)
    if scenario == "zero":
        return np.zeros_like(zt)
    if scenario == "null":
        return np.full_like(zt, 0.5 * (RAMP_LO + RAMP_HI) + 0.0)
    if scenario == "ramp":
        return RAMP_LO + (RAMP_HI - RAMP_LO) * (zt - zt.min()) / (zt.max() - zt.min())
    if scenario.startswith("cos_pk"):
        pk = float(scenario.replace("cos_pk", ""))
        return 1.5 * (1.0 + np.cos(2 * np.pi * (zt - pk) / 24.0))
    raise ValueError(scenario)


def build_grid(designs, scenarios, depths):
    grid, i = [], 0
    for d in designs:
        for s in scenarios:
            for dep in depths:
                grid.append(dict(setting_id=i, design=d, scenario=s, seq_depth=int(dep),
                                 condition=f"{d}_{s}_d{int(dep)}"))
                i += 1
    return grid


def distorted_template(beta_true, rho, rng):
    """Copy beta and add N(0, rho) to a_1 and b_1 of all genes (Cartesian form; generation reads
    only a_1/b_1), then resync phase/amp. Same operation as run_disease_disentangle."""
    b = beta_true.copy()
    if rho and rho > 0:
        b["a_1"] = b["a_1"].values + rng.normal(0.0, rho, size=b.shape[0])
        b["b_1"] = b["b_1"].values + rng.normal(0.0, rho, size=b.shape[0])
        b.get_amp(inplace=True)
    return b


def sim_counts_vec(n_cells, seq_depth):
    """The ONE size factor vector: constant genome wide depth, used at every call site."""
    return np.full(int(n_cells), float(seq_depth), dtype=np.float32)


def simulate_experiment(setting, zt, sig_h, n_per_tp, gen_template, device, rng):
    phis, names, ztl, sig_c = [], [], [], []
    for t, s_h in zip(zt, sig_h):
        mu = (t * w) % (2 * np.pi)
        phis.append((mu + rng.normal(0.0, s_h / rh, size=n_per_tp)) % (2 * np.pi))
        names += [f"zt{int(t)}"] * n_per_tp
        ztl += [float(t)] * n_per_tp
        sig_c += [float(s_h)] * n_per_tp
    phi = np.concatenate(phis)
    _mp, data_c, phi_sim, _pop = simulations.simulate_data(
        n_cells=len(phi), seq_depth=setting["seq_depth"], genes_parameters=gen_template,
        device=device, n_theta=N_THETA, dispersion=DISPERSION, population_kappa=None,
        n_pop=None, phi_sim=phi,
    )
    X = data_c[0].cpu().numpy()
    adata = sc.AnnData(X)
    adata.var_names = list(gen_template.index)
    adata.layers["spliced"] = X.copy()
    adata.obs["true_phase"] = np.asarray(phi_sim.cpu().numpy(), dtype=float)
    adata.obs["sample_name"] = names
    adata.obs["ZT"] = ztl
    adata.obs["ZTmod"] = np.mod(ztl, 24.0)
    adata.obs["gen_sigma_bio_h"] = sig_c
    adata.obs["context"] = CTX
    adata.obs["counts"] = sim_counts_vec(adata.n_obs, setting["seq_depth"])
    return adata


def fit_model(adata, beta_true, seq_depth, n_epochs, batch_size, device):
    cmodel, _l, _m = cr.warmup_and_train(
        adata, params_g=beta_true.copy(), context=adata.obs["context"].values,
        context_mode="none", fix_phase=False, k_beta=K_BETA, kill_amps=False,
        fix_disp_val="gene", init_mean=True,
        counts=sim_counts_vec(adata.n_obs, seq_depth),
        n_epochs=n_epochs, batch_size=min(batch_size, adata.n_obs), n_theta=N_THETA,
        n_theta_post=100, true_phase=adata.obs["true_phase"].values, device=device,
    )
    return cmodel


# ---------------------------------------------------------------------------
def run_shard(setting, rep, seed, args, beta_true, device):
    t_shard = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    seq_depth = setting["seq_depth"]
    zt = np.asarray(DESIGNS[setting["design"]], dtype=float)
    sig_h = sigma_profile(setting["scenario"], zt)

    gen_template = distorted_template(beta_true, args.rho, rng)
    adata = simulate_experiment(setting, zt, sig_h, args.n_cells_per_tp, gen_template, device, rng)
    obs = adata.obs
    th = obs["true_phase"].values.astype(float)
    counts_vec = sim_counts_vec(adata.n_obs, seq_depth)
    ref = np.full(adata.n_obs, float(seq_depth))
    sf_log = []

    t0 = time.time()
    cmodel = fit_model(adata, beta_true, seq_depth, args.n_epochs, args.batch_size, device)
    fit_s = time.time() - t0
    size_factor_guard("fit counts= / cmodel.counts", nmp(cmodel.counts), ref, sf_log)

    pm = np.asarray(cmodel.post_mode_c, dtype=float)
    _, best_mad = sr.optimal_shift(pm, th, allow_flip=True)
    frame = dict(
        setting_id=setting["setting_id"], design=setting["design"],
        scenario=setting["scenario"], seq_depth=seq_depth, replicate=rep, seed=seed,
        MAE_aligned_h=float(best_mad * rh), n_cells=int(adata.n_obs), n_epochs=args.n_epochs,
        fit_seconds=round(fit_s, 1),
    )
    print(f"  [frame] MAE {frame['MAE_aligned_h']:.2f} h (fit {fit_s:.0f}s)")

    truth = {}
    for name, g in obs.groupby("sample_name", observed=True):
        z = np.mean(np.exp(1j * g["true_phase"].values.astype(float)))
        truth[str(name)] = dict(
            t=float(g["ZT"].iloc[0]), phase_h=float(g["ZTmod"].iloc[0]), n=int(len(g)),
            gen_sigma_bio_h=float(g["gen_sigma_bio_h"].iloc[0]),
            realized_sigma_bio_h=float(np.sqrt(max(-2 * np.log(min(abs(z), 1.0)), 0)) * rh),
        )

    base = dict(setting_id=setting["setting_id"], design=setting["design"],
                scenario=setting["scenario"], seq_depth=seq_depth, replicate=rep, seed=seed,
                n_epochs=args.n_epochs, n_sim_runs=args.n_sim_runs, n_grid=args.n_grid)

    n_cpg = args.n_cells_per_gridpoint or args.n_cells_per_tp
    t0 = time.time()
    df_grid = cmodel.simulate_technical_grid(
        adata=adata, context_col="context", layer_to_use="spliced", n_grid=args.n_grid,
        n_cells_per_gridpoint=n_cpg, device=device, n_sim_runs=args.n_sim_runs,
        library_size_vec=counts_vec, seed_sim=seed + 1,
        posterior_cell_chunk=args.posterior_cell_chunk,
    )
    size_factor_guard("grid library_size_vec", counts_vec, ref, sf_log)
    grid_s = time.time() - t0
    curve, _ = grid_variance_curve(df_grid)
    rcurve = grid_resultant_curve(df_grid)
    grid_rows = [
        dict(base, grid_idx=int(r.grid_idx), grid_phase_h=float(r.grid_phase * rh),
             f_rad2=float(r.f), f_h=float(np.sqrt(r.f) * rh), rho_abs=float(rr.rho_abs),
             rho_dir_h=float(rr.rho_dir * rh), n_cells_per_gridpoint=n_cpg)
        for r, rr in zip(curve.itertuples(), rcurve.itertuples())
    ]

    shell1, shell2, trend = [], [], []
    desync_kw = dict(
        adata=adata, ext_phase=th, context_col="context", sample_col="sample_name",
        ext_time_col="ZTmod", post_estimator="post_mode", allow_flip=True,
        n_epochs_training=0, library_size_vec=counts_vec, device=device,
        clamp_bio_variance=CLAMP, n_sim_runs=args.n_sim_runs,
        posterior_cell_chunk=args.posterior_cell_chunk,
    )

    def record(model, circ, tab, seconds):
        rows = []
        for _, r in tab.iterrows():
            tr = truth[str(r["sample_name"])]
            flag, D, bio = str(r["flag"]), float(r["D_h2"]), float(r["Bio_cSTD"])
            if model in ("twin", "oracle", "oracle_gen"):
                filled = float(np.sqrt(max(D, 0.0))) if np.isfinite(D) else np.nan
                var_est = D
            else:
                filled = bio if flag == "ok" else (0.0 if flag == "below_floor" else np.nan)
                var_est = bio**2 if flag == "ok" else (0.0 if flag == "below_floor" else np.nan)
            row = dict(
                base, model=model, circ=circ, t=tr["t"], phase_h=tr["phase_h"],
                n_cells=tr["n"], group_size=float(r["group_size"]),
                gen_sigma_bio_h=tr["gen_sigma_bio_h"],
                realized_sigma_bio_h=tr["realized_sigma_bio_h"],
                Data_cSTD_h=float(r["Data_cSTD"]), Technical_cSTD_h=float(r["Technical_cSTD"]),
                Bio_cSTD_h=bio, flag=flag, D_h2=D, var_est_h2=var_est,
                bio_signed_h=signed_root(D), bio_filled_h=filled,
                error_h=bio - tr["realized_sigma_bio_h"],
                error_filled_h=filled - tr["realized_sigma_bio_h"],
                error_signed_h=signed_root(D) - tr["realized_sigma_bio_h"],
                MAE_h=float(r.get("MAE", np.nan)), seconds=round(seconds, 1),
            )
            for c in ("deconv_pred_dir", "deconv_data_dir", "deconv_neg_tech", "deconv_sigma_h",
                      "eps_rad2", "V_oracle_rad2"):
                if c in tab.columns:
                    row[c] = r[c]
            rows.append(row)
        s1 = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
        shell1.extend(s1.to_dict("records"))

        # Shell 2 (Eq. 16): weighted by group size
        wts = s1["group_size"].values
        tru2 = s1["realized_sigma_bio_h"].values ** 2
        D = s1["D_h2"].values.astype(float)
        if model in ("twin", "oracle", "oracle_gen"):
            ident = np.isfinite(D) & (D >= 0)
        else:
            ident = np.isfinite(s1["Bio_cSTD_h"].values) & (s1["flag"].values == "ok")
        fm = np.isfinite(s1["var_est_h2"].values)

        def wmean(x, m):
            return float(np.sum(wts[m] * x[m]) / np.sum(wts[m])) if m.any() else np.nan

        D_id = wmean(D, ident)
        truth_all = float(np.sqrt(wmean(tru2, np.ones(len(s1), bool))))
        pooled = float(np.sqrt(D_id)) if np.isfinite(D_id) and D_id >= 0 else np.nan
        pooled_filled = signed_root(wmean(s1["var_est_h2"].values, fm))
        row2 = dict(
            base, model=model, circ=circ, n_timepoints=len(s1), n_unidentified=int((~ident).sum()),
            pooled_est_h=pooled, pooled_truth_h=truth_all, pooled_error_h=pooled - truth_all,
            pooled_filled_h=pooled_filled, pooled_filled_error_h=pooled_filled - truth_all,
            mean_realized_h=float(np.mean(s1["realized_sigma_bio_h"])),
            mean_est_filled_h=float(np.nanmean(s1["bio_filled_h"])),
        )
        if model == "twin":
            row2["pooled_signed_all_h"] = signed_root(wmean(D, np.isfinite(D)))
            row2["pooled_signed_all_error_h"] = row2["pooled_signed_all_h"] - truth_all
        shell2.append(row2)

        t = s1["t"].values.astype(float)
        tru = s1["realized_sigma_bio_h"].values
        ys = dict(
            paper=(s1["bio_filled_h"].values, tru, paper_fit),
            paper_nan=(s1["Bio_cSTD_h"].values, tru, paper_fit),
            lin_sigma=(s1["bio_filled_h"].values, tru, ols_fit),
            lin_var=(s1["var_est_h2"].values, tru**2, ols_fit),
        )
        for fit_name, (y, ytrue, fn) in ys.items():
            s, b = fn(t, y.astype(float))
            st, bt = fn(t, ytrue.astype(float))
            trend.append(dict(
                base, model=model, circ=circ, fit=fit_name, n_pts=int(np.isfinite(y).sum()),
                slope=s, intercept=b, truth_slope=st, truth_intercept=bt, slope_error=s - st,
                sigma_T=sigma_T_of(s) if fit_name != "lin_var" else np.nan,
                truth_sigma_T=sigma_T_of(st) if fit_name != "lin_var" else np.nan,
            ))
        err = s1["error_filled_h"].values
        print(f"  [{setting['condition']} r{rep}] {model:13s} circ={circ!s:5s} "
              f"MAE(filled)={np.nanmean(np.abs(err)):.2f} bias={np.nanmean(err):+.2f} "
              f"pooled={pooled:.2f} (truth {truth_all:.2f}) "
              f"flags={s1.flag.value_counts().to_dict()} ({seconds:.0f}s)")
        return s1

    ref_s1 = None
    for circ in (True, False):
        for est in ESTIMATORS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            t0 = time.time()
            kw = dict(desync_kw, sigma_tech_method=est["sigma_tech_method"],
                      use_circular_mean=circ, seed_sim=seed)
            size_factor_guard(f"{est['model']} circ={circ} lib_vec", kw["library_size_vec"],
                              ref, sf_log)
            if est["sigma_tech_method"] == "deconvolution":
                kw.update(tech_grid=df_grid, n_grid=args.n_grid,
                          n_cells_per_gridpoint=n_cpg)
            df_d = cmodel.estimate_phase_desynchrony(**kw)
            el = time.time() - t0
            tab = df_d.copy()
            tab["sample_name"] = tab["sample_name"].astype(str)
            if est["sigma_tech_method"] == "simulation":
                tab["D_h2"] = tab["Data_cSTD"] ** 2 - tab["Technical_cSTD"] ** 2
                tab["flag"] = np.where(tab["D_h2"] >= 0, "ok", "below_floor")
            else:
                tab["flag"] = tab["deconv_flag"].astype(str)
                tab["D_h2"] = np.where(tab["flag"] == "ok", tab["Bio_cSTD"] ** 2, np.nan)
            s1 = record(est["model"], circ, tab, el)
            dm = desync_means(df_d.copy(), clamp_bio_variance=False)
            shell2[-1]["desync_means_bio_h"] = float(dm["Bio_cSTD"].iloc[0])
            if ref_s1 is None:
                ref_s1 = s1
    _chk = pd.DataFrame(shell1).groupby("t")["Data_cSTD_h"].agg(lambda x: x.max() - x.min())
    assert float(_chk.max()) < 1e-6, f"Data_cSTD differs across estimators: {_chk.max()}"

    # ORACLES: each time point re-simulated at its ACTUAL true phases, constant seq_depth
    fc_fit = cmodel.get_parameter_dataframe_context(np.arange(cmodel.Ng))[CTX]
    names_sorted = sorted(truth, key=lambda k: truth[k]["t"])
    for oname, fc_gen, disp_gen, oseed in (
        ("oracle", fc_fit, cmodel.disp, seed + 2),
        ("oracle_gen", gen_template, DISPERSION, seed + 3),
    ):
        t0 = time.time()
        torch.manual_seed(oseed)
        np.random.seed(oseed)
        gen, libs, nms = [], [], []
        for run in range(args.n_oracle_runs):
            for nm in names_sorted:
                m = (obs["sample_name"].astype(str) == nm).values
                lib = np.full(int(m.sum()), float(seq_depth))
                if run == 0:
                    size_factor_guard(f"{oname} {nm} seq_depths", lib, ref[m], sf_log)
                gen.append(simulate_data_no_context(
                    phases=th[m], seq_depths=lib, fourier_coefficients=fc_gen,
                    context_label=CTX, noise_model=cmodel.noise_model, dispersion=disp_gen,
                ))
                libs.append(lib)
                nms.extend([f"{nm}_run{run}"] * int(m.sum()))
        res = _infer_phases_for_context(
            generated_data=np.concatenate(gen, axis=0), library_sizes=np.concatenate(libs),
            fourier_coefficients=fc_fit, cmodel=cmodel, device=device, context_label=CTX,
            simulated_sample_names=nms, s_ext_time=[0.0] * len(nms),
            s_true_time=[0.0] * len(nms), n_epochs_training=0,
            posterior_cell_chunk=args.posterior_cell_chunk,
        )
        df_o = pd.DataFrame(res)
        df_o["tk"] = df_o["sample_name"].str.replace(r"_run\d+$", "", regex=True)
        df_o["run"] = df_o["sample_name"].str.extract(r"run(\d+)$")[0]
        v_or = (df_o.groupby(["tk", "run"])["post_mode"]
                .apply(lambda x: float(sr.cSTD(x.values) ** 2)).groupby("tk").mean())
        orows = []
        for nm in names_sorted:
            rr = ref_s1[ref_s1["t"] == truth[nm]["t"]].iloc[0]
            V = (rr["Data_cSTD_h"] / rh) ** 2
            s2 = (truth[nm]["realized_sigma_bio_h"] / rh) ** 2
            eps = V - float(v_or[nm])
            est2 = s2 + eps
            orows.append(dict(
                sample_name=nm, Data_cSTD=rr["Data_cSTD_h"],
                Technical_cSTD=float(np.sqrt(max(float(v_or[nm]) - s2, 0.0)) * rh),
                Bio_cSTD=float(np.sqrt(est2) * rh) if est2 >= 0 else np.nan,
                flag="ok" if est2 >= 0 else "below_floor", D_h2=est2 * rh**2,
                group_size=rr["group_size"], MAE=rr["MAE_h"], eps_rad2=eps,
                V_oracle_rad2=float(v_or[nm]),
            ))
        record(oname, "na", pd.DataFrame(orows), time.time() - t0)

    frame["grid_seconds"] = round(grid_s, 1)
    frame["size_factor_checks"] = len(sf_log)
    frame["size_factor_all_match"] = bool(all(r["match"] for r in sf_log))
    frame["shard_seconds"] = round(time.time() - t_shard, 1)
    print(f"  [timing] {setting['condition']} r{rep}: fit {fit_s:.0f}s grid {grid_s:.0f}s "
          f"total {time.time() - t_shard:.0f}s")
    del cmodel
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return shell1, shell2, trend, [frame], grid_rows


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--designs", default=",".join(DESIGNS))
    p.add_argument("--scenarios", default=",".join(SCENARIOS))
    p.add_argument("--seq-depths", default="3000,10000,30000")
    p.add_argument("--setting-ids", default=None)
    p.add_argument("--replicates", type=int, default=5)
    p.add_argument("--replicate-ids", default=None)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--rho", type=float, default=0.25)
    p.add_argument("--n-cells-per-tp", type=int, default=500)
    p.add_argument("--n-epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-sim-runs", type=int, default=10)
    p.add_argument("--n-oracle-runs", type=int, default=5)
    p.add_argument("--n-grid", type=int, default=24)
    p.add_argument("--n-cells-per-gridpoint", type=int, default=None,
                   help="default: n_cells_per_tp")
    p.add_argument("--posterior-cell-chunk", type=int, default=20000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--list", action="store_true")
    p.add_argument("--out", default=os.path.join(RESULTS2, "sim_ramp_rnaseq"),
                   help="output PREFIX; writes <prefix>_{shell1,shell2,trend,frame,grid}.csv")
    return p.parse_args()


KINDS = ("shell1", "shell2", "trend", "frame", "grid")


def settings_from_args(args):
    grid = build_grid([s for s in args.designs.split(",") if s],
                      [s for s in args.scenarios.split(",") if s],
                      [int(x) for x in args.seq_depths.split(",") if x])
    if args.setting_ids:
        wanted = {int(x) for x in args.setting_ids.split(",")}
        grid = [g for g in grid if g["setting_id"] in wanted]
    return grid


def main():
    args = parse_args()
    grid = settings_from_args(args)
    if args.list:
        for g in grid:
            zt = np.asarray(DESIGNS[g["design"]], float)
            print(g["setting_id"], g["condition"],
                  np.round(sigma_profile(g["scenario"], zt), 2).tolist())
        return
    reps = ([int(x) for x in args.replicate_ids.split(",")] if args.replicate_ids
            else list(range(args.replicates)))
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    beta_true = sr.Beta(CCG_PATH)
    prefix = args.out[:-4] if args.out.endswith(".csv") else args.out
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    print(f"[ramp-rnaseq] {len(grid)} setting(s) x {len(reps)} replicate(s) | device={device} "
          f"| n_cells_per_tp={args.n_cells_per_tp} n_epochs={args.n_epochs} "
          f"n_sim_runs={args.n_sim_runs} | CCG={CCG_PATH}")
    out = {k: [] for k in KINDS}
    t_start = time.time()
    for setting in grid:
        for rep in reps:
            seed = args.seed0 + 1000 * setting["setting_id"] + rep
            res = run_shard(setting, rep, seed, args, beta_true, device)
            for k, v in zip(KINDS, res):
                out[k].extend(v)
            for k, v in out.items():
                pd.DataFrame(v).to_csv(f"{prefix}_{k}.csv", index=False)
    print(f"\n[ramp-rnaseq] SUCCESS ({time.time() - t_start:.0f}s) -> {prefix}_*.csv")


if __name__ == "__main__":
    main()
