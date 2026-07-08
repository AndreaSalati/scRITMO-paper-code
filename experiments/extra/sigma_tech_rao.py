"""sigma_tech_rao.py -- analytic Cramer-Rao (CRB) approximation to sigma_tech, validated
against the canonical model-twin simulation (the same twin estimate_phase_desynchrony uses).

sigma_tech is the phase-estimation noise of a perfectly-synchronized population. Under the NB
single-harmonic model its variance floor is 1 / Fisher-information-of-phase, so it has a closed
form computable from the fitted gene parameters -- NO simulation grid needed:

    mu_g(theta)   = s * exp(a_0_g + A_g * cos(theta - phi_g))          # the model's own mean
    I(theta, s)   = sum_g  A_g^2 * sin^2(theta - phi_g) * mu_g / (1 + mu_g * disp_g)
    sigma_tech    = 1 / sqrt(I(theta, s))                              # radians; *rh -> hours

Convention check (resolved -- derived from scritmo's model_formula + compute_nb_params):
  * NB mean  mu = counts * exp(a_0 + A cos(theta - phi)), so b_g = a_0 (log-mesor), s = counts.
  * compute_nb_params uses r = 1/disp and Var = mu + disp*mu^2, i.e. scritmo's `disp` is the
    overdispersion alpha. The Fisher weight mu/(1+mu/r_g) becomes mu/(1 + mu*disp_g). Getting
    this wrong silently breaks the high-depth floor.
  * `s` (cmodel.counts, the realized per-cell panel sum) and `a_0_hat` come from the SAME fitted
    cmodel, so mu is correct regardless of the size-factor convention used at generation. We
    assert mu(theta) rebuilt from beta_hat == the model's own model_formula() before trusting it.

WHY the model twin (not the attractor sim_seq_depths.csv): the CRB is a property of beta_hat. The
self-consistent target is the spread of MAP estimates when data is GENERATED from beta_hat and
INFERRED with beta_hat -- exactly `simulate_cell_populations(kappa=inf)`, the twin behind
estimate_phase_desynchrony's Technical_cSTD. (sim_seq_depths.csv generates from beta_TRUE and
infers with beta_hat, so its spread is not the matching quantity.) Self-consistency also makes
the formula validation robust to the cold-start amplitude collapse: even a collapsed beta_hat has
its twin spread and its CRB agree -- the depth is just uninterpretably noisy.

Per sequencing depth this driver: (1) fits beta_hat via the canonical pipeline
(`simulate_adata` -> `infer_phases`, production soft prior fix_phase=False/k_beta=2); (2) builds a
fine external-phase grid of perfectly-synchronized populations with realistic library sizes and
runs the model twin (`cmodel.simulate_cell_populations`, kappa=inf) -> sigma_tech_sim(theta);
(3) evaluates the analytic CRB sigma_tech_rao(theta, s) from the same beta_hat. It writes:

  SIGMA_TECH_RAO/betas_hat.csv  one row per (seq_depth, gene): a_0, amp, phase, disp = beta_hat
  SIGMA_TECH_RAO/twin_grid.csv  one row per (seq_depth, theta): sigma_tech_sim_h, sigma_tech_rao_h,
                                s_median, n_twin (the panel-(a)/(b) comparison data)
  SIGMA_TECH_RAO/cells_fit.csv  per-cell fit diagnostics (true_phase, post_mode, post_std, s, cad)

Notebook review/nb/sigma_tech_rao_comparison.py loads these (pure numpy/pandas, re-derives the
CRB so the formula is visible) and overlays the analytic curve on the model-twin spread.

NOTE on robustness: the production `kill_amps=True` cold-start is fragile (CUDA training is not
bit-reproducible; some seeds collapse amplitudes to ~0, MAE ~3h+). `--no-kill-amps` warm-starts
amplitudes from the reference template and refits them -- a stable production-regime beta_hat. The
CRB-vs-twin agreement holds either way; use --no-kill-amps for a clean, interpretable figure.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import circstd

# paths.py lives in experiments/ (the parent of experiments/extra/), so add the parent dir.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import REPO

import scanpy as sc
import scritmo as sr
from scritmo import rh, w  # rh = 24/(2pi) rad->hours ; w = 2pi/24 hours->rad
from scritmo.ml.simulations.pipeline import simulate_adata, infer_phases

CCG_PATH = REPO + "data/params_g/ccg_zhang_context.csv"
OUT_DIR = REPO + "results/simulations/SIGMA_TECH_RAO/"


def sigma_tech_rao(theta, s, A, phi, a_0, disp, kappa_theta=0.0):
    """Analytic Cramer-Rao sigma_tech (radians) for the NB single-harmonic model.

    theta : (...,) phase(s) in radians (broadcast against `s`).
    s     : (...,) size factor(s) (the model's per-cell `counts`).
    A,phi,a_0,disp : (G,) per-gene amplitude, acrophase[rad], log-mesor, NB overdispersion
                     (Var = mu + disp*mu^2, i.e. r_g = 1/disp).
    kappa_theta : concentration of an optional per-cell von-Mises prior on theta (posterior
                  precision ~ info + kappa_theta). 0 = the bare CRB (the uniform-grid MAP used
                  here). The phi_g soft prior does NOT enter.
    """
    theta = np.asarray(theta, dtype=float)[..., None]            # (..., 1)
    s = np.asarray(s, dtype=float)[..., None]                    # (..., 1)
    d = theta - np.asarray(phi, dtype=float)                     # (..., G)
    mu = s * np.exp(np.asarray(a_0, dtype=float) + np.asarray(A, dtype=float) * np.cos(d))
    weight = mu / (1.0 + mu * np.asarray(disp, dtype=float))     # = mu/(1+mu/r_g)
    info = np.sum(np.asarray(A, dtype=float) ** 2 * np.sin(d) ** 2 * weight, axis=-1)
    info = info + kappa_theta
    return 1.0 / np.sqrt(info)                                   # radians


def _extract_beta_hat(cmodel):
    """beta_hat from the fitted model: per-gene a_0 (log-mesor), amp, phase[rad], disp."""
    par = cmodel.get_parameter_dataframe()  # context_mode='none' -> single context
    return par[["a_0", "amp", "phase", "disp"]].copy()


def _assert_mu_consistency(cmodel, beta, s, n_theta=24, atol=1e-2):
    """Sanity gate: rebuilt mu(theta) = s*exp(a_0 + amp cos(theta-phi)) must equal the model's
    own mean (model_formula -> compute_nb_params) up to fp noise -- catches convention/scale bugs.
    The model runs in float32, so with recovered amplitudes the rebuilt mu carries ~1e-3 relative
    noise; atol=1e-2 still flags any gross convention/scale error (those are order-1)."""
    cmodel.eval()
    with torch.no_grad():
        E_xcg, _disp, counts = cmodel.model_formula(n_theta=n_theta)   # (n_theta, Nc, Ng)
        mu_model = (torch.exp(E_xcg) * counts).cpu().numpy()
    thetas = np.linspace(0, 2 * np.pi, n_theta + 1)[:-1]
    A = beta["amp"].values; phi = beta["phase"].values; a0 = beta["a_0"].values
    s = np.asarray(s, dtype=float)
    d = thetas[:, None, None] - phi[None, None, :]                     # (n_theta,1,G)
    mu_ours = s[None, :, None] * np.exp(a0[None, None, :] + A[None, None, :] * np.cos(d))
    max_rel = float(np.nanmax(np.abs(mu_ours - mu_model) / (np.abs(mu_model) + 1e-9)))
    if max_rel > atol:
        raise AssertionError(
            f"mu(theta) rebuilt from beta_hat disagrees with model_formula "
            f"(max rel err {max_rel:.2e} > {atol:.0e}) -- convention/scale bug.")
    return max_rel


def _build_phase_grid_adata(gene_names, lib_pool, n_phase, n_cells_per_phase, rng):
    """Perfectly-synchronized populations on a fine external-phase grid (0..24h), realistic
    library sizes sampled from the fit's count pool. simulate_cell_populations re-simulates the
    counts from beta_hat, so the X layer here is a placeholder; only obs + library sizes matter."""
    zt = np.linspace(0, 24, n_phase, endpoint=False)
    sample = np.repeat(np.arange(n_phase), n_cells_per_phase)
    n_tot = n_phase * n_cells_per_phase
    lib = rng.choice(lib_pool, size=n_tot, replace=True).astype(float)
    adata = sc.AnnData(np.zeros((n_tot, len(gene_names)), dtype=np.float32))
    adata.var_names = list(gene_names)
    adata.layers["spliced"] = adata.X.copy()
    adata.obs["context"] = "sim"
    adata.obs["sample_name"] = sample.astype(str)
    adata.obs["ZT"] = zt[sample]
    return adata, zt, lib


def run_depth(depth, n_cells, n_epochs, n_theta_post, dispersion, k_beta, kill_amps,
              n_phase, n_cells_per_phase, n_sim_runs, device, seed):
    # --- 1. fit beta_hat via the canonical pipeline ---
    adata_fit = simulate_adata(
        CCG_PATH, n_cells=n_cells, seq_depth=int(depth), dispersion=dispersion,
        population_kappa=None, n_pop=None, device=device, seed=seed,
    )
    res = infer_phases(
        adata_fit, CCG_PATH, n_epochs=n_epochs, k_beta=k_beta, kill_amps=kill_amps,
        n_theta_post=n_theta_post, device=device,
        constant_offset=True,   # fixed seq_depth offset (subset-of-genome sim), NOT the phase-
                                # dependent realized clock library. This also makes cmodel.counts =
                                # seq_depth, so the twin (lib_pool=s_fit) and the CRB auto-align at
                                # the fixed depth. See infer_phases docstring.
    )
    cmodel = res["cmodel"]
    beta = _extract_beta_hat(cmodel)
    s_fit = cmodel.counts.detach().cpu().numpy().reshape(-1).astype(float)
    max_rel = _assert_mu_consistency(cmodel, beta, s_fit)

    A = beta["amp"].values; phi = beta["phase"].values
    a0 = beta["a_0"].values; dsp = beta["disp"].values

    # --- 2. model twin on a fine external-phase grid (the canonical Technical floor) ---
    lib_pool = s_fit[s_fit > 0]
    rng = np.random.default_rng(seed)
    adata_grid, zt_grid, lib_grid = _build_phase_grid_adata(
        list(beta.index), lib_pool, n_phase, n_cells_per_phase, rng)
    twin = cmodel.simulate_cell_populations(
        adata_grid, context_col="context", ext_time_label="ZT", sample_label="sample_name",
        kappa=np.inf, n_cells=None, n_sim_runs=n_sim_runs,
        library_size_vec=lib_grid, device=device,
    )

    # --- 3. per phase: model-twin sigma_tech vs analytic CRB ---
    # simulate_cell_populations renames each sample to "{sample}_run{r}"; recover the base label.
    twin["base_sample"] = twin["sample_name"].str.rsplit("_run", n=1).str[0]
    rows = []
    for k, zt_h in enumerate(zt_grid):
        theta = zt_h * w                                             # radians, beta_hat frame
        modes = twin.loc[twin["base_sample"] == str(k), "post_mode"].values.astype(float)
        sig_sim = float(circstd(modes, high=2 * np.pi, low=0)) * rh  # hours
        s_k = lib_grid[adata_grid.obs["sample_name"].values == str(k)]
        rao_k = sigma_tech_rao(np.full_like(s_k, theta), s_k, A, phi, a0, dsp)
        sig_rao = float(np.nanmedian(rao_k[np.isfinite(rao_k)])) * rh  # hours
        rows.append({"seq_depth": int(depth), "theta_h": float(zt_h),
                     "sigma_tech_sim_h": sig_sim, "sigma_tech_rao_h": sig_rao,
                     "s_median": float(np.median(s_k)), "n_twin": int(modes.size)})
    grid = pd.DataFrame(rows)

    # --- 4. per-cell fit diagnostics (cheap; for the posterior-width-vs-phase secondary view) ---
    rao_fit = sigma_tech_rao(res["true_phase"], s_fit, A, phi, a0, dsp)
    cells = pd.DataFrame({
        "seq_depth": int(depth), "true_phase": res["true_phase"], "post_mode": res["post_mode_c"],
        "post_std": res["post_std_c"], "size_factor": s_fit, "cad": res["cad"],
        "sigma_tech_rao_h": rao_fit * rh,
    })
    beta_out = beta.reset_index().rename(columns={"index": "gene"})
    beta_out.insert(0, "seq_depth", int(depth))

    print(f"    depth={int(depth):>7}  MAE={res['mad']:.2f}h  mu-check={max_rel:.1e}  "
          f"median amp_hat={np.median(A):.3f}  "
          f"twin sig_tech={grid['sigma_tech_sim_h'].median():.2f}h  "
          f"rao sig_tech={grid['sigma_tech_rao_h'].median():.2f}h")
    return grid, beta_out, cells


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--depths", type=int, nargs="+",
                    default=[3000, 5623, 10000, 17782, 31623, 56234, 100000])
    ap.add_argument("--n-cells", type=int, default=10000, help="cells for the beta_hat fit")
    ap.add_argument("--n-epochs", type=int, default=200)
    ap.add_argument("--n-theta-post", type=int, default=100)
    ap.add_argument("--dispersion", type=float, default=0.071)
    ap.add_argument("--k-beta", "--k_beta", dest="k_beta", type=float, default=2.0)
    ap.add_argument("--kill-amps", dest="kill_amps", action="store_true", default=True,
                    help="production cold-start (default; fragile -- amps may collapse)")
    ap.add_argument("--no-kill-amps", dest="kill_amps", action="store_false",
                    help="warm-start amplitudes from the template + refit (stable beta_hat)")
    ap.add_argument("--n-phase", type=int, default=48, help="external-phase grid points (twin)")
    ap.add_argument("--n-cells-per-phase", type=int, default=300)
    ap.add_argument("--n-sim-runs", type=int, default=5, help="twin draws per phase")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f">>> CRB sigma_tech validation  depths={args.depths}  n_cells={args.n_cells} "
          f"n_epochs={args.n_epochs} k_beta={args.k_beta} kill_amps={args.kill_amps} "
          f"n_phase={args.n_phase} ...")

    grid_all, beta_all, cells_all = [], [], []
    for depth in args.depths:
        grid, beta, cells = run_depth(
            depth, args.n_cells, args.n_epochs, args.n_theta_post, args.dispersion,
            args.k_beta, args.kill_amps, args.n_phase, args.n_cells_per_phase,
            args.n_sim_runs, args.device, args.seed,
        )
        grid_all.append(grid); beta_all.append(beta); cells_all.append(cells)
        pd.concat(grid_all, ignore_index=True).to_csv(OUT_DIR + "twin_grid.csv", index=False)
        pd.concat(beta_all, ignore_index=True).to_csv(OUT_DIR + "betas_hat.csv", index=False)
        pd.concat(cells_all, ignore_index=True).to_csv(OUT_DIR + "cells_fit.csv", index=False)

    print(f"\n SUCCESS -> {OUT_DIR}twin_grid.csv / betas_hat.csv / cells_fit.csv\n")


if __name__ == "__main__":
    main()
