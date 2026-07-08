"""sim_gene_param_error.py -- WHERE does the refit corrupt the gene template?

Companion to sim_attractor_depth_v2.py (same attractor sim: a single linspace of true phases
over the circle, `population_kappa=None, n_pop=None`) and sim_populations_v2_parallel.py (same
CUDA-safe spawn-pool harness). The new thing here: after each fit we read back the FITTED gene
parameters `beta_hat` (`cmodel.get_parameter_dataframe()` -> a_0/a_1/b_1/amp/phase/disp) and
compare them to the GENERATING template, to localize the refit error across
amplitude / acrophase / mesor / dispersion.

Motivation: review/nb/refit_vd_comparison.py shows the refit (soft prior, fix_phase=False)
inflates sigma_bio vs the oracle (beta fixed) by a hidden template-mismatch term
`sigma_w = sqrt(Bio_v2^2 - Bio_v1^2)`. A debug dump (FIGURE_1_v2/debug/sanity_genes.csv) hinted
the culprit is AMPLITUDE (the strongest clock genes collapse toward 0) not acrophase. This sim
makes that systematic across seq_depth x regime x k_beta and saves beta_hat so it can be checked.

Condition grid (20 by default): seq_depth {3000,10000,30000,100000} x
  - oracle          (n_epochs=0, fix_phase=True,  kill_amps=False) -- depth-matched a_0/disp ref
  - refit_killamps  (refit,      fix_phase=False, kill_amps=True ) -- the sim_seq_depths.csv regime
  - refit_nka       (refit,      fix_phase=False, kill_amps=False) -- the NKA regime FIGURE_1_S_v2 shows
  x k_beta {2, 10}  (refit arms only; oracle is k_beta-independent -> one per depth).

Gauge (gotcha 10): amp/disp/mesor are gauge-invariant; only acrophase needs aligning. The cell
and gene gauges are LINKED (theta->+-theta+Delta => phi_g->+-phi_g+Delta), so we infer with
`align=False`, derive ONE (sign, shift) from the cells via optimal_shift(allow_flip=True), then
apply the SAME transform to both the per-cell phases and the gene acrophases.

Writes results/simulations/GENE_PARAM_ERROR/{betas_hat.csv, percell.csv}. No plotting here.

Example (full grid, 4 workers):
    conda run -n torch python experiments/sim_gene_param_error.py --workers 4 --device cuda --seed 0
"""

import argparse
import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

CCG_PATH = REPO + "data/params_g/ccg_zhang_context.csv"
OUT_DIR = REPO + "results/simulations/GENE_PARAM_ERROR/"

SEQ_DEPTHS = [3000, 10000, 30000, 100000]
K_BETAS = [2.0, 10.0]
REGIMES = ["oracle", "refit_killamps", "refit_nka"]

# (fix_phase, kill_amps, refit, init_mean) per regime; n_epochs filled from cfg for refit arms.
# init_mean: the ORACLE is the true-template baseline, so it must use the GENERATING a_0
# (init_mean=False) -- a mean-only GLM refit on oscillating genes biases a_0 per-gene (Jensen)
# and, with no training to correct it, inflates the untrained oracle MAE (~0.5h -> ~1.3h @100k).
# The refit arms DO estimate a_0 from data (init_mean=True), as in the real pipeline; their
# training corrects the start.
_REGIME_CFG = {
    "oracle":         dict(fix_phase=True,  kill_amps=False, refit=False, init_mean=False),
    "refit_killamps": dict(fix_phase=False, kill_amps=True,  refit=True,  init_mean=True),
    "refit_nka":      dict(fix_phase=False, kill_amps=False, refit=True,  init_mean=True),
}


def _run_condition(task):
    """Worker: simulate one attractor population at a given depth, fit under one regime/k_beta,
    read back beta_hat, gauge-align acrophases to the template, return (betas_df, percell_df).
    Imports live inside so each spawned worker initialises scritmo/CUDA once."""
    import numpy as np
    import pandas as pd
    import scritmo as sr
    from scritmo import rh
    from scritmo.ml.simulations.pipeline import simulate_adata, infer_phases, cells_to_df

    depth = int(task["depth"]); regime = task["regime"]; k_beta = float(task["k_beta"])
    seed = int(task["seed"]); cfg = task["cfg"]
    rc = _REGIME_CFG[regime]
    n_epochs = cfg["n_epochs"] if rc["refit"] else 0

    adata = simulate_adata(
        cfg["ccg_path"], n_cells=cfg["n_cells"], seq_depth=depth,
        dispersion=cfg["dispersion"], population_kappa=None, n_pop=None,
        device=cfg["device"], seed=seed,
    )
    true_phase = adata.obs["true_phase"].values.astype(float)

    res = infer_phases(
        adata, cfg["ccg_path"], n_epochs=n_epochs, fix_phase=rc["fix_phase"],
        k_beta=k_beta, kill_amps=rc["kill_amps"], init_mean=rc["init_mean"],
        n_theta_post=cfg["n_theta_post"],
        device=cfg["device"], align=False,   # do the gauge ourselves (need sign+shift for genes)
        constant_offset=True,   # fixed seq_depth offset, NOT the phase-dependent realized
                                # clock-gene library (pure-inference sim) -- see infer_phases docstring.
    )
    cmodel = res["cmodel"]

    # --- ONE gauge (rotation + flip) from the cells, exactly like pipeline._apply_gauge ---
    raw_mode = np.asarray(res["post_mode_c"], dtype=float).reshape(-1)
    raw_mean = np.asarray(res["post_mean_c"], dtype=float).reshape(-1)
    aligned_mode, best_mad, shift = sr.optimal_shift(
        raw_mode, true_phase, return_shift=True, allow_flip=True, verbose=False
    )
    aligned_mode = np.asarray(aligned_mode, dtype=float) % (2 * np.pi)
    no_flip = np.allclose((raw_mode - shift) % (2 * np.pi), aligned_mode, atol=1e-6)
    sign = 1.0 if no_flip else -1.0
    aligned_mean = ((sign * raw_mean) - shift) % (2 * np.pi)
    mad_h = float(best_mad * rh)

    # --- fitted gene params vs the GENERATING template ---
    bhat = cmodel.get_parameter_dataframe()          # a_0,a_1,b_1,amp,phase,disp (phase in rad)
    true = sr.Beta(cfg["ccg_path"]).copy()
    true.get_amp(inplace=True)                        # consistent amp/phase convention
    genes = list(bhat.index)
    true = true.reindex(genes)

    phase_hat = bhat["phase"].values.astype(float)
    phase_aligned = ((sign * phase_hat) - shift) % (2 * np.pi)   # same gauge as the cells
    phase_true = true["phase"].values.astype(float)
    acro_err_h = np.asarray(
        sr.circular_deviation(phase_true, phase_aligned, period=2 * np.pi), dtype=float
    ).reshape(-1) * rh

    amp_hat = bhat["amp"].values.astype(float)
    amp_true = true["amp"].values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp_ratio = amp_hat / amp_true
        log2_amp_ratio = np.log2(amp_ratio)

    betas = pd.DataFrame({
        "depth": depth,
        "regime": regime,
        "k_beta": (np.nan if not rc["refit"] else k_beta),
        "gene": genes,
        "a_0_hat": bhat["a_0"].values.astype(float),
        "amp_hat": amp_hat,
        "phase_hat": phase_hat,
        "phase_aligned_h": phase_aligned * rh,
        "disp_hat": bhat["disp"].values.astype(float),
        "amp_true": amp_true,
        "phase_true": phase_true,
        "disp_true": cfg["dispersion"],
        "amp_error": amp_hat - amp_true,
        "amp_ratio": amp_ratio,
        "log2_amp_ratio": log2_amp_ratio,
        "acro_error_h": acro_err_h,
        "flip_sign": sign,
        "gauge_shift_h": shift * rh,
        "mad_h": mad_h,
        "seed": seed,
    })

    # --- per-cell df, gauge-aligned (so phases/AE match the production gauge) ---
    res_aligned = dict(res)
    res_aligned["post_mode_c"] = aligned_mode
    res_aligned["post_mean_c"] = aligned_mean
    res_aligned["cad"] = np.asarray(
        sr.circular_deviation(true_phase, aligned_mode, period=2 * np.pi), dtype=float
    ).reshape(-1) * rh
    pc = cells_to_df(res_aligned)
    pc["depth"] = depth
    pc["regime"] = regime
    pc["k_beta"] = (np.nan if not rc["refit"] else k_beta)
    pc["seed"] = seed
    return betas, pc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq-depths", type=int, nargs="+", default=SEQ_DEPTHS)
    ap.add_argument("--k-betas", "--k_betas", dest="k_betas", type=float, nargs="+",
                    default=K_BETAS, help="prior strengths for the refit arms (oracle ignores it)")
    ap.add_argument("--regimes", nargs="+", default=REGIMES, choices=REGIMES)
    ap.add_argument("--n-cells", type=int, default=10000)
    ap.add_argument("--n-epochs", type=int, default=200, help="refit epochs (oracle uses 0)")
    ap.add_argument("--n-theta-post", type=int, default=100)
    ap.add_argument("--dispersion", type=float, default=0.071)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed (per-condition seed = base + index); random if omitted")
    args = ap.parse_args()

    base_seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little") % (2**31)
    print(f">>> base seed = {base_seed}   (rerun with --seed {base_seed} to reproduce)")

    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = dict(ccg_path=CCG_PATH, n_cells=args.n_cells, n_epochs=args.n_epochs,
               n_theta_post=args.n_theta_post, dispersion=args.dispersion, device=args.device)

    # build the condition list; oracle is k_beta-independent -> one per depth.
    tasks, idx = [], 0
    for depth in args.seq_depths:
        for regime in args.regimes:
            kbs = [args.k_betas[0]] if not _REGIME_CFG[regime]["refit"] else args.k_betas
            for kb in kbs:
                tasks.append(dict(depth=int(depth), regime=regime, k_beta=float(kb),
                                  seed=base_seed + idx, cfg=cfg))
                idx += 1
    print(f">>> {len(tasks)} conditions across {args.workers} workers "
          f"(depths={args.seq_depths}, regimes={args.regimes}, k_betas={args.k_betas}) ...")

    ctx = mp.get_context("spawn")  # CUDA-safe; main process stays CUDA-free
    beta_rows, pc_rows, failures, done = [], [], [], 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run_condition, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                betas, pc = fut.result()
            except Exception as e:  # one bad condition shouldn't sink the grid, but report it loudly
                failures.append(dict(depth=t["depth"], regime=t["regime"], k_beta=t["k_beta"],
                                     seed=t["seed"], error=repr(e)))
                print(f"  [FAIL {len(failures)}] depth={t['depth']} regime={t['regime']} "
                      f"k_beta={t['k_beta']} seed={t['seed']} : {e}")
                continue
            beta_rows.append(betas); pc_rows.append(pc); done += 1
            _amp_med = float(np.nanmedian(betas["amp_ratio"]))
            _acro_med = float(np.nanmedian(betas["acro_error_h"]))
            print(f"  [{done:>2}/{len(tasks)}] depth={t['depth']:>7} {t['regime']:<14} "
                  f"k_beta={t['k_beta']:<4g}  MAE={betas['mad_h'].iloc[0]:.2f}h  "
                  f"amp_ratio_med={_amp_med:.2f}  acro_err_med={_acro_med:.2f}h"
                  f"{'  [FLIP]' if betas['flip_sign'].iloc[0] < 0 else ''}")
            # incremental save (order-independent; final file identical once all complete)
            pd.concat(beta_rows, ignore_index=True).to_csv(OUT_DIR + "betas_hat.csv", index=False)
            pd.concat(pc_rows, ignore_index=True).to_csv(OUT_DIR + "percell.csv", index=False)

    # --- LOUD completeness report ---
    n_ok, n_total = len(beta_rows), len(tasks)
    if failures:
        print("\n" + "=" * 70)
        print(f"  WARN  INCOMPLETE GRID: {len(failures)}/{n_total} conditions FAILED and were dropped.")
        fail_df = pd.DataFrame(failures).sort_values(["depth", "regime", "k_beta"])
        print(fail_df.to_string(index=False))
        print("=" * 70 + "\n")
    if not beta_rows:
        print("  FAIL  ALL conditions failed -- nothing written. Aborting.")
        sys.exit(1)
    print(f"  {'OK' if n_ok == n_total else 'WARN'}  wrote {n_ok}/{n_total} conditions.")

    # --- derived cross-condition columns: mesor/disp error vs the depth-matched oracle ---
    betas = pd.concat(beta_rows, ignore_index=True)
    oracle = (betas[betas["regime"] == "oracle"][["depth", "gene", "a_0_hat", "disp_hat"]]
              .rename(columns={"a_0_hat": "a_0_oracle", "disp_hat": "disp_oracle"}))
    betas = betas.merge(oracle, on=["depth", "gene"], how="left")
    betas["mesor_error"] = betas["a_0_hat"] - betas["a_0_oracle"]
    betas["disp_error_vs_oracle"] = betas["disp_hat"] - betas["disp_oracle"]
    betas.to_csv(OUT_DIR + "betas_hat.csv", index=False)

    print(f"\n SUCCESS (seed {base_seed})"
          f"\n   -> {OUT_DIR}betas_hat.csv  (rows={betas.shape[0]})"
          f"\n   -> {OUT_DIR}percell.csv   (rows={pd.concat(pc_rows, ignore_index=True).shape[0]})\n")


if __name__ == "__main__":
    main()
