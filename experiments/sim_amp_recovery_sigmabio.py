"""sim_amp_recovery_sigmabio.py -- does the fitted amplitude Âg shrink as biological
desynchrony grows?  (Reviewer 1, Q6)

R1Q6 worries that the σ_tech technical twin is simulated from the SAME β̂ that was fit to the
data, so in the low-UMI droplet regime the fitted amplitudes Âg might ABSORB true biological
dispersion -> inflate σ_tech -> deflate σ_bio (a false-negative feedback). The reviewer asks us
to "demonstrate via simulation that fitted Âg remains accurate when both σ_bio is large and
depth is low."

This driver does exactly that. Across a grid of (population spread × seq_depth) it simulates
VonMises-desynchronized populations from the Clock-Reference template, refits under the
PRODUCTION regime (soft prior, fix_phase=False, k_beta=2, kill_amps=False, init_mean=True),
reads back the fitted gene amplitudes Âg, and compares them to the GENERATING amplitudes. The
quantity of interest is `amp_ratio = Âg / A_g` as a function of true σ_bio and depth: if the
marginal likelihood (Eq. 3) protects amplitude from absorbing dispersion, amp_ratio stays ≈ 1
flat across σ_bio at adequate depth.

Companion to:
  * experiments/sim_gene_param_error.py  -- same gauge + β̂-readback logic, but on the UNIFORM
    (population_kappa=None) attractor population = the σ_bio→∞ endpoint, across regimes. Overlay
    its `refit_nka` medians (results/simulations/GENE_PARAM_ERROR/betas_hat.csv) as the
    fully-desynchronized anchor in the plot.
  * experiments/sim_populations_v2_parallel.py -- same VonMises kappa ladder + N_POP=12 + CUDA
    spawn-pool harness; we reuse its `true_std_h = kappa2circular_std(kappa)*rh` labelling so
    the σ_bio axis matches the rest of the paper's response curves.

Gauge (review gotcha 10): amp is gauge-invariant; only acrophase needs aligning, and the cell &
gene gauges are LINKED (θ→±θ+Δ ⇒ φ_g→±φ_g+Δ). We infer with `align=False`, derive ONE
(sign, shift) from the cells via `optimal_shift(allow_flip=True)`, and apply the SAME transform
to the gene acrophases. amp_ratio needs no alignment.

Writes results/simulations/AMP_RECOVERY_SIGMABIO/betas_hat.csv (one row per gene × condition).
No plotting here -> review/nb/amp_recovery_vs_sigmabio.py.

Example (full grid, 4 workers):
    conda run -n torch python experiments/sim_amp_recovery_sigmabio.py --workers 4 --device cuda --seed 0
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
OUT_DIR = REPO + "results/simulations/AMP_RECOVERY_SIGMABIO/"

SEQ_DEPTHS = [3000, 10000, 30000, 100000]
# kappa ladder spanning realized σ_bio ≈ 0 -> ~6.4 h (covers the reported range incl. Lyve1+
# 4.2 h). 10000 ≈ σ_bio 0; the small-kappa tail (1.0, 0.5) reaches past 4 h. Coarser than
# sim_populations_v2_parallel's 11-point ladder -- amplitude recovery needs spanning, not density.
KAPPAS = [10000.0, 44.66835922, 15.84893192, 5.62341325, 1.99526231, 1.0, 0.5]
N_POP = 12


def _run_condition(task):
    """Worker: simulate one VonMises-desynchronized population set at a given (kappa, depth),
    refit under the production regime, read back β̂, gauge-align acrophases to the template,
    return the per-gene betas df. Imports live inside so each spawned worker inits scritmo/CUDA."""
    import numpy as np
    import pandas as pd
    import scritmo as sr
    from scritmo import rh
    from scritmo.ml.simulations.pipeline import simulate_adata, infer_phases
    from scritmo.ml.simulations.utils import kappa2circular_std

    depth = int(task["depth"]); kappa = float(task["kappa"])
    seed = int(task["seed"]); cfg = task["cfg"]
    true_std_h = float(kappa2circular_std(kappa) * rh)   # realized σ_bio label (paper convention)

    adata = simulate_adata(
        cfg["ccg_path"], n_cells=cfg["n_cells"], seq_depth=depth,
        dispersion=cfg["dispersion"], population_kappa=kappa, n_pop=cfg["n_pop"],
        device=cfg["device"], seed=seed,
    )
    true_phase = adata.obs["true_phase"].values.astype(float)

    # PRODUCTION regime: soft prior, free phases, keep template amplitudes, estimate mesor.
    res = infer_phases(
        adata, cfg["ccg_path"], n_epochs=cfg["n_epochs"], fix_phase=False,
        k_beta=cfg["k_beta"], kill_amps=False, init_mean=True,
        n_theta_post=cfg["n_theta_post"],
        device=cfg["device"], align=False,    # do the gauge ourselves (need sign+shift for genes)
        constant_offset=True,    # fixed seq_depth offset, NOT the phase-dependent realized clock
                                 # library (pipeline-offset bug) -- see infer_phases docstring.
    )
    cmodel = res["cmodel"]

    # --- ONE gauge (rotation + flip) from the cells, exactly like pipeline._apply_gauge ---
    raw_mode = np.asarray(res["post_mode_c"], dtype=float).reshape(-1)
    aligned_mode, best_mad, shift = sr.optimal_shift(
        raw_mode, true_phase, return_shift=True, allow_flip=True, verbose=False
    )
    aligned_mode = np.asarray(aligned_mode, dtype=float) % (2 * np.pi)
    no_flip = np.allclose((raw_mode - shift) % (2 * np.pi), aligned_mode, atol=1e-6)
    sign = 1.0 if no_flip else -1.0
    mad_h = float(best_mad * rh)

    # --- fitted gene params vs the GENERATING template ---
    bhat = cmodel.get_parameter_dataframe()           # a_0,a_1,b_1,amp,phase,disp (phase in rad)
    true = sr.Beta(cfg["ccg_path"]).copy()
    true.get_amp(inplace=True)                         # consistent amp/phase convention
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
        "kappa": kappa,
        "true_std_h": true_std_h,
        "k_beta": cfg["k_beta"],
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
    return betas


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq-depths", type=int, nargs="+", default=SEQ_DEPTHS)
    ap.add_argument("--kappas", type=float, nargs="+", default=KAPPAS,
                    help="VonMises population concentrations; labelled by realized σ_bio")
    ap.add_argument("--n-pop", type=int, default=N_POP, help="populations across the circle")
    ap.add_argument("--n-cells", type=int, default=9600, help="must be divisible by n_pop")
    ap.add_argument("--n-epochs", type=int, default=200)
    ap.add_argument("--n-theta-post", type=int, default=100)
    ap.add_argument("--k-beta", "--k_beta", dest="k_beta", type=float, default=2.0)
    ap.add_argument("--dispersion", type=float, default=0.071)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--workers", type=int, default=4, help="parallel worker processes")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed (per-condition seed = base + index); random if omitted")
    args = ap.parse_args()

    if args.n_cells % args.n_pop != 0:   # simulate_data integer-divides (review gotcha 7)
        raise SystemExit(f"--n-cells ({args.n_cells}) must be divisible by --n-pop ({args.n_pop})")

    base_seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(4), "little") % (2**31)
    print(f">>> base seed = {base_seed}   (rerun with --seed {base_seed} to reproduce)")

    os.makedirs(OUT_DIR, exist_ok=True)
    cfg = dict(ccg_path=CCG_PATH, n_cells=args.n_cells, n_pop=args.n_pop, n_epochs=args.n_epochs,
               n_theta_post=args.n_theta_post, k_beta=args.k_beta, dispersion=args.dispersion,
               device=args.device)

    tasks, idx = [], 0
    for depth in args.seq_depths:
        for kappa in args.kappas:
            tasks.append(dict(depth=int(depth), kappa=float(kappa), seed=base_seed + idx, cfg=cfg))
            idx += 1
    print(f">>> {len(tasks)} conditions across {args.workers} workers "
          f"(depths={args.seq_depths}, kappas={args.kappas}, k_beta={args.k_beta}) ...")

    ctx = mp.get_context("spawn")  # CUDA-safe; main process stays CUDA-free
    beta_rows, failures, done = [], [], 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = {ex.submit(_run_condition, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                betas = fut.result()
            except Exception as e:  # one bad condition shouldn't sink the grid, but report it loudly
                failures.append(dict(depth=t["depth"], kappa=t["kappa"], seed=t["seed"], error=repr(e)))
                print(f"  [FAIL {len(failures)}] depth={t['depth']} kappa={t['kappa']:.3g} "
                      f"seed={t['seed']} : {e}")
                continue
            beta_rows.append(betas); done += 1
            _amp_med = float(np.nanmedian(betas["amp_ratio"]))
            print(f"  [{done:>2}/{len(tasks)}] depth={t['depth']:>7} kappa={t['kappa']:>9.3g} "
                  f"σbio={betas['true_std_h'].iloc[0]:.2f}h  MAE={betas['mad_h'].iloc[0]:.2f}h  "
                  f"amp_ratio_med={_amp_med:.3f}"
                  f"{'  [FLIP]' if betas['flip_sign'].iloc[0] < 0 else ''}")
            # incremental save (order-independent; final file identical once all complete)
            pd.concat(beta_rows, ignore_index=True).to_csv(OUT_DIR + "betas_hat.csv", index=False)

    # --- LOUD completeness report ---
    n_ok, n_total = len(beta_rows), len(tasks)
    if failures:
        print("\n" + "=" * 70)
        print(f"  WARN  INCOMPLETE GRID: {len(failures)}/{n_total} conditions FAILED and were dropped.")
        print(pd.DataFrame(failures).sort_values(["depth", "kappa"]).to_string(index=False))
        print("=" * 70 + "\n")
    if not beta_rows:
        print("  FAIL  ALL conditions failed -- nothing written. Aborting.")
        sys.exit(1)

    betas = pd.concat(beta_rows, ignore_index=True)
    betas.to_csv(OUT_DIR + "betas_hat.csv", index=False)
    print(f"  {'OK' if n_ok == n_total else 'WARN'}  wrote {n_ok}/{n_total} conditions.")
    print(f"\n SUCCESS (seed {base_seed})\n   -> {OUT_DIR}betas_hat.csv  (rows={betas.shape[0]})\n")


if __name__ == "__main__":
    main()
