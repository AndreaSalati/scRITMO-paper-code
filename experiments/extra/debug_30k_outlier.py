"""debug_30k_outlier.py -- targeted probe of the recurring single 30k outlier (Fig S1 panel E).

Reproduces the KNOWN production outlier (seed-7 grid: kappa=5.623 @ 30k had per-condition
seed 17) and runs the SAME (seed, kappa) at 10k / 30k / 100k. For every population it reports,
from the per-cell inferred phases:
    cstd_h      within-population circular STD  (== Data_cSTD, the panel-E y value)
    R1, R2      1st / 2nd harmonic resultant lengths  (R2 >> R1^2  <=>  ~antipodal bimodal)
    frac_flip   fraction of cells closer to the REFLECTED gauge line (post_mode = -true + c)
                than to the correct line (post_mode = +true + c)   -- the reflection test
    post_std_h  median posterior width (are the inflated cells "confident"?)

If the inflation is a depth continuum we expect 10k/100k to blow up too; if it is a
reflection / mode-splitting pathology it should appear sharply at 30k only. Per-cell arrays
are dumped for offline plotting. Nothing in the production pipeline is modified.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

from scritmo import rh
from scritmo.ml.simulations.pipeline import simulate_adata, infer_phases

CCG_PATH = REPO + "data/params_g/ccg_zhang_context.csv"
OUT_DIR = REPO + "results/simulations/FIGURE_1_v2/debug/"
N_POP = 12


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _circ_stats(phi):
    z1 = np.mean(np.exp(1j * phi)); z2 = np.mean(np.exp(2j * phi))
    R1 = np.abs(z1); R2 = np.abs(z2)
    cstd_h = np.sqrt(max(-2.0 * np.log(max(R1, 1e-12)), 0.0)) * rh
    return R1, R2, cstd_h


def _frac_reflected(post_mode, true_phase):
    d_plus = _wrap(post_mode - true_phase)
    d_minus = _wrap(post_mode + true_phase)
    c_plus = np.angle(np.mean(np.exp(1j * d_plus)))
    c_minus = np.angle(np.mean(np.exp(1j * d_minus)))
    res_plus = np.abs(_wrap(d_plus - c_plus))
    res_minus = np.abs(_wrap(d_minus - c_minus))
    return float(np.mean(res_minus < res_plus))


def run_condition(kappa, depth, seed, device, n_epochs, k_beta):
    adata = simulate_adata(
        CCG_PATH, n_cells=1000 * N_POP, seq_depth=int(depth), dispersion=0.071,
        population_kappa=float(kappa), n_pop=N_POP, device=device, seed=seed,
    )
    res = infer_phases(adata, CCG_PATH, n_epochs=n_epochs, k_beta=k_beta,
                       n_theta_post=100, device=device)
    post_mode = np.asarray(res["post_mode_c"], dtype=float).reshape(-1)
    post_std = np.asarray(res["post_std_c"], dtype=float).reshape(-1)
    true_phase = np.asarray(res["true_phase"], dtype=float).reshape(-1)
    sample = adata.obs["sample_name"].astype(str).values
    axis_h = float(np.angle(np.mean(np.exp(
        1j * np.asarray(res["cmodel"].acrophase.detach().cpu().numpy()).reshape(-1))))) * rh

    rows, per_cell = [], []
    for s in sorted(np.unique(sample), key=lambda v: int(v)):
        m = sample == s
        R1, R2, cstd_h = _circ_stats(post_mode[m])
        rows.append(dict(
            kappa=float(kappa), seq_depth=int(depth), pop=int(s), n=int(m.sum()),
            cstd_h=cstd_h, R1=R1, R2=R2, R2_minus_R1sq=R2 - R1 ** 2,
            frac_flip=_frac_reflected(post_mode[m], true_phase[m]),
            post_std_h=float(np.median(post_std[m]) * rh),
            ext_time_h=float(adata.obs.loc[m, "ZTmod"].values[0]),
            gene_axis_h=axis_h,
        ))
        per_cell.append(pd.DataFrame(dict(
            seq_depth=int(depth), pop=int(s),
            true_phase=true_phase[m], post_mode=post_mode[m], post_std=post_std[m])))
    return pd.DataFrame(rows), pd.concat(per_cell, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kappa", type=float, default=5.62341325)  # production 30k outlier
    ap.add_argument("--seed", type=int, default=17)             # 7 + idx(kappa=5.623, 30k)=10
    ap.add_argument("--depths", type=int, nargs="+", default=[10000, 30000, 100000])
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--n-epochs", type=int, default=200)
    ap.add_argument("--k-beta", type=float, default=2.0)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    P = lambda *a: print(*a, flush=True)

    P(f"\n=== targeted probe: kappa={args.kappa:.4f}, seed={args.seed} ===")
    all_summ, all_cell = [], []
    for depth in args.depths:
        P(f"\n--- depth {depth} ---")
        srows, scell = run_condition(args.kappa, depth, args.seed,
                                     args.device, args.n_epochs, args.k_beta)
        srows = srows.sort_values("pop")
        all_summ.append(srows); all_cell.append(scell)
        P(f"  group-mean cstd = {srows['cstd_h'].mean():.2f} h   "
          f"(max pop {int(srows.loc[srows['cstd_h'].idxmax(),'pop'])} "
          f"= {srows['cstd_h'].max():.2f} h)")
        P("  per-pop:  pop ext_h  cstd_h  R1   R2   frac_flip post_std_h")
        for _, r in srows.iterrows():
            P(f"          {int(r['pop']):>4} {r['ext_time_h']:>5.1f} "
              f"{r['cstd_h']:>6.2f} {r['R1']:>4.2f} {r['R2']:>4.2f} "
              f"{r['frac_flip']:>8.2f} {r['post_std_h']:>9.2f}")

    summ = pd.concat(all_summ, ignore_index=True)
    cell = pd.concat(all_cell, ignore_index=True)
    summ.to_csv(OUT_DIR + f"pop_summary_k{args.kappa:.2f}_seed{args.seed}.csv", index=False)
    cell.to_csv(OUT_DIR + f"percell_k{args.kappa:.2f}_seed{args.seed}.csv", index=False)

    # identify the inflated population at 30k and compare it across depths
    s30 = summ[summ["seq_depth"] == 30000]
    bad_pop = int(s30.loc[s30["cstd_h"].idxmax(), "pop"])
    P(f"\n=== inflated 30k population = pop {bad_pop}; same pop across depths ===")
    P("  depth    cstd_h  R1   R2   frac_flip  post_std_h")
    for depth in args.depths:
        r = summ[(summ["seq_depth"] == depth) & (summ["pop"] == bad_pop)].iloc[0]
        P(f"  {depth:>7} {r['cstd_h']:>6.2f} {r['R1']:>4.2f} {r['R2']:>4.2f} "
          f"{r['frac_flip']:>9.2f} {r['post_std_h']:>10.2f}")

    P(f"\n  CSVs -> {OUT_DIR}")
    P("DONE.")


if __name__ == "__main__":
    main()
