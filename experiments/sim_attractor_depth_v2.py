"""sim_attractor_depth_v2.py -- "what-if" retrained attractor-vs-depth sim (Fig 1 C/D/E/F/G,
Fig S1 B/C/D), rebuilt on the clean `scritmo.ml.simulations.pipeline` module.

Difference from experiments/sim_attractor_depth.py (LEFT UNTOUCHED): the original trained the
model but then `results_to_df(trained=False)` discarded the trained result, so the figure
showed ORACLE (true-template) posterior inference. Here inference goes through the canonical
`warmup_and_train` (production soft prior, `fix_phase=False, k_beta=2`, `kill_amps` auto) and
the figure reflects the ACTUAL refit -- one `n_epochs` switch, one gauge-aligned `res`.

Writes to results/simulations/FIGURE_1_v2/ (the originals' results dir is untouched). Column
contract is identical to the published sim_seq_depths.csv, so FIGURE_1_v2.py / FIGURE_1_S_v2.py
plot it with no panel-code change.

  FIGURE_1_v2/sim_seq_depths.csv        4 depths, HEAVY (n_epochs=200, n_theta_post=100)
  FIGURE_1_v2/sim_seq_depths_long.csv   15 log-spaced depths, light (n_epochs=10, n_theta_post=24)
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

from scritmo.ml.simulations.pipeline import simulate_adata, infer_phases, cells_to_df

CCG_PATH = REPO + "data/params_g/ccg_zhang_context.csv"
OUT_DIR = REPO + "results/simulations/FIGURE_1_v2/"

MAIN_SEQ_DEPTHS = [3000, 10000, 30000, 100000]
MAIN_N_EPOCHS = 200
MAIN_N_THETA_POST = 100

LONG_N_SEQ_DEPTHS = 15  # np.logspace(3, 5, 15)
LONG_N_EPOCHS = 10
LONG_N_THETA_POST = 24


def run_sweep(seq_depths, n_cells, n_epochs, n_theta_post, dispersion, k_beta, device, seed,
              kill_amps=True):
    """Simulate + (re)infer each depth through the canonical pipeline; return the per-cell df
    in the sim_seq_depths contract (one `res` per depth, gauge-aligned)."""
    res_list = []
    for depth in seq_depths:
        adata = simulate_adata(
            CCG_PATH, n_cells=n_cells, seq_depth=int(depth), dispersion=dispersion,
            population_kappa=None, n_pop=None, device=device, seed=seed,
        )
        res = infer_phases(
            adata, CCG_PATH, n_epochs=n_epochs, k_beta=k_beta,
            kill_amps=kill_amps, n_theta_post=n_theta_post, device=device,
            constant_offset=True,   # pure phase-recovery sim: fixed seq_depth offset, NOT the
                                    # phase-dependent realized clock-gene library (else MAE/attractor
                                    # are inflated) -- see infer_phases docstring.
        )
        print(f"    depth={int(depth):>7}  MAE={res['mad']:.2f} h  (n={len(res['true_phase'])})")
        res_list.append(res)
    return cells_to_df(res_list)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--which", choices=["main", "long", "both"], default="both")
    ap.add_argument("--n-cells", type=int, default=10000)
    ap.add_argument("--dispersion", type=float, default=0.071)
    ap.add_argument("--k-beta", "--k_beta", dest="k_beta", type=float, default=2.0)
    ap.add_argument("--kill-amps", "--kill_amps", dest="kill_amps",
                    action=argparse.BooleanOptionalAction, default=True,
                    help="zero + relearn amplitudes during the refit (default; matches the "
                         "published run). Pass --no-kill-amps to keep the template amplitudes; "
                         "outputs get a '_nokillamps' suffix.")
    ap.add_argument("--main-n-epochs", type=int, default=MAIN_N_EPOCHS)
    ap.add_argument("--main-n-theta-post", type=int, default=MAIN_N_THETA_POST)
    ap.add_argument("--long-n-epochs", type=int, default=LONG_N_EPOCHS)
    ap.add_argument("--long-n-theta-post", type=int, default=LONG_N_THETA_POST)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = "" if args.kill_amps else "_nokillamps"
    if not args.kill_amps:
        print(f">>> kill_amps=False: keeping template amplitudes; outputs suffixed '{suffix}'")

    if args.which in ("main", "both"):
        print(f">>> sim_seq_depths.csv  depths={MAIN_SEQ_DEPTHS} "
              f"n_epochs={args.main_n_epochs} n_theta_post={args.main_n_theta_post} (HEAVY) ...")
        df = run_sweep(MAIN_SEQ_DEPTHS, args.n_cells, args.main_n_epochs,
                       args.main_n_theta_post, args.dispersion, args.k_beta, args.device, args.seed,
                       kill_amps=args.kill_amps)
        df.to_csv(OUT_DIR + f"sim_seq_depths{suffix}.csv")
        print(f"    -> {OUT_DIR}sim_seq_depths{suffix}.csv  ({df.shape[0]} rows)")

    if args.which in ("long", "both"):
        long_depths = np.logspace(3, 5, LONG_N_SEQ_DEPTHS, dtype=int)
        print(f">>> sim_seq_depths_long.csv  {LONG_N_SEQ_DEPTHS} depths "
              f"n_epochs={args.long_n_epochs} n_theta_post={args.long_n_theta_post} ...")
        df = run_sweep(long_depths, args.n_cells, args.long_n_epochs,
                       args.long_n_theta_post, args.dispersion, args.k_beta, args.device, args.seed,
                       kill_amps=args.kill_amps)
        df.to_csv(OUT_DIR + f"sim_seq_depths_long{suffix}.csv")
        print(f"    -> {OUT_DIR}sim_seq_depths_long{suffix}.csv  ({df.shape[0]} rows)")

    print("\n SUCCESS \n")


if __name__ == "__main__":
    main()
