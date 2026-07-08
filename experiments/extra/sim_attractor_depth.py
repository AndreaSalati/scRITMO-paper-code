"""
Attractor-vs-sequencing-depth simulation (Fig 1 panels C/D/E/F/G, Fig S1 B/C/D).

Result-generating script split out of nb/simulations/simulation_bio_clock.ipynb
(the canonical version; simulation_bio_clock2.ipynb is a near-duplicate). It
simulates single cells with known circadian phase from the Zhang core-clock gene
parameters at several sequencing depths, runs scRITMO's posterior phase
inference, and writes per-cell true-vs-inferred phase tables. The figures use
these to show the posterior "attractor" near CT21 and how depth sharpens it.

Simulations get NO soft change: the ground-truth phi_g is *generated* from the
clock parameters, so fix_phase / k_beta aren't the knob here.

Two outputs, two regimes (select with --which; default both):

  FIGURE_1/sim_seq_depths.csv        4 depths [3000,10000,30000,100000],
                                     HEAVY settings (n_epochs=200, n_theta=100).
                                     >>> LONG GPU RUN -- this is the orphaned main
                                     panel whose to_csv was commented out in the
                                     origin notebook. Confirm params w/ the author
                                     before launching the full thing. (Fig 1 C/D/E/F/G,
                                     Fig S1 B/C)
  FIGURE_1/sim_seq_depths_long.csv   15 depths logspace(3,5,15), light settings
                                     (n_epochs=10, n_theta=24). (Fig S1 D)

Exploratory plots (gene mu curves, plot_bias_phase, the posterior-std lineplots)
moved to nb/_EXTRA_marimo/sim_attractor_depth_extra.py.
"""

import argparse
import os
import sys as _sys

import numpy as np
import pandas as pd

import scritmo as sr
from scritmo.ml.simulations import simulations

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

# heavy "main panel" regime (the commented-out orphan in the origin notebook)
MAIN_SEQ_DEPTHS = [3000, 10000, 30000, 100000]
MAIN_N_EPOCHS = 200
MAIN_N_THETA = 100

# light "long sweep" regime (the active cell in the origin notebook)
LONG_N_SEQ_DEPTHS = 15  # np.logspace(3, 5, 15)
LONG_N_EPOCHS = 10
LONG_N_THETA = 24


def _load_clock_params():
    """sr.Beta of the Zhang core-clock gene parameters, with the helper 'gene'
    column dropped (get_simulation_results expects only the numeric params)."""
    param_path = REPO + "data/params_g/ccg_zhang_context.csv"
    df_clock = sr.Beta(param_path)
    if "gene" in df_clock.columns:
        df_clock = df_clock.drop("gene", axis=1)
    return df_clock


def run_main(df_clock, seq_depths, n_epochs, n_theta):
    return simulations.results_to_df(
        simulations.get_simulation_results_seq_depths(
            seq_depths=seq_depths,
            genes_parameters=df_clock,
            n_epochs=n_epochs,
            n_theta=n_theta,
        )
    )


def run_long(df_clock, seq_depths, n_epochs, n_theta):
    return simulations.results_to_df(
        simulations.get_simulation_results_seq_depths(
            seq_depths=seq_depths,
            genes_parameters=df_clock,
            n_epochs=n_epochs,
            n_theta=n_theta,
        )
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--which",
        choices=["main", "long", "both"],
        default="both",
        help="which CSV to (re)generate (default: both)",
    )
    ap.add_argument(
        "--main-n-epochs", type=int, default=MAIN_N_EPOCHS,
        help=f"epochs for sim_seq_depths.csv (default {MAIN_N_EPOCHS}; heavy)",
    )
    ap.add_argument(
        "--main-n-theta", type=int, default=MAIN_N_THETA,
        help=f"posterior grid for sim_seq_depths.csv (default {MAIN_N_THETA})",
    )
    ap.add_argument(
        "--long-n-epochs", type=int, default=LONG_N_EPOCHS,
        help=f"epochs for sim_seq_depths_long.csv (default {LONG_N_EPOCHS})",
    )
    ap.add_argument(
        "--long-n-theta", type=int, default=LONG_N_THETA,
        help=f"posterior grid for sim_seq_depths_long.csv (default {LONG_N_THETA})",
    )
    args = ap.parse_args()

    result_path = REPO + "results/simulations/FIGURE_1/"
    os.makedirs(result_path, exist_ok=True)
    df_clock = _load_clock_params()

    if args.which in ("main", "both"):
        print(
            f">>> sim_seq_depths.csv  depths={MAIN_SEQ_DEPTHS} "
            f"n_epochs={args.main_n_epochs} n_theta={args.main_n_theta} (HEAVY) ..."
        )
        df_main = run_main(df_clock, MAIN_SEQ_DEPTHS, args.main_n_epochs, args.main_n_theta)
        df_main.to_csv(result_path + "sim_seq_depths.csv")
        print(f"    -> {result_path}sim_seq_depths.csv  ({df_main.shape[0]} rows)")

    if args.which in ("long", "both"):
        long_seq_depths = np.logspace(3, 5, LONG_N_SEQ_DEPTHS, dtype=int)
        print(
            f">>> sim_seq_depths_long.csv  {LONG_N_SEQ_DEPTHS} depths "
            f"n_epochs={args.long_n_epochs} n_theta={args.long_n_theta} ..."
        )
        df_long = run_long(
            df_clock, long_seq_depths, args.long_n_epochs, args.long_n_theta
        )
        df_long.to_csv(result_path + "sim_seq_depths_long.csv")
        print(f"    -> {result_path}sim_seq_depths_long.csv  ({df_long.shape[0]} rows)")

    print("\n SUCCESS \n")


if __name__ == "__main__":
    main()
