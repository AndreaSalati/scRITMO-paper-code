"""
sigma_bio estimator / response-curve simulation (Fig 1 panel H, Fig S1 panels E/F/G).

Result-generating script split out of nb/simulations/simulation_bio_populations.ipynb.
It simulates synchronised cell *populations* with a known biological desynchrony
(von-Mises kappa) at several sequencing depths, infers each population's phase
spread with scRITMO, and decomposes the inferred (data) spread into a technical
floor (taken from the near-delta kappa=10000 reference) and the recovered
biological sigma_bio -- the quadrature estimator the figure validates.

Simulations get NO soft change: the ground-truth phi_g is *generated* here, so
fix_phase / k_beta aren't the knob. n_epochs=0 (no model training, posterior
only) -> this run is cheap, not a long GPU job.

Outputs (results/simulations/):
  response_curve/pop_result_0epochs_12tmp.csv   per-(kappa, seq_depth, population)
                                                inferred vs simulated spread
                                                (Fig S1 E/F/G load this)
  FIGURE_1/response_curve_new.csv               per-(kappa, seq_depth) variance-
                                                averaged sigma_bio estimator error
                                                (Fig 1 H loads this)

Exploratory plots (gene mu curves, polar population histograms, technical-cSTD
barplots, the per-depth quadrature scatter) moved to
nb/_EXTRA_marimo/sim_populations_extra.py.
"""

import os
import sys as _sys

import numpy as np
import pandas as pd

import scritmo as sr
from scritmo import rh, w
import scritmo.ml as cr
from scritmo.ml.simulations import simulations
from scritmo.ml.simulations.utils import kappa2circular_std, circular_std

_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import REPO

# The kappa ladder used in the published run: 10 geometrically-spaced biological
# desynchronies plus a near-delta technical reference (kappa=10000).
KAPPAS = np.array(
    [
        1.99526231,
        3.34965439,
        5.62341325,
        9.44060876,
        15.84893192,
        26.6072506,
        44.66835922,
        74.98942093,
        125.89254118,
        211.34890398,
        10000.0,
    ]
)
SEQ_DEPTHS = [3000, 10000, 30000, 100000]
N_POP = 12
N_REP = 1
N_EPOCHS = 0  # posterior only -- no training


def get_cstd_diff2(genes_parameters, kappas, n_pop, n_rep, n_epochs, seq_depths):
    """Inlined from the origin notebook: for each kappa, simulate n_pop synchronised
    populations at every seq_depth and aggregate inferred vs simulated phase spread."""
    all_results = []
    for kappa in kappas:
        dfs = []
        for i in range(n_rep):
            df_plot = simulations.results_to_df(
                simulations.get_simulation_results_seq_depths(
                    seq_depths=seq_depths,
                    n_pop=n_pop,
                    population_kappa=kappa,
                    genes_parameters=genes_parameters,
                    n_epochs=n_epochs,
                )
            )
            # aggregate cells of the same population -> one (inf/sim mean, std) row
            df_var = cr.simulations.utils.get_df_var_inference2(
                df_plot, post_estimator="mode_posterior_phase"
            )
            df_var = df_var.copy()
            df_var["kappa"] = kappa
            df_var["rep"] = i
            dfs.append(df_var)
        all_results.append(pd.concat(dfs, ignore_index=True))
    return pd.concat(all_results, ignore_index=True)


def main():
    param_path = REPO + "data/params_g/ccg_zhang_context.csv"
    result_path = REPO + "results/simulations/"
    os.makedirs(result_path + "response_curve/", exist_ok=True)
    os.makedirs(result_path + "FIGURE_1/", exist_ok=True)

    df_clock = pd.read_csv(param_path, index_col=0)
    if "gene" in df_clock.columns:
        df_clock = df_clock.drop(columns=["gene"])

    # --- simulate + infer every (kappa, seq_depth, population) ---
    result2 = get_cstd_diff2(
        genes_parameters=df_clock,
        kappas=KAPPAS,
        n_pop=N_POP,
        n_rep=N_REP,
        n_epochs=N_EPOCHS,
        seq_depths=SEQ_DEPTHS,
    )

    result2["th_std"] = [circular_std(x) for x in result2["kappa"]]
    result2["sim_R"] = sr.cstd2R(result2["th_std"])
    result2["inf_R"] = sr.cstd2R(result2["inf_population_std"])
    result2["AE"] = sr.circular_deviation(
        result2["sim_population_mean"], result2["inf_population_mean"], period=2 * np.pi
    )
    result2["inf_population_mean_h"] = result2["inf_population_mean"] * rh
    result2["inf_population_std_h"] = result2["inf_population_std"] * rh
    result2["sim_population_mean_h"] = result2["sim_population_mean"] * rh
    result2["sim_population_std_h"] = result2["sim_population_std"] * rh
    result2["th_std_h"] = result2["th_std"] * rh

    pop_mean_phases_h = (np.linspace(0, 2 * np.pi, N_POP + 1)[:-1]) * rh
    result2["external_time"] = pop_mean_phases_h[result2.population.values.astype(int)]

    pop_result_path = (
        result_path + "response_curve/" + f"pop_result_{N_EPOCHS}epochs_{N_POP}tmp.csv"
    )
    result2.to_csv(pop_result_path, index=False)

    # --- sigma_bio quadrature estimator (variance-averaged response curve) ---
    result2["external_time"] = np.round(result2["external_time"]).astype(int)
    result2["true_std"] = result2["kappa"].apply(kappa2circular_std)
    result2["true_std_h"] = result2["true_std"] * rh
    result2["sd_zt"] = (
        result2["seq_depth"].astype(str) + "_" + result2["external_time"].astype(str)
    )
    result2["Data_cSTD_h"] = result2["inf_population_std_h"]
    result2["Data_var_h"] = result2["Data_cSTD_h"] ** 2

    # technical floor: the inferred spread at the near-delta kappa=10000, mapped
    # back to every kappa sharing the same (seq_depth, external_time).
    is_technical = result2["kappa"] == 10000
    tech_sigma_df = result2[is_technical][
        ["sd_zt", "seq_depth", "external_time", "inf_population_std"]
    ].drop_duplicates()
    tech_sigma_dict = dict(zip(tech_sigma_df["sd_zt"], tech_sigma_df["inf_population_std"]))
    result2["Technical_cSTD"] = result2["sd_zt"].map(tech_sigma_dict)
    result2["Technical_cSTD_h"] = result2["Technical_cSTD"] * rh
    result2["Technical_var_h"] = result2["Technical_cSTD_h"] ** 2

    # average *variances* (not cSTDs) over populations, then take the quadrature
    # difference to recover the biological sigma.
    resp_curve_new_df = (
        result2.groupby(["kappa", "seq_depth"])[["Data_var_h", "Technical_var_h", "AE"]]
        .mean()
        .reset_index()
    )
    resp_curve_new_df["seq_depth"] = resp_curve_new_df["seq_depth"].astype(int)
    resp_curve_new_df = resp_curve_new_df.sort_values("seq_depth", ascending=True)
    resp_curve_new_df["true_std"] = resp_curve_new_df["kappa"].apply(kappa2circular_std)
    resp_curve_new_df["true_std_h"] = resp_curve_new_df["true_std"] * rh
    resp_curve_new_df["Data_cSTD_h"] = resp_curve_new_df["Data_var_h"] ** 0.5
    resp_curve_new_df["Technical_cSTD_h"] = resp_curve_new_df["Technical_var_h"] ** 0.5
    resp_curve_new_df["Bio_cSTD_h"] = np.sqrt(
        resp_curve_new_df["Data_cSTD_h"] ** 2 - resp_curve_new_df["Technical_cSTD_h"] ** 2
    )
    resp_curve_new_df["Bio_cSTD_error_h"] = np.abs(
        resp_curve_new_df["Bio_cSTD_h"] - resp_curve_new_df["true_std_h"]
    )

    resp_curve_new_df.to_csv(result_path + "FIGURE_1/response_curve_new.csv")

    print(
        f"\n SUCCESS -> {pop_result_path}"
        f"\n         -> {result_path}FIGURE_1/response_curve_new.csv"
        f"\n (pop rows={result2.shape[0]}, response-curve rows={resp_curve_new_df.shape[0]})\n"
    )


if __name__ == "__main__":
    main()
