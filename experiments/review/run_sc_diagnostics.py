"""
Single-cell-level presentation diagnostics -- reviewer point #5 in rebuttal-plan.md
(comments R2-5, R2-6). See WORK/scRITMO/Review/claude/5_sc_plots.md.

This is NOT a simulation. It reads the EXISTING per-cell inference results for the
mammal datasets (produced upstream by the FIGURE_MAMMAL pipeline, stored in
results/separate/{ccg,big}{run_suffix}_run.csv -- default run_suffix
`_soft_nokillamps`, the production soft Von-Mises phi_g prior k_beta=2/kill_amps=False
regime) and emits tidy per-cell + summary CSVs for the two "replace boxplots with
scatter + R^2" asks:

  * R2-5: full scatter of per-cell absolute error (AE) vs posterior width sigma_u
          (col `post_std_c`), quantified with R^2 / Spearman -- replaces the
          low/high binning in Fig S3C.
  * R2-6: full predicted-vs-true phase scatter per context, quantified with the
          median AE, a circular R^2 about the identity line (`circ_r2_identity`)
          and the Jammalamadaka circular correlation (`circ_corr_phase`) --
          replaces the AE boxplots (Fig 2F/3H).

Phases are CIRCULAR. Inference is identifiable only up to a global per-context
rotation, so for the pred-vs-true scatter we align each context's predicted phases
to the external ZT with `optimal_shift` (allow_flip=False, matching get_shift_y).
The per-cell AE in the source CSV (`MAE`) already reflects that alignment -- we
assert our re-derived AE matches it as a sanity check.

Outputs (results/review/):
  * sc_percell.csv     -- one row per cell x set_type (for the scatter plots)
  * sc_diag_stats.csv  -- per-(set_type, context) and pooled summary stats

Usage:
  python run_sc_diagnostics.py
  python run_sc_diagnostics.py --out ../results/sc_percell.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from scritmo import rh  # 24 / (2*pi): radians -> hours
from scritmo.circular.align import optimal_shift

from paths import RESULTS_DIR, SEPARATE_DIR as SEPARATE  # repo-relative, see experiments/review/paths.py

HERE = os.path.dirname(os.path.abspath(__file__))

# set_type key -> human-readable label used in the paper / rebuttal
SET_LABELS = {"ccg": "Clock-Reference", "big": "Extended-Set"}


def circ_corr(a, b):
    """Jammalamadaka-Sarma circular correlation coefficient (a, b in radians)."""
    a = np.asarray(a)
    b = np.asarray(b)
    abar = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
    bbar = np.arctan2(np.sin(b).mean(), np.cos(b).mean())
    sa = np.sin(a - abar)
    sb = np.sin(b - bbar)
    denom = np.sqrt(np.sum(sa**2) * np.sum(sb**2))
    return float(np.sum(sa * sb) / denom) if denom > 0 else np.nan


def circ_ae_h(pred, true):
    """Per-cell circular absolute error in hours."""
    d = np.abs((pred - true + np.pi) % (2 * np.pi) - np.pi)
    return d * rh


def align_context(df):
    """Add `pred_aligned` (rad): predicted phase rotated to the external ZT,
    per context, removing the global rotation degeneracy."""
    out = df.copy()
    out["pred_aligned"] = np.nan
    for ct, sub in df.groupby("context"):
        aligned, _ = optimal_shift(
            sub["pred_phase"].values,
            sub["true_phase"].values,
            allow_flip=False,
            verbose=False,
        )
        out.loc[sub.index, "pred_aligned"] = aligned
    return out


def load_run(set_type, run_suffix=""):
    path = os.path.join(SEPARATE, f"{set_type}{run_suffix}_run.csv")
    df = pd.read_csv(path, index_col=0)
    df = df.rename(columns={"MAE": "AE_h", "post_std_c": "sigma_u_h"})
    keep = [
        "context", "organ", "celltype", "true_phase", "pred_phase",
        "post_mode", "pred_aligned", "AE_h", "sigma_u_h", "ext_time_hours",
    ]
    df = align_context(df)
    df["set_type"] = set_type
    df["set_label"] = SET_LABELS[set_type]

    # --- circadian-phase control (mirrors the paper's Fig 1G / S3C stratification) ---
    # sigma_u varies systematically across the cycle (Fig S1B), so the manuscript splits
    # cells into below/above-median sigma_u *within each (context, timepoint)* group, to
    # keep that cross-phase variation out of the comparison. We reproduce that exact split
    # and also add a within-ZT-centered sigma_u (sigma_u minus its per-(context, ZT) median)
    # so the AE-vs-sigma_u relationship can be shown after removing the phase component.
    df["ZT"] = np.round(df["ext_time_hours"]).astype(int)
    grp = df.groupby(["context", "ZT"])["sigma_u_h"]
    df["sigma_u_bin"] = grp.transform(lambda x: np.where(x > x.median(), "high", "low"))
    df["sigma_u_centered_h"] = df["sigma_u_h"] - grp.transform("median")

    keep = keep + ["ZT", "sigma_u_bin", "sigma_u_centered_h"]
    return df[["set_type", "set_label"] + [c for c in keep if c in df.columns]]


def within_zt_spearman(df):
    """Spearman of AE vs sigma_u after removing circadian-phase covariation: rank
    within each (context, ZT) group, then correlate the pooled within-group ranks
    (a stratified / partial Spearman controlling for timepoint)."""
    from scipy.stats import rankdata
    rx, ry = [], []
    for _, g in df.groupby(["context", "ZT"]):
        if len(g) < 10:
            continue
        rx.append(rankdata(g["sigma_u_h"].values))
        ry.append(rankdata(g["AE_h"].values))
    rx, ry = np.concatenate(rx), np.concatenate(ry)
    return float(np.corrcoef(rx, ry)[0, 1])


def resultant_length(pred, true):
    """Mean resultant length R of the phase error (pred-true). R=1 -> predictions
    perfectly locked to the true ZT, R=0 -> uniform (no phase information). Robust
    when the true ZT takes only a few discrete values (unlike the JS circular
    correlation, whose reference circular mean is degenerate on a balanced grid)."""
    d = pred - true
    return float(np.hypot(np.mean(np.cos(d)), np.mean(np.sin(d))))


def circ_r2_identity(pred, true):
    """Circular coefficient of determination about the identity (y=x) line.
    R2 = 1 - SS_res / SS_tot, with residuals = the wrapped circular error
    (pred - true) and SS_tot = the wrapped deviation of true from its circular
    mean. Measures how well predictions track the true ZT along the diagonal the
    pred-vs-true panel draws (NOT a free regression fit); can be negative when
    predictions are worse than the circular mean. Distinct from the squared
    circular correlation (`circ_corr`**2)."""
    pred = np.asarray(pred)
    true = np.asarray(true)
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    resid = wrap(pred - true)
    tbar = np.arctan2(np.sin(true).mean(), np.cos(true).mean())
    tot = wrap(true - tbar)
    ss_tot = float(np.sum(tot**2))
    return float(1.0 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else np.nan


def stats_block(df, set_type, context):
    ae = df["AE_h"].values
    su = df["sigma_u_h"].values
    pr = pearsonr(su, ae)
    sr_ = spearmanr(su, ae)
    return {
        "set_type": set_type,
        "set_label": SET_LABELS[set_type],
        "context": context,
        "n_cells": len(df),
        # R2-5: AE vs sigma_u
        "pearson_r_AE_sigma": pr.statistic,
        "R2_AE_sigma": pr.statistic**2,
        "spearman_rho_AE_sigma": sr_.statistic,
        "spearman_rho_within_ZT": within_zt_spearman(df),
        "slope_AE_sigma": np.polyfit(su, ae, 1)[0],
        # R2-6: pred vs true phase
        "R_error": resultant_length(df["pred_aligned"].values, df["true_phase"].values),
        "circ_corr_phase": circ_corr(df["pred_aligned"].values, df["true_phase"].values),
        "circ_r2_identity": circ_r2_identity(df["pred_aligned"].values, df["true_phase"].values),
        "n_ZT": int(np.unique(np.round(df["true_phase"].values, 3)).size),
        "median_AE_h": float(np.median(ae)),
        "mean_sigma_u_h": float(np.mean(su)),
    }


def zt_stats(df, set_type):
    """Per-(context, ZT) AE-vs-sigma_u correlation (Spearman + Pearson). Used to
    contrast the pooled correlation with the distribution of single-timepoint
    correlations (the circadian-phase control)."""
    rows = []
    for (ct, zt), g in df.groupby(["context", "ZT"]):
        if len(g) < 10:
            continue
        rows.append({
            "set_type": set_type,
            "set_label": SET_LABELS[set_type],
            "context": ct,
            "ZT": int(zt),
            "n_cells": len(g),
            "spearman_rho": spearmanr(g["sigma_u_h"], g["AE_h"]).statistic,
            "pearson_r": pearsonr(g["sigma_u_h"], g["AE_h"]).statistic,
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set-types", nargs="+", default=["ccg", "big"])
    ap.add_argument("--run-suffix", default="_soft_nokillamps",
                    help="result-variant suffix on the source run CSVs. Default "
                         "'_soft_nokillamps' = production soft Von-Mises phi_g prior "
                         "(k_beta=2, kill_amps=False). Pass '' for the legacy run.")
    ap.add_argument("--out", default=os.path.join(RESULTS_DIR, "sc_percell.csv"))
    ap.add_argument("--stats-out", default=os.path.join(RESULTS_DIR, "sc_diag_stats.csv"))
    ap.add_argument("--zt-stats-out", default=os.path.join(RESULTS_DIR, "sc_zt_stats.csv"))
    args = ap.parse_args()

    percell = []
    stats = []
    ztstats = []
    for st in args.set_types:
        df = load_run(st, args.run_suffix)

        # --- sanity: re-derived AE must match the stored AE column ---
        ae_check = circ_ae_h(df["pred_aligned"].values, df["true_phase"].values)
        med_abs_diff = np.median(np.abs(ae_check - df["AE_h"].values))
        print(f"[{st}{args.run_suffix}] n={len(df)}  contexts={df['context'].nunique()}  "
              f"median|AE_recomputed - AE_stored| = {med_abs_diff:.3f} h")
        assert med_abs_diff < 0.5, (
            f"alignment mismatch for {st}: median diff {med_abs_diff:.3f} h "
            "-- per-context shift convention is off")

        percell.append(df)
        for ct, sub in df.groupby("context"):
            stats.append(stats_block(sub, st, ct))
        stats.append(stats_block(df, st, "__POOLED__"))
        ztstats.extend(zt_stats(df, st))

    percell = pd.concat(percell, ignore_index=True)
    stats = pd.DataFrame(stats)
    ztstats = pd.DataFrame(ztstats)

    for path, frame in [(args.out, percell), (args.stats_out, stats),
                        (args.zt_stats_out, ztstats)]:
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        frame.to_csv(path, index=False)
        print(f"wrote {path}  ({frame.shape[0]} rows)")

    # quick console summary
    pooled = stats[stats["context"] == "__POOLED__"]
    print("\nPOOLED summary:")
    print(pooled[["set_label", "n_cells", "R2_AE_sigma",
                  "spearman_rho_AE_sigma", "circ_r2_identity", "circ_corr_phase",
                  "median_AE_h"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
