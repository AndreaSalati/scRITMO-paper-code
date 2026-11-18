import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Supplementary Figure S8: SABER-FISH digital twin with a time varying sigma_bio (`S_FIGURE_SIGMA_BIO_FISH`)

    Only re-plots saved results. The data come from
    `experiments/sim_sigma_bio_ramp/run_sim_ramp_fish_parallel.py` (10 replicates per profile,
    see `launch_ramp_fish.sh`), written to `results/sigma_bio_ramp/`.

    * A, B: $\hat\sigma_{bio}$ per time point, ramp and constant profile. Black: the nominal
      true profile (`gen_sigma_bio_h`, a straight line), not the realized SD of the drawn phases.
      Blue: estimate (`twin`, circ=True), mean and SD over replicates.
    * C: slope of an unconstrained least squares line through the 11 time points after the first
      one (`scope == "excl10"`, `fit == "lin_sigma"`), in h per h, for both profiles. Black bar:
      true slope of the nominal profile (`gen_slope`, 2.5/44 for the ramp, 0 for the constant).
    """)
    return


@app.cell
def _():
    import os
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    from paths import REPO  # nb/_FIGURES_marimo/paths.py (repo root, trailing slash)

    # outputs of experiments/sim_sigma_bio_ramp/
    RES2 = REPO + "results/sigma_bio_ramp/"

    def save_figure(fig, name):
        """Write plot/FIGURES/<name>.{pdf,svg}."""
        from scritmo.plot.panels_plot_helpers import save_files
        save_files(fig, name, path=REPO + "plot/FIGURES/")

    return RES2, mo, np, os, pd, plt, save_figure


@app.cell
def _(RES2, os, pd):
    def load_csv(name):
        # keep_default_na=False: the scenario "null" and circ "na" must stay strings
        return pd.read_csv(os.path.join(RES2, name), keep_default_na=False, na_values=[""])

    s1 = load_csv("sim_ramp_fish_shell1.csv")
    tr = load_csv("sim_ramp_fish_trend.csv")
    for _df in (s1, tr):
        _df["circ"] = _df["circ"].astype(str)
    print(f"ramp-fish: {len(s1)} shell1 rows, replicates per scenario "
          f"{s1.groupby('scenario').replicate.nunique().to_dict()}")
    return s1, tr


@app.cell
def _(np, pd, plt, s1, save_figure, tr):
    from matplotlib.lines import Line2D as _Line2D

    _C_EST = "#2a78d6"
    plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.7, "pdf.fonttype": 42})
    fig_fish_T = plt.figure(figsize=(7.4, 2.7))
    _gs0 = fig_fish_T.add_gridspec(1, 2, width_ratios=[2.15, 0.6], wspace=0.42, top=0.80,
                                   bottom=0.17, left=0.07, right=0.99)
    _gs = _gs0[0, 0].subgridspec(1, 2, wspace=0.12)
    _gsC = _gs0[0, 1].subgridspec(1, 1)

    def _profile(ax, scen):
        _sub = s1[(s1.scenario == scen) & (s1.model == "twin") & (s1.circ == "True")]
        # truth = the nominal profile the phases were drawn with (no sampling wiggle)
        _tru = _sub.groupby("t")["gen_sigma_bio_h"].mean()
        _g = _sub.groupby("t")["bio_filled_h"].agg(["mean", "std"])
        ax.plot(_g.index, _g["mean"], color=_C_EST, lw=1.2, marker="o", ms=2.6, zorder=3)
        ax.fill_between(_g.index, _g["mean"] - _g["std"], _g["mean"] + _g["std"], color=_C_EST,
                        alpha=0.13, lw=0, zorder=2)
        ax.plot(_tru.index, _tru.values, color="k", lw=1.0, zorder=5)
        ax.set_ylim(0.3, 5.2)
        ax.set_xlim(8, 56)
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.set_xlabel("time after dexamethasone (h)")
        ax.set_ylabel("$\\hat\\sigma_{bio}$ (h)")
        ax.grid(alpha=0.25, lw=0.5)

    _axA = fig_fish_T.add_subplot(_gs[0, 0])
    _profile(_axA, "ramp")
    _axA.set_title("true $\\sigma_{bio}$ rises from 1.0 to 3.5 h", fontsize=9)
    _axB = fig_fish_T.add_subplot(_gs[0, 1], sharey=_axA)
    _profile(_axB, "null")
    _axB.set_title("true $\\sigma_{bio}$ constant, 2.24 h", fontsize=9)
    _axB.set_ylabel("")
    _axB.tick_params(labelleft=False)

    # C: slope of an unconstrained least squares line through the 11 time points after the
    # first one (scope "excl10", fit "lin_sigma"), one dot per replicate
    _axC = fig_fish_T.add_subplot(_gsC[0, 0])
    _rng = np.random.default_rng(0)
    _rows = []
    for _x, _scen in enumerate(("ramp", "null")):
        _sel = tr[(tr.scenario == _scen) & (tr.scope == "excl10") & (tr.fit == "lin_sigma")
                  & (tr.model == "twin") & (tr.circ == "True")]
        _g = _sel["slope"].to_numpy(float)
        _truth = float(_sel["gen_slope"].mean())
        _axC.scatter(_x + _rng.uniform(-0.06, 0.06, len(_g)), _g, s=7, color=_C_EST, alpha=0.5,
                     lw=0, zorder=2)
        _axC.errorbar(_x + 0.16, _g.mean(), yerr=_g.std(ddof=1), color=_C_EST, marker="o",
                      ms=3.4, lw=0.9, capsize=1.2, zorder=3)
        _axC.hlines(_truth, _x - 0.3, _x + 0.3, color="k", lw=1.8, zorder=4)
        _rows.append({"profile": _scen, "slope mean": _g.mean(), "slope sd": _g.std(ddof=1),
                      "true slope": _truth, "ratio": _g.mean() / _truth if abs(_truth) > 1e-9 else np.nan,
                      "n": len(_g)})
    _axC.axhline(0, color="0.6", lw=0.6, ls=":", zorder=1)
    _axC.set_xticks([0, 1], ["ramp", "constant"])
    _axC.set_xlim(-0.5, 1.5)
    _axC.set_ylabel("slope of $\\hat\\sigma_{bio}$ (h per h)")
    _axC.set_title("fitted slope", fontsize=9)
    _axC.grid(axis="y", alpha=0.25, lw=0.5)

    for _ax, _l, _dx in ((_axA, "A", -0.22), (_axB, "B", -0.10), (_axC, "C", -0.62)):
        _ax.text(_dx, 1.10, _l, transform=_ax.transAxes, fontsize=11, fontweight="bold")

    _h = [_Line2D([], [], color="k", lw=1.0, label="true value"),
          _Line2D([], [], color=_C_EST, lw=1.2, marker="o", ms=3, label="estimate")]
    fig_fish_T.legend(handles=_h, fontsize=7.6, frameon=False, loc="upper center", ncol=2,
                      bbox_to_anchor=(0.5, 1.02), handlelength=1.7, columnspacing=1.1)

    save_figure(fig_fish_T, "S_FIGURE_SIGMA_BIO_FISH")
    print(pd.DataFrame(_rows).round(4).to_string(index=False))
    # error per time point (estimate - nominal truth), mean over replicates: same pattern in
    # both profiles, follows the technical noise of the time point (bumps in A and B)
    _e = s1[(s1.model == "twin") & (s1.circ == "True")].copy()
    _e["err"] = _e.bio_filled_h - _e.gen_sigma_bio_h
    _p = _e.groupby(["t", "scenario"]).agg(err=("err", "mean"), tech=("Technical_cSTD_h", "mean"),
                                            mu=("mu_true_h", "mean")).unstack("scenario")
    print(_p.round(2).to_string())
    print("corr(error ramp, error constant) =",
          round(_p["err"]["ramp"].corr(_p["err"]["null"]), 2),
          "; corr(error, sigma_tech), ramp / constant =",
          round(_p["err"]["ramp"].corr(_p["tech"]["ramp"]), 2), "/",
          round(_p["err"]["null"].corr(_p["tech"]["null"]), 2))
    print("mean error (h): ramp", round(_e[_e.scenario == "ramp"].err.mean(), 2),
          ", constant", round(_e[_e.scenario == "null"].err.mean(), 2))
    fig_fish_T
    return


if __name__ == "__main__":
    app.run()
