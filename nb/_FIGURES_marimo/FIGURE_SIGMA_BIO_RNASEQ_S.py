import marimo

__generated_with = "0.24.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Supplementary Figure S9: scRNA-seq simulation with a time varying sigma_bio (`S_FIGURE_SIGMA_BIO_RNASEQ`)

    Only re-plots saved results. The data come from
    `experiments/sim_sigma_bio_ramp/run_sim_ramp_rnaseq_parallel.py` (see `launch_ramp_rnaseq.sh`),
    written to `results/sigma_bio_ramp/`; design `twoday12` (12 time points over two days),
    circ=True, 5 replicates per setting.

    * One panel: $\hat\sigma_{bio}$ per time point (`bio_filled_h`), mean and SD over replicates,
      for the ramp and the constant profile (rows) and three depths (columns). Black: truth.
    """)
    return


@app.cell
def _():
    import glob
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

    return RES2, glob, mo, np, os, pd, plt, save_figure


@app.cell
def _(RES2, glob, os, pd):
    PREFIX = "sim_ramp_rnaseq"

    def load_kind(kind):
        # merged file if the sweep finished, else concatenate the finished shards
        merged = os.path.join(RES2, f"{PREFIX}_{kind}.csv")
        files = [merged] if os.path.exists(merged) else sorted(
            glob.glob(os.path.join(RES2, "shards", f"{PREFIX}_s*_r*_{kind}.csv")))
        return pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""]) for f in files],
                         ignore_index=True)

    DESIGN = "twoday12"
    s1 = load_kind("shell1")
    s2 = load_kind("shell2")
    for _df in (s1, s2):
        _df["circ"] = _df["circ"].astype(str)
    # model "twin" = the estimate
    s1 = s1[(s1.design == DESIGN) & (s1.circ == "True") & (s1.model == "twin")].copy()
    s2 = s2[(s2.design == DESIGN) & (s2.circ == "True") & (s2.model == "twin")].copy()
    print(f"{DESIGN}: {len(s1)} shell1 rows, {len(s2)} shell2 rows, replicates per setting "
          f"{s2.groupby(['scenario', 'seq_depth']).size().unique().tolist()}")
    return s1, s2


@app.cell
def _(np, plt, s1, save_figure):
    from matplotlib.lines import Line2D

    _C_TWIN = "#2a78d6"
    _dep = [3000, 10000, 30000]
    _rows = [("ramp", "ramp\n1.0 to 3.5 h"), ("null", "constant\n2.25 h")]

    plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.7, "pdf.fonttype": 42})
    fig_reb = plt.figure(figsize=(7.2, 3.9))
    _gsA = fig_reb.add_gridspec(2, 3, hspace=0.12, wspace=0.07, top=0.84)

    _axsA = np.empty((2, 3), dtype=object)
    for _i, (_sk, _sl) in enumerate(_rows):
        for _j, _d in enumerate(_dep):
            _ax = fig_reb.add_subplot(_gsA[_i, _j],
                                      sharex=_axsA[0, 0] if (_i or _j) else None,
                                      sharey=_axsA[0, 0] if (_i or _j) else None)
            _axsA[_i, _j] = _ax
            _sub = s1[(s1.scenario == _sk) & (s1.seq_depth == _d)]
            _ax.axhline(0, color="#999999", lw=0.6, ls=":", zorder=1)
            _g = _sub.groupby("t")["bio_filled_h"].agg(["mean", "std"])
            _ax.plot(_g.index, _g["mean"], color=_C_TWIN, lw=1.2, marker="o", ms=2.6, zorder=3)
            _ax.fill_between(_g.index, _g["mean"] - _g["std"], _g["mean"] + _g["std"],
                             color=_C_TWIN, alpha=0.13, lw=0, zorder=2)
            _tru = _sub.groupby("t")["realized_sigma_bio_h"].mean()
            _ax.plot(_tru.index, _tru.values, color="k", lw=1.0, zorder=5)
            _ax.scatter(_tru.index, _tru.values, color="k", s=9, zorder=6, lw=0)
            _ax.grid(alpha=0.25, lw=0.5)
            _ax.set_ylim(-0.7, 5.2)
            _ax.set_xticks([0, 12, 24, 36])
            if _i == 0:
                _ax.set_title(f"{_d // 1000}k UMI per cell", fontsize=9.5)
            if _j == 0:
                _ax.set_ylabel(f"{_sl}\n$\\hat\\sigma_{{bio}}$ (h)")
            else:
                _ax.tick_params(labelleft=False)
            if _i < len(_rows) - 1:
                _ax.tick_params(labelbottom=False)
            else:
                _ax.set_xlabel("ZT (h), two days")
    _hA = [Line2D([], [], color="k", lw=1.0, marker="o", ms=3, label="true value"),
           Line2D([], [], color=_C_TWIN, lw=1.2, marker="o", ms=3, label="estimate")]
    fig_reb.legend(handles=_hA, fontsize=8, frameon=False, loc="upper center", ncol=2,
                   bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.6)

    save_figure(fig_reb, "S_FIGURE_SIGMA_BIO_RNASEQ")
    fig_reb
    return


if __name__ == "__main__":
    app.run()
