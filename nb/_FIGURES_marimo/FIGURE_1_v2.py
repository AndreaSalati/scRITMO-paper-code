import marimo

__generated_with = "0.23.9"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ⚠️ "WHAT-IF" v2 — retrained, soft-prior simulations

    Copy of FIGURE_1.py repointed to `results/simulations/FIGURE_1_v2/` (outputs of
    `experiments/sim_attractor_depth_v2.py` + `sim_populations_v2.py`, built on
    `scritmo.ml.simulations.pipeline`). Inference here goes through the canonical
    `warmup_and_train` (soft prior `fix_phase=False, k_beta=2`, `kill_amps` auto) and is
    **actually refit** (`n_epochs>0`) — the old path discarded the trained result and showed
    the oracle true template. **Panel H** is the *production* σ_bio estimator (model-twin
    floor via `estimate_phase_desynchrony`), so its σ_bio=0 point is an independent estimate.
    Originals are untouched.

    # imports
    """)
    return


@app.cell
def _():
    import numpy as np
    import scanpy as sc
    import torch
    from scritmo import w, rh, ccg
    from matplotlib import pyplot as plt
    import seaborn as sns

    import pandas as pd
    import scritmo as sr

    # from helper_fn_claude import model_tempo, guide_tempo, train_tempo_model
    import scritmo.ml as cr
    from scritmo.ml import ContextModel, MI, nmp
    from scritmo.ml.utils import assemble_mp, circ_std_P, get_shift_y
    from scritmo.ml.trainer import train_ritmo
    from scritmo.plot.panels_plot_helpers import update_paper_figure, labels_panels_mosaic


    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # magic command not supported in marimo; please file an issue to add support
    # %reload_ext autoreload
    return cr, labels_panels_mosaic, np, pd, plt, rh, sns, sr, w


@app.cell
def _(plt):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as main_path

    result_path = main_path + "results/simulations/"

    # ===== NKA switch =====================================================================
    # USE_NKA=True -> read the --no-kill-amps sim outputs (FIGURE_1_v2/*_nokillamps.csv).
    # Falls back (loudly) to the kill_amps files if the NKA run hasn't produced them yet.
    USE_NKA = True
    nka_suffix = "_nokillamps" if USE_NKA else ""
    if USE_NKA:
        _need = [main_path + f"results/simulations/FIGURE_1_v2/{_n}{nka_suffix}.csv"
                 for _n in ("sim_seq_depths", "response_curve_new")]
        _missing = [_p for _p in _need if not _os.path.exists(_p)]
        if _missing:
            print("⚠ NKA files not found (run in flight?) -> falling back to kill_amps:")
            for _p in _missing:
                print("   ", _p)
            nka_suffix = ""
    print("USE_NKA =", USE_NKA, "| sim-file suffix =", repr(nka_suffix))
    # ======================================================================================
    # # Ensure consistent palette
    # palette = sns.color_palette(n_colors=len([3000, 10000, 30000, 100000]))

    # # Create a dict mapping seq_depth → color
    sd_u = sorted([3000, 10000, 30000, 100000])
    # color_dict = dict(zip(sd_u, palette))

    # Reset title weight to normal
    plt.rcParams["axes.titleweight"] = "normal"

    # If the axis labels (x and y) are also bold, use this:
    plt.rcParams["axes.labelweight"] = "normal"

    # ticks_fontsize = 8
    # plt.rcParams["xtick.labelsize"] = ticks_fontsize
    # plt.rcParams["ytick.labelsize"] = ticks_fontsize

    polar_fontsize = 13
    tick_fontsize = 10  # C, D, G, H cartesian panels
    label_fontsize = 12  # C, D, G, H cartesian panels — axis labels
    return (
        label_fontsize,
        main_path,
        nka_suffix,
        polar_fontsize,
        result_path,
        sd_u,
        tick_fontsize,
    )


@app.cell
def _(labels_panels_mosaic, plt):
    layout = [
        # ["A"] * 12,
        ["B"] * 4 + ["C"] * 4 + ["D"] * 4,
        ["E"] * 3 + ["F"] * 3 + ["G"] * 3 + ["H"] * 3,
    ]  # 1. Setup Figure: constrained_layout=True prevents y-labels from invading neighbors

    fig, axs = plt.subplot_mosaic(
        layout,
        figsize=(12, 8),
        constrained_layout=True,
        per_subplot_kw={
            "B": {"projection": "polar"},
            "F": {"projection": "polar"},
            "E": {"projection": "polar"},
        },
    )

    labels_panels_mosaic(axs)
    return axs, fig


@app.cell
def _(cr, main_path):
    params_g_ref = cr.get_ccg_pars(path=main_path + "data/params_g/ccg_zhang_context.csv")
    log_means = params_g_ref.log10_mean
    nonlog_means = 10 ** (log_means)
    return (params_g_ref,)


@app.cell
def _():
    y_label_fontsize = 12
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # gene plot
    """)
    return


@app.cell
def _(axs, fig, params_g_ref, polar_fontsize):
    _ax = axs['B']
    _ax.clear()
    params_g_ref.plot_circular(adjust_polar=True, fontsize=12, s=100, ax=_ax, polar_plot_args={'xtick_fontsize': polar_fontsize}, time_units='CT')
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # circadian counts
    """)
    return


@app.cell
def _(nka_suffix, pd, result_path):
    df_plot = pd.read_csv(result_path + f"FIGURE_1_v2/sim_seq_depths{nka_suffix}.csv")
    return (df_plot,)


@app.cell
def _(axs, df_plot, fig, label_fontsize, sd_u, sns, tick_fontsize):
    _ax = axs['C']
    _ax.clear()
    palette = sns.color_palette('magma', n_colors=len(sd_u) + 1)[1:]
    # 'rocket' is great for depth; 'viridis' is the standard for readability
    color_dict = dict(zip(sd_u, palette))
    # Map to your dictionary
    sns.lineplot(data=df_plot, x='true_phase_binned', y='circadian_counts', hue='seq_depth', palette=color_dict, ax=_ax)
    _ax.set_xlabel('True Phase [h]', fontsize=label_fontsize)
    _ax.set_ylabel('Circadian Counts (12 genes)', fontsize=label_fontsize)
    _ax.axvline(x=21, color='k', linestyle='--', alpha=0.5, label='attractor')
    _ax.legend(title='Seq. Depth', title_fontsize=10, fontsize=10)
    _ax.tick_params(axis='both', labelsize=tick_fontsize)
    fig
    return (color_dict,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MAE
    """)
    return


@app.cell
def _(df_plot, np, rh, sr, w):
    true_phase = df_plot.true_phase
    post_mean_c = df_plot.mean_posterior_phase
    post_mode_c = df_plot.mode_posterior_phase

    cad_mean = sr.circular_deviation(true_phase, post_mean_c * w, period=2 * np.pi) * rh
    cad_mode = sr.circular_deviation(true_phase, post_mode_c * w, period=2 * np.pi) * rh

    df_plot["cad_mode"] = cad_mode
    return


@app.cell
def _(axs, color_dict, df_plot, label_fontsize, sns, tick_fontsize):
    _ax = axs['D']
    _ax.clear()
    sns.lineplot(data=df_plot, x='true_phase_binned', y='cad_mode', hue='seq_depth', palette=color_dict, legend=False, ax=_ax)
    _ax.set_ylim(bottom=0)
    _ax.set_xticks([0, 6, 12, 18, 24])
    _ax.set_xlabel('True Phase [h]', fontsize=label_fontsize)
    _ax.set_ylabel('AE [h]', fontsize=label_fontsize)
    _ax.axvline(x=21.0, color='k', linestyle='--', alpha=0.5, label='attractor')
    # plt.savefig(plot_path + "MAE_vs_phase.pdf", dpi=300)
    _ax.tick_params(axis='both', labelsize=tick_fontsize)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # histos
    """)
    return


@app.cell
def _(axs, color_dict, df_plot, fig, np, polar_fontsize, sr, w):
    _ax = axs['E']
    _sd = 3000
    _subset = df_plot.query(f'seq_depth == {_sd}')
    _mad_subset = np.median(_subset.cad)
    sr.plot_polar_histogram(_subset.mode_posterior_phase * w, color=color_dict[_sd], inner_ring_size=0.2, show_grid=False, show_rlabels=False, alpha=1.0, ax=_ax, xtick_fontsize=polar_fontsize, time_units='CT')
    _ax.set_title(f'Seq. Depth = {_sd}', fontsize=12)
    fig
    return


@app.cell
def _(axs, color_dict, df_plot, np, polar_fontsize, sr, w):
    _ax = axs['F']
    _sd = 30000
    _subset = df_plot.query(f'seq_depth == {_sd}')
    _mad_subset = np.median(_subset.cad)
    sr.plot_polar_histogram(_subset.mode_posterior_phase * w, color=color_dict[_sd], inner_ring_size=0.2, show_grid=False, show_rlabels=False, alpha=1.0, ax=_ax, xtick_fontsize=polar_fontsize, time_units='CT')
    _ax.set_title(f'Seq. Depth = {_sd}', fontsize=12)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # posterior cSTD bin box
    """)
    return


@app.cell
def _(df_plot):
    df_plot["Posterior cSTD bin"] = df_plot.groupby(["seq_depth", "true_phase_binned"])[
        "posterior_std"
    ].transform(lambda x: ["high" if v > x.median() else "low" for v in x])
    return


@app.cell
def _():
    box_xtick_fontsize = 8  # polar plots use xtick_fontsize (defined above)
    return


@app.cell
def _(df_plot):
    df_plot.groupby(["seq_depth", "Posterior cSTD bin"]).size()
    return


@app.cell
def _(axs, color_dict, df_plot, fig, label_fontsize, sr, tick_fontsize):
    _ax = axs['G']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_plot, x='seq_depth', y='cad', hue='Posterior cSTD bin', color_col='seq_depth', palette=color_dict, kind='box', ax=_ax, hue_order=['high', 'low'], showfliers=False, rotation=0, add_pvalues=True, show_color_legend=False, xticks_fontsize=tick_fontsize, hatch_density='//')
    _ax.tick_params(axis='y', labelsize=tick_fontsize)
    _ax.set_xlabel('Seq. depth (UMI/cell)', fontsize=label_fontsize)
    _ax.set_ylabel('AE [h]', fontsize=label_fontsize)
    _ax.legend_ = _ax.get_legend()
    if _ax.legend_ is not None:  # The binary split (Light/Dark)
        _ax.legend_.set_title('sc Posterior uncertainty', prop={'size': 12})  # The base color category
        for _txt in _ax.legend_.get_texts():  # the 'high'/'low' entry labels
            _txt.set_fontsize(12)
    fig  # Your color dict  # <--- Box mode  # Explicit order ensures Light/Dark logic matches  # kwargs passed to seaborn
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # accuracy h
    """)
    return


@app.cell
def _(nka_suffix, pd, result_path):
    resp_curve_new_df = pd.read_csv(result_path + f"FIGURE_1_v2/response_curve_new{nka_suffix}.csv")
    return (resp_curve_new_df,)


@app.cell
def _(resp_curve_new_df):
    resp_curve_new_df.true_std_h.unique()
    return


@app.cell
def _(resp_curve_new_df):
    resp_curve_new_df["seq_depth"] = resp_curve_new_df["seq_depth"].astype(int)
    resp_curve_new_df["seq_depth"][0]
    return


@app.cell
def _(color_dict):
    color_dict_ = {str(k): v for k, v in color_dict.items()}
    return (color_dict_,)


@app.cell
def _(
    axs,
    color_dict_,
    fig,
    label_fontsize,
    resp_curve_new_df,
    sns,
    tick_fontsize,
):
    _ax = axs['H']
    _ax.clear()
    sns.boxplot(data=resp_curve_new_df, x='seq_depth', y='Bio_cSTD_error_h', palette=color_dict_, ax=_ax)
    _ax.set_xticklabels(_ax.get_xticklabels(), ha='center', fontsize=tick_fontsize)
    _ax.tick_params(axis='both', labelsize=tick_fontsize)
    _ax.set_xlabel('Seq. depth (UMI/cell)', fontsize=label_fontsize)
    _ax.set_ylabel('$| \\sigma_{\\text{bio}} - \\hat{\\sigma}_{\\text{bio}} |$ [h]', fontsize=label_fontsize)
    _ax.set_title('Estimator accuracy')
    fig
    return


@app.cell
def _(axs, fig, labels_panels_mosaic):
    labels_panels_mosaic(axs)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # save
    """)
    return


@app.cell
def _():
    from scritmo.plot.panels_plot_helpers import save_files

    return (save_files,)


@app.cell
def _(axs, fig, main_path):
    import os as _os
    path_felix = main_path + 'plot/felix_presentation/1_v2/'
    _os.makedirs(path_felix, exist_ok=True)
    label_texts = []
    for key, _ax in axs.items():
    # 1. Hide all the bold letter labels you added via ax.text()
        for txt in _ax.texts:
            if txt.get_fontweight() == 'bold' and txt.get_fontsize() == 20:
                txt.set_visible(False)
                label_texts.append(txt)
    for key, _ax in axs.items():
        if key.startswith('L'):
            continue
    # 2. Save each panel by hiding everything else
        for a in axs.values():
            a.set_visible(False)
        _ax.set_visible(True)
        fig.savefig(_os.path.join(path_felix, f'panel_{key}.png'), dpi=300, bbox_inches='tight', pad_inches=0.15, facecolor=fig.get_facecolor())
        print(f'Saved panel_{key}.png')  # hide ALL axes
    for a in axs.values():
        a.set_visible(True)
    for txt in label_texts:
    # 3. Restore everything so the full figure still works
        txt.set_visible(True)  # show only the one we want
    return


@app.cell
def _(fig, main_path, save_files):
    figurename = "FIGURE_1_v2"

    save_files(fig, figurename, path=main_path + "plot/FIGURES/")
    return


if __name__ == "__main__":
    app.run()
