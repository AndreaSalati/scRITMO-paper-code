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
    # ⚠️ "WHAT-IF" v2 — retrained, soft-prior supplement

    Copy of FIGURE_1_S.py repointed to `results/simulations/FIGURE_1_v2/`. Panel B uses the
    retrained attractor sim (`sim_attractor_depth_v2.py`); panels C/D/E use
    `sim_populations_v2.py`'s `pop_result.csv`, where **Technical_cSTD / Bio_cSTD already come
    from the production model twin** (`estimate_phase_desynchrony`) — the κ=10000-reference
    floor lookup is removed. Originals untouched.

    # imports
    """)
    return


@app.cell
def _():
    import numpy as np
    import scanpy as sc
    import scritmo

    import pandas as pd
    import torch
    from sklearn.preprocessing import OneHotEncoder

    import scritmo as sr
    from scritmo import w, rh, ccg

    sr.paper_style()
    import scritmo.ml as cr
    from scritmo.ml.simulations import simulations 
    from scritmo.ml import context_model
    from scritmo.ml import trainer
    from anndata import AnnData


    import matplotlib.pyplot as plt
    import seaborn as sns
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    return cr, np, pd, plt, rh, sns, sr, w


@app.cell
def _(plt):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as main_path

    plot_path = main_path + "plot/sim/"
    plot_path_intro = main_path + "plot/intro/"
    _os.makedirs(plot_path, exist_ok=True)

    # ===== NKA switch =====================================================================
    # USE_NKA=True -> read the --no-kill-amps sim outputs (FIGURE_1_v2/*_nokillamps.csv) for
    # ALL the sim-driven panels (B from sim_seq_depths, C/D/E from pop_result).
    # Falls back (loudly) to the kill_amps files if the NKA run hasn't produced them yet.
    USE_NKA = True
    nka_suffix = "_nokillamps" if USE_NKA else ""
    if USE_NKA:
        _need = [main_path + f"results/simulations/FIGURE_1_v2/{_n}{nka_suffix}.csv"
                 for _n in ("pop_result", "sim_seq_depths")]
        _missing = [_p for _p in _need if not _os.path.exists(_p)]
        if _missing:
            print("⚠ NKA files not found (run in flight?) -> falling back to kill_amps:")
            for _p in _missing:
                print("   ", _p)
            nka_suffix = ""
    print("USE_NKA =", USE_NKA, "| sim-file suffix =", repr(nka_suffix))
    # ======================================================================================

    # Reset title weight to normal
    plt.rcParams["axes.titleweight"] = "normal"

    # If the axis labels (x and y) are also bold, use this:
    plt.rcParams["axes.labelweight"] = "normal"
    return main_path, nka_suffix, plot_path


@app.cell
def _(plt):
    # Panels C/D of the old layout (mean vs mode MAE vs phase, MAE vs depth) were cut as redundant
    # with Fig 1D; the old E-H are now C-F.
    layout = [['A', 'B'], ['C', 'D'], ['E', 'F']]
    fig, axs = plt.subplot_mosaic(layout, figsize=(11, 14), constrained_layout=True)
    for _i, (key, _ax) in enumerate(sorted(axs.items())):
        label = key
    # 2. Label the empty axes FIRST
        _ax.text(-0.05, 1.05, label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')  # ["J", "K", "L"],  # 1. Setup Figure: constrained_layout=True prevents y-labels from invading neighbors  # per_subplot_kw={  #     "C": {"projection": "polar"},  #     "G": {"projection": "polar"},  #     "H": {"projection": "polar"},  # },  # You can customize the letter list if keys aren't 'A', 'B', 'C'  # Or string.ascii_uppercase[i]
    return axs, fig


@app.cell
def _(main_path, np, sr):
    param_path = main_path + "data/params_g/ccg_zhang_context.csv"
    param_path2 = main_path + "nb/clock_ccg_params_g.csv"
    df_clock_new = sr.Beta(param_path)
    df_clock = df_clock_new
    df_clock['gene'] = df_clock.index
    theta = np.linspace(0, 2 * np.pi, 200)
    rh_1 = 24 / (2 * np.pi)
    mu_dict = {}
    phase_dict = {}
    return df_clock, mu_dict, phase_dict, rh_1, theta


@app.cell
def _(df_clock, mu_dict, np, phase_dict, plt, theta):
    df_clock['gene'] = df_clock.index
    _total_mu = np.zeros_like(theta)
    for _, row in df_clock.iterrows():
        mu = np.exp(row['a_1'] * np.cos(theta) + row['b_1'] * np.sin(theta) + row['a_0'])
        phase = np.arctan2(row['b_1'], row['a_1']) % (2 * np.pi)
        mu_dict[row['gene']] = mu
        phase_dict[row['gene']] = phase
        _total_mu = _total_mu + mu
    sorted_genes = sorted(phase_dict, key=phase_dict.get)
    n_genes = len(sorted_genes)
    cmap = plt.get_cmap('magma')
    if 'gene' in df_clock.columns:
        df_clock_1 = df_clock.drop('gene', axis=1)
    return


@app.cell
def _(main_path, nka_suffix, np, pd, rh_1, sr, w):
    # df_plot = simulations.results_to_df(
    #     simulations.get_simulation_results_seq_depths(
    #         seq_depths=[3000, 10000, 30000, 100000],
    #         genes_parameters=df_clock,
    #         n_epochs=200,
    #         n_theta=100,
    #     )
    # )
    df_plot = pd.read_csv(main_path + f"results/simulations/FIGURE_1_v2/sim_seq_depths{nka_suffix}.csv")
    # df_plot.to_csv(
    #     "/home/maxine/Documents/andrea/context_repo/results/simulations/FIGURE_1/sim_seq_depths.csv"
    df_plot['cad_mean'] = sr.circular_deviation(df_plot['true_phase'], df_plot['mean_posterior_phase'] * w, period=2 * np.pi) * rh_1
    # read df_plot
    df_plot['cad_mode'] = sr.circular_deviation(df_plot['true_phase'], df_plot['mode_posterior_phase'] * w, period=2 * np.pi) * rh_1
    return (df_plot,)


@app.cell
def _(sns):
    sd_u = [3000, 10000, 30000, 100000]
    palette = sns.color_palette("magma", n_colors=len(sd_u) + 1)[1:]
    # Map to your dictionary
    color_dict = dict(zip(sd_u, palette))
    color_dict
    return color_dict, sd_u


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # posteriod cstd
    """)
    return


@app.cell
def _(axs, color_dict, df_plot, sns):
    _ax = axs['B']
    _ax.clear()
    sns.lineplot(data=df_plot, x='true_phase_binned', y='posterior_std', hue='seq_depth', legend=True, palette=color_dict, ax=_ax)
    _ax.set_ylim(bottom=0)
    _ax.set_xticks([0, 6, 12, 18, 24])
    _ax.set_xlabel('True Phase [h]')
    _ax.set_ylabel('Posterior cSTD [h]')
    _ax.axvline(x=21, color='k', linestyle='--', alpha=0.5, label='attractor')
    # framed legend in free space above the curves (title and entries at the same size)
    _ax.set_ylim(0, 5.9)
    _ax.legend(title='Seq. Depth', loc='upper center', ncol=3, fontsize=10, title_fontsize=10, frameon=True, columnspacing=1.0, handlelength=1.5)
    # Place the legend outside the plot, anchored to the right
      # bbox_to_anchor=(1.05, 1),
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # posterior boxplots vs MAE
    """)
    return


@app.cell
def _(df_plot):
    df_plot["Posterior cSTD bin"] = df_plot.groupby(["seq_depth", "true_phase_binned"])[
        "posterior_std"
    ].transform(lambda x: ["high" if v > x.median() else "low" for v in x])
    return


@app.cell
def _(axs, cr, main_path, sns):
    params_g_ref = cr.get_ccg_pars(path=main_path + "data/params_g/ccg_zhang_context.csv")
    log_means = params_g_ref.log10_mean
    nonlog_means = 10 ** log_means
    _ax = axs['A']
    _ax.clear()
    sns.barplot(x=nonlog_means.index, y=nonlog_means.values, ax=_ax)
    _ax.set_xticklabels(_ax.get_xticklabels(), rotation=45, ha='center', fontsize=8)
    _ax.set_xlabel('')
    _ax.set_yscale('log')
    # ax.set_ylabel("log10(mean)")
    _ax.set_ylabel('Mean Expression (log10)')
    # ax.set_ylabel("log10(mean)", rotation=0, ha="left", va="bottom")
    # ax.yaxis.set_label_coords(0.0, 1.02)
    # ax.set_title("log10 Mean Expression")
    return


@app.cell
def _():
    # figg, ax = plt.subplots(figsize=(4, 5))

    # sr.plot_dual_layer_hatch(
    #     data=df_plot,
    #     x="seq_depth",
    #     y="cad",
    #     hue="Posterior cSTD bin",  # The binary split (Light/Dark)
    #     color_col="seq_depth",  # The base color category
    #     palette=color_dict,  # Your color dict
    #     kind="box",  # <--- Box mode
    #     ax=ax,
    #     hue_order=[
    #         "high",
    #         "low",
    #     ],  # Explicit order ensures Light/Dark logic matches
    #     showfliers=False,  # kwargs passed to seaborn
    #     # xticks_col="celltype1",
    #     rotation=0,
    #     add_pvalues=True,
    #     show_color_legend=False,
    # )

    # ax.set_ylabel("MAE [h]")
    # ax.legend_ = ax.get_legend()
    # if ax.legend_ is not None:
    #     ax.legend_.set_title("sc Posterior uncertainty", prop={"size": 12})


    # figg.savefig("boxplot_panel.svg")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # complicated plot
    """)
    return


@app.cell
def _():
    # res = simulations.get_simulation_results(seq_depth=10**4, genes_parameters=df_clock)

    # from context_repo.simulations.simulation_plot import plot_bias_phase

    # ax = axs["E"]
    # # ax = plot_bias_phase(res, ax=ax)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # reponse curve stuff many points
    """)
    return


@app.cell
def _(np):
    from scipy.optimize import curve_fit
    from sklearn.metrics import r2_score


    # Define model
    def quadrature_model(B, T):
        return np.sqrt(B**2 + T**2)

    return curve_fit, quadrature_model, r2_score


@app.cell
def _(main_path, nka_suffix, np, pd, rh_1, sr):
    # v2: per-(kappa, seq_depth, population) desync rows from sim_populations_v2.py. Already
    # carries the PRODUCTION model-twin Technical_cSTD_h / Bio_cSTD_h (no kappa=10000 lookup).
    result2 = pd.read_csv(main_path + f"results/simulations/FIGURE_1_v2/pop_result{nka_suffix}.csv")
    result2['external_time'] = np.round(result2['external_time']).astype(int)
    result2['true_std'] = result2['kappa'].apply(lambda x: sr.kappa2circular_std(x))
    result2['true_std_h'] = result2['true_std'] * rh_1
    # legacy-name aliases so the downstream panel cells (written for the old radian-named
    # schema) keep working: Data/Technical/Bio cSTD here are already in HOURS.
    result2['Data_cSTD_h'] = result2['Data_cSTD_h']
    result2['inf_population_std_h'] = result2['Data_cSTD_h']
    result2['inf_population_std'] = result2['Data_cSTD_h'] / rh_1
    result2['sim_population_std'] = result2['true_std']
    result2['Data_cSTD'] = result2['inf_population_std']
    result2['Technical_cSTD'] = result2['Technical_cSTD_h'] / rh_1
    result2['Bio_cSTD'] = result2['Bio_cSTD_h'] / rh_1
    return (result2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # response curve un avaraged
    """)
    return


@app.cell
def _(
    color_dict,
    curve_fit,
    np,
    plot_path,
    plt,
    quadrature_model,
    r2_score,
    result2,
    rh,
    sr,
):
    _figg, _ax = plt.subplots(figsize=(8, 4))

    seq_depths = sorted(result2["seq_depth"].unique())

    # Find global max x for the plot range
    _max_x = result2["sim_population_std"].max() * 1.1

    # Plot y=x reference
    sr.xy(color="black", linestyle="--", legend_label="y=x", ax=_ax)
    _results = {}
    for i, depth in enumerate(seq_depths):
        _col_key = list(color_dict.keys())[i]
        subset = result2[result2["seq_depth"] == depth].sort_values(by="sim_population_std")
        _x_data = subset["true_std"]
        _y_data = subset["inf_population_std"]

        # Fit model
        # We constrain T to be positive just in case, though usually automatic
        try:
            _popt, _pcov = curve_fit(quadrature_model, _x_data, _y_data, p0=[_y_data.min()])
            _T_est = _popt[0]
            _results[depth] = _T_est
        except Exception as e:
            print(f"Fit failed for {depth}: {e}")
            _T_est = 0

        # Generate smooth line
        _x_fit = np.linspace(0, _max_x, 200)
        _y_fit = quadrature_model(_x_fit, _T_est)

        # Compute R^2 of the fit
        _r2 = r2_score(_y_data, quadrature_model(_x_data, _T_est))
        print(f"Seq Depth: {depth}, Fitted T: {_T_est:.4f}, R^2: {_r2:.4f}")

        # Plot
        _ax.scatter(
            _x_data * rh,
            _y_data * rh,
            color=color_dict[_col_key],
            s=60,
            alpha=0.6,
        )
        _ax.plot(
            _x_fit * rh,
            _y_fit * rh,
            color=color_dict[_col_key],
            linestyle="-",
            label=f"{depth} (R²={_r2:.2f})",
        )

    _ax.set_xlabel(r"$\sigma_{\text{bio}}$ [h]")
    _ax.set_ylabel(r"$\sigma_{\text{data}}$ [h]")

    title_string = "$\\sqrt{\\sigma_{\\text{bio}}^2 + \\sigma_{\\text{technical}}^2}$"
    _ax.set_title(title_string, fontsize=9)
    _ax.legend(title="UMI per Cell")
    _ax.grid(True, alpha=0.3)

    # save the figure
    _figg.savefig(plot_path + "panel_D.svg")
    _figg

    # plot_path
    return


@app.cell
def _(result2):
    result2["sd_zt"] = (
        result2["seq_depth"].astype(str) + "_" + result2["external_time"].astype(str)
    )
    result2["Data_cSTD"] = result2["inf_population_std"]
    result2["Data_cSTD_h"] = result2["inf_population_std_h"]
    return


@app.cell
def _(np, result2):
    # v2: Technical_cSTD / Bio_cSTD already come from the PRODUCTION model twin
    # (estimate_phase_desynchrony) in pop_result.csv -- do NOT recompute from a kappa=10000
    # floor. Here we only assemble tech_sigma_df for panel D (technical vs external time per
    # depth, averaged over kappas) and the per-row absolute error.
    tech_sigma_df = (
        result2.groupby(['seq_depth', 'external_time'], as_index=False)['Technical_cSTD_h']
        .mean()
    )
    result2['abs_error'] = np.abs(result2['Bio_cSTD'] - result2['true_std'])
    return (tech_sigma_df,)


@app.cell
def _(np, result2, sr):
    # from scritmo.circular import cstd2R, R2cstd

    # v2: pool the per-population sigma_data (radians) per (kappa, seq_depth) in VARIANCE space
    # -- sqrt(mean(sigma^2)) -- to match scritmo's desync_means / sim_populations_v2._aggregate
    # (the quadrature convention: Bio = sqrt(Data^2 - Tech^2)). All 12 populations are equal size
    # (1000 cells) so the group_size weighting in desync_means is moot here. true_std from kappa.
    resp_curve_df = (
        result2.groupby(["kappa", "seq_depth"])
        .agg(
            inf_population_std=("inf_population_std", lambda s: np.sqrt(np.mean(s.values ** 2))),
            AE=("MAE", "mean"),
        )
        .reset_index()
    )
    resp_curve_df["seq_depth"] = resp_curve_df["seq_depth"].astype(int)
    resp_curve_df = resp_curve_df.sort_values("seq_depth", ascending=True)
    resp_curve_df["true_std"] = resp_curve_df["kappa"].apply(
        lambda x: sr.kappa2circular_std(x)
    )
    resp_curve_df["sim_population_std"] = resp_curve_df["true_std"]
    return (resp_curve_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # reponse curve mean
    """)
    return


@app.cell
def _(
    axs,
    color_dict,
    np,
    plt,
    quadrature_model,
    r2_score,
    resp_curve_df,
    rh_1,
    sr,
):
    _ax = axs['C']
    _ax.clear()
    _seq_depths = sorted(resp_curve_df['seq_depth'].unique())
    max_x = resp_curve_df['true_std'].max() * 1.1
    formula_string = '$\\sqrt{\\sigma_{\\text{bio}}^2 + \\sigma_{\\text{technical}}^2}$'
    sr.xy(color='black', linestyle='--', legend_label='y=x', ax=_ax)
    results = {}
    depth_handles = []
    for _i, _depth in enumerate(_seq_depths):
        col_key = list(color_dict.keys())[_i]
        _subset = resp_curve_df[resp_curve_df['seq_depth'] == _depth].sort_values(by='true_std')
        x_data = _subset['true_std']            # sigma_bio (independent variable B), radians
        y_data = _subset['inf_population_std']   # sigma_data (measured), radians
        # sigma_tech is READ FROM THE DATA, not fitted: it is the INTERCEPT of the response
        # curve == sigma_data at the highest kappa (sigma_bio ~ 0), i.e. the technical floor.
        T_est = _subset.loc[_subset['kappa'].idxmax(), 'inf_population_std']
        results[_depth] = T_est
        # parameter-free prediction sqrt(B^2 + T^2) with T fixed; R^2 measures how well the
        # measured sigma_data follows it (the 30k bistable outlier shows up as a lower R^2).
        x_fit = np.linspace(0, max_x, 200)
        y_fit = quadrature_model(x_fit, T_est)
        r2 = r2_score(y_data, quadrature_model(x_data, T_est))
        print(f'Seq Depth: {_depth}, Data T (intercept): {T_est:.4f}, R^2: {r2:.4f}')
        _ax.scatter(x_data * rh_1, y_data * rh_1, color=color_dict[col_key], s=60)
        _ax.plot(x_fit * rh_1, y_fit * rh_1, color=color_dict[col_key], linestyle='-')
        depth_handles.append(plt.Line2D([0], [0], color=color_dict[col_key], lw=2,
                                        label=f'{int(_depth)} ($R^2$={r2:.2f})'))
    _ax.set_xlabel('$\\sigma_{\\text{TrueBio}}$ [h]')
    _ax.set_ylabel('$\\sigma_{\\text{data}}$ [h]')
    line_handle = plt.Line2D([0], [0], color='black', lw=2, label=formula_string)
    line_handle_yx = plt.Line2D([0], [0], color='black', lw=2, label='y=x', linestyle='--')
    _ax.legend(handles=depth_handles + [line_handle, line_handle_yx],
               loc='lower right', fontsize=9, title='Seq. Depth', title_fontsize=9)
    _ax.grid(True, alpha=0.3)
    return


@app.cell
def _(axs, color_dict, sns, tech_sigma_df):
    _ax = axs['D']
    _ax.clear()
    sns.lineplot(data=tech_sigma_df, x='external_time', y='Technical_cSTD_h', hue='seq_depth', palette=color_dict, ax=_ax, legend=False)
    _ax.set_xlabel('True Phase [h]')
    _ax.set_ylabel('$\\sigma_{\\text{technical}}$ [h]')
    return


@app.cell
def _(axs, result2, sns):
    _depth = 3000
    true_std_val = result2.true_std_h.unique()[2]
    mask = (result2['seq_depth'] == _depth) & (result2['true_std_h'] == true_std_val)
    _subset = result2[mask].sort_values(by='sim_population_std')
    _ax = axs['E']
    sns.lineplot(data=_subset, x='external_time', y='inf_population_std_h', label='$\\sigma_{\\text{data}}$', ax=_ax)
    sns.lineplot(data=_subset, x='external_time', y='Technical_cSTD_h', label='$\\sigma_{\\text{technical}}$', ax=_ax)
    sns.lineplot(data=_subset, x='external_time', y='Bio_cSTD_h', label='$\\sigma_{\\text{bio}}$', ax=_ax)
    # dataaa
    _ax.axhline(true_std_val, color='gray', linestyle='--', label='$\\sigma_{\\text{TrueBio}}$')
    # legend in free space above the curves, so that no entry is crossed by a line
    _ax.set_ylim(top=6.4)
    _ax.legend(loc='upper center', ncol=2, frameon=False)
    _ax.set_ylabel('$\\sigma$ [h]')
    _ax.set_xlabel('True Phase [h]')
    _ax.set_title(f'Seq Depth = {_depth}, True ' + '$\\sigma_{{\\text{bio}}}$' + f' = {true_std_val:.2f} h', fontsize=11, fontweight='normal')  # hue="true_std_h",
    # technical
    # true bio
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # panel F: few vs many samples at 4 timepoints (R2.4)

    Single value of sigma_bio over all samples (Eq. 16, subtraction method) minus the true value, for
    4, 8 or 12 samples at 0, 6, 12 and 18 h (1, 2 or 3 samples per timepoint), 500 cells per sample,
    15 clock genes, true sigma_bio about 2.5 h at every timepoint, 10 simulated datasets per box.
    Data: `results/simulations/replicates_4tp/sim_deconv_reps_spt{1,2,3}_shell2.csv`, made by
    `experiments/sim_replicates_4tp/launch_reps.sh`.
    """)
    return


@app.cell
def _(main_path, pd):
    _rep_dir = main_path + "results/simulations/replicates_4tp/"
    _frames = [pd.read_csv(_rep_dir + f"sim_deconv_reps_spt{_k}_shell2.csv") for _k in (1, 2, 3)]
    rep_s2 = pd.concat(_frames, ignore_index=True)
    # Eq. 16 pooled over all samples with the subtraction (twin) method, high sigma_bio level
    rep_s2 = rep_s2[(rep_s2.model == "twin") & (rep_s2.desync == "high")].copy()
    print(rep_s2.groupby(["seq_depth", "n_samples"]).size().unstack())
    return (rep_s2,)


@app.cell
def _(axs, np, plt, rep_s2):
    _ax = axs['F']
    _ax.clear()
    _depths = sorted(rep_s2.seq_depth.unique())
    _nsamp = sorted(rep_s2.n_samples.unique())
    # ordinal blue ramp for the number of samples
    _ramp = dict(zip(_nsamp, ["#86b6ef", "#2a78d6", "#104281"]))
    _rng = np.random.default_rng(0)
    _w = 0.24
    for _k, _d in enumerate(_depths):
        for _i, _n in enumerate(_nsamp):
            _v = rep_s2[(rep_s2.seq_depth == _d) & (rep_s2.n_samples == _n)]["pooled_filled_error_h"]
            _v = _v[np.isfinite(_v)].values
            _x = _k + (_i - 1) * (_w + 0.04)
            _c = _ramp[_n]
            _bp = _ax.boxplot([_v], positions=[_x], widths=_w, showfliers=False, patch_artist=True,
                              boxprops=dict(facecolor=_c, alpha=0.35, edgecolor=_c),
                              medianprops=dict(color=_c, lw=2), whiskerprops=dict(color=_c),
                              capprops=dict(color=_c))
            for _line in _bp["medians"]:
                _line.set_clip_on(False)
            _ax.scatter(_x + _rng.uniform(-_w / 3, _w / 3, len(_v)), _v, s=8, color=_c,
                        alpha=0.8, zorder=3, linewidths=0)
    _ax.axhline(0, color="k", lw=0.8)
    _ax.set_xticks(range(len(_depths)))
    _ax.set_xticklabels([f"{int(_d / 1000)}k" for _d in _depths])
    _ax.set_xlim(-0.6, len(_depths) - 0.4)
    _ax.set_xlabel("UMI per cell")
    _ax.set_ylabel(r"$\sigma_{\text{bio}}$ estimate $-$ truth [h]")
    _truth = rep_s2["pooled_truth_h"].mean()
    _ax.set_title(rf"4 timepoints, true $\sigma_{{\text{{bio}}}}$ = {_truth:.1f} h", fontsize=11)
    _ax.legend(handles=[plt.Line2D([], [], color=_ramp[_n], lw=6, alpha=0.6, label=f"{_n} samples")
                        for _n in _nsamp], fontsize=11, frameon=False, loc="upper right")
    return


@app.cell
def _():
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    def replace_mosaic_cell_with_grid(fig, axs, label, nrows, ncols):
        """
        Replace axs[label] with a grid of (nrows x ncols) subplots.
        Returns the updated axs dict where axs[label] is now a list of axes.
        """
        original_ax = axs[label]
        sspec = original_ax.get_subplotspec()  # Extract subplotspec from the original axes
        fig = original_ax.figure
        original_ax.remove()
        inner = GridSpecFromSubplotSpec(nrows, ncols, subplot_spec=sspec)
        subaxes = []
        for r in range(nrows):
            for c in range(ncols):  # Create new inner grid
                subax = fig.add_subplot(inner[r, c])
                subaxes.append(subax)
        axs[label] = subaxes  # Create new axes and store them in a list
        return axs  # Replace entry in axs dict

    return


@app.cell
def _(axs):
    from scritmo.plot.panels_plot_helpers import update_paper_figure, labels_panels_mosaic

    labels_panels_mosaic(axs)
    return (labels_panels_mosaic,)


@app.cell
def _(axs, fig, labels_panels_mosaic, main_path):
    from scritmo.plot.panels_plot_helpers import save_files
    figurename = 'S_FIGURE_1'
    labels_panels_mosaic(axs)
    save_files(fig, figurename, path=main_path + "plot/FIGURES/")
    # Example Usage:
    # filename = "S_FIGURE_1.pdf"
    # update_paper_figure(fig, filename)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # un-averaged response curve, one panel per seq-depth (POINT A diagnostic)

    Each panel: every population's sigma_data (12 per kappa, coloured by external time) plus the
    per-kappa MEAN (black, == the panel-C point). Shows whether a panel-C outlier is one rogue
    timepoint or the whole kappa lifting.
    """)
    return


@app.cell
def _(np, plot_path, plt, result2, sd_u):
    _fig, _axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    _axes = _axes.ravel()
    _xmax = result2["true_std_h"].max() * 1.1
    _ymax = result2["inf_population_std_h"].max() * 1.05
    _sc = None
    for _k, _depth in enumerate(sd_u):
        _ax2 = _axes[_k]
        _sub = result2[result2["seq_depth"] == _depth]
        # y=x reference
        _ax2.plot([0, _xmax], [0, _xmax], "k--", alpha=0.4, lw=1, label="y=x")
        # per-population points, coloured by external time
        _sc = _ax2.scatter(
            _sub["true_std_h"], _sub["inf_population_std_h"],
            c=_sub["external_time"], cmap="twilight", s=45, alpha=0.8,
            edgecolors="none", vmin=0, vmax=24, zorder=3,
        )
        # per-kappa mean (== panel-C averaged point) + RMS / variance-pool overlay
        _m = _sub.groupby("true_std_h")["inf_population_std_h"].agg(
            mean="mean", rms=lambda s: np.sqrt(np.mean(s.values ** 2))
        ).reset_index().sort_values("true_std_h")
        _ax2.plot(_m["true_std_h"], _m["mean"], "-o", color="black", lw=2,
                  ms=6, zorder=4, label="mean (panel C)")
        _ax2.plot(_m["true_std_h"], _m["rms"], ":s", color="crimson", lw=1.5,
                  ms=5, zorder=4, label=r"$\sqrt{\langle\sigma^2\rangle}$ (scritmo pool)")
        _ax2.set_title(f"{int(_depth)} UMI/cell", fontsize=12)
        _ax2.set_xlabel(r"$\sigma_{\text{TrueBio}}$ [h]")
        _ax2.set_ylabel(r"$\sigma_{\text{data}}$ [h]")
        _ax2.set_xlim(0, _xmax)
        _ax2.set_ylim(0, _ymax)
        _ax2.grid(True, alpha=0.3)
        if _k == 0:
            _ax2.legend(fontsize=9, loc="upper left")
    _cb = _fig.colorbar(_sc, ax=_axes, shrink=0.6, pad=0.01)
    _cb.set_label("external time [h]")
    _fig.savefig(plot_path + "panel_E_unaveraged_2x2.svg")
    _fig
    return


if __name__ == "__main__":
    app.run()
