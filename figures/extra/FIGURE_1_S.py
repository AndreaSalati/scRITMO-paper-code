import marimo

__generated_with = "0.23.8"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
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
    return cr, np, pd, plt, sns, sr, w


@app.cell
def _(plt):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as main_path

    plot_path = main_path + "plot/sim/"
    plot_path_intro = main_path + "plot/intro/"


    # Reset title weight to normal
    plt.rcParams["axes.titleweight"] = "normal"

    # If the axis labels (x and y) are also bold, use this:
    plt.rcParams["axes.labelweight"] = "normal"
    return (main_path,)


@app.cell
def _(plt):
    layout = [['A'] * 2 + ['B'] * 2 + ['C'] * 2, ['D'] * 2 + ['E'] * 4, ['F'] * 3 + ['G'] * 3]
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 15), constrained_layout=True)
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
def _(main_path, np, pd, rh_1, sr, w):
    # df_plot = simulations.results_to_df(
    #     simulations.get_simulation_results_seq_depths(
    #         seq_depths=[3000, 10000, 30000, 100000],
    #         genes_parameters=df_clock,
    #         n_epochs=200,
    #         n_theta=100,
    #     )
    # )
    df_plot = pd.read_csv(main_path + "results/simulations/FIGURE_1/sim_seq_depths.csv")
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
def _(axs, color_dict, df_plot, fig, sns):
    _ax = axs['B']
    _ax.clear()
    sns.lineplot(data=df_plot, x='true_phase_binned', y='posterior_std', hue='seq_depth', legend=True, palette=color_dict, ax=_ax)
    _ax.set_ylim(bottom=0)
    _ax.set_xticks([0, 6, 12, 18, 24])
    _ax.set_xlabel('True Phase [h]')
    _ax.set_ylabel('Posterior cSTD [h]')
    _ax.axvline(x=21, color='k', linestyle='--', alpha=0.5, label='attractor')
    _ax.legend(title='Seq. Depth', loc='upper left', borderaxespad=0.0, fontsize=10)
    # Place the legend outside the plot, anchored to the right
    fig  # bbox_to_anchor=(1.05, 1),
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # mode VS mean
    """)
    return


@app.cell
def _(axs, color_dict, df_plot, plt, sd_u, sns):
    _ax = axs['C']
    _ax.clear()
    sns.lineplot(data=df_plot, x='true_phase_binned', y='cad_mean', hue='seq_depth', palette=color_dict, legend=False, errorbar=None, ax=_ax)
    sns.lineplot(data=df_plot, x='true_phase_binned', y='cad_mode', hue='seq_depth', palette=color_dict, legend=False, errorbar=None, linestyle='dotted', ax=_ax)
    _ax.set_xlabel('True Phase [h]')
    _ax.set_ylabel('MAE [h]')
    color_handles = [plt.Line2D([0], [0], color=color_dict[sd], lw=2, label=f'Seq Depth: {sd}') for sd in sd_u]
    line_handles = [plt.Line2D([0], [0], color='black', lw=2, label='Mean', linestyle='-'), plt.Line2D([0], [0], color='black', lw=2, label='Mode', linestyle='dotted')]
    handles = line_handles
    _ax.axvline(x=21.0, color='k', linestyle='--', alpha=0.5, label='attractors')
    # Create custom legend handles for seq_depth (colors)
    # Create custom legend handles for line types (mean vs mode)
    # Combine both handles
    _ax.legend(handles=handles, title='Legend')
    return


@app.cell
def _(main_path, np, pd):
    _seq_depths = np.logspace(3, 5, 15, dtype=int)
    result_path = main_path + "results/simulations/FIGURE_1/sim_seq_depths_long.csv"
    # df_long = simulations.results_to_df(
    #     simulations.get_simulation_results_seq_depths(
    #         seq_depths=seq_depths, genes_parameters=df_clock
    #     )
    # )
    # df_long.to_csv(result_path)
    df_long = pd.read_csv(result_path)
    return (df_long,)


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
def _(axs, cr, fig, main_path, sns):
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
    _ax.set_title('Mean Expression (log10)', fontsize=10)
    # ax.set_ylabel("log10(mean)", rotation=0, ha="left", va="bottom")
    # ax.yaxis.set_label_coords(0.0, 1.02)
    # ax.set_title("log10 Mean Expression")
    fig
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
    # long MAE vs SD
    """)
    return


@app.cell
def _(axs, df_long, np, sns):
    _ax = axs['D']
    _ax.clear()
    sns.lineplot(data=df_long, x='seq_depth', y='cad', estimator=np.median, ax=_ax)
    _ax.set_ylabel('MAE [h]')
    _ax.set_xlabel('Sequencing Depth')
    _ax.set_xscale('log')  # marker="o",  # color="b",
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
def _(main_path, np, pd, rh_1, sr):
    result_path_2 = main_path + "results/simulations/"
    n_epochs = 0
    result2 = pd.read_csv(result_path_2 + 'response_curve/' + f'pop_result_{n_epochs}epochs_12tmp.csv')
    result2['external_time'] = np.round(result2['external_time']).astype(int)
    result2['true_std'] = result2['kappa'].apply(lambda x: sr.kappa2circular_std(x))
    result2['true_std_h'] = result2['true_std'] * rh_1
    return (result2,)


@app.cell
def _():
    # ax = axs["F"]
    # ax.clear()
    # seq_depths = sorted(result2["seq_depth"].unique())

    # # Find global max x for the plot range
    # max_x = result2["sim_population_std"].max() * 1.1

    # # Plot y=x reference
    # sr.xy(color="black", linestyle="--", legend_label="y=x", ax=ax)
    # results = {}
    # for i, depth in enumerate(seq_depths):
    #     col_key = list(color_dict.keys())[i]
    #     subset = result2[result2["seq_depth"] == depth].sort_values(by="sim_population_std")
    #     x_data = subset["true_std"]
    #     y_data = subset["inf_population_std"]

    #     # Fit model
    #     # We constrain T to be positive just in case, though usually automatic
    #     try:
    #         popt, pcov = curve_fit(quadrature_model, x_data, y_data, p0=[y_data.min()])
    #         T_est = popt[0]
    #         results[depth] = T_est
    #     except Exception as e:
    #         print(f"Fit failed for {depth}: {e}")
    #         T_est = 0

    #     # Generate smooth line
    #     x_fit = np.linspace(0, max_x, 200)
    #     y_fit = quadrature_model(x_fit, T_est)

    #     # Compute R^2 of the fit
    #     r2 = r2_score(y_data, quadrature_model(x_data, T_est))
    #     print(f"Seq Depth: {depth}, Fitted T: {T_est:.4f}, R^2: {r2:.4f}")

    #     # Plot
    #     ax.scatter(
    #         x_data * rh,
    #         y_data * rh,
    #         color=color_dict[col_key],
    #         s=60,
    #         # label=f"{depth}",
    #         alpha=0.6,
    #     )
    #     ax.plot(x_fit * rh, y_fit * rh, color=color_dict[col_key], linestyle="-")

    # ax.set_xlabel(r"$\sigma_{\text{bio}}$ [h]")
    # ax.set_ylabel(r"$\sigma_{\text{data}}$ [h]")

    # title_string = "$\\sqrt{\\sigma_{\\text{bio}}^2 + \\sigma_{\\text{technical}}^2}$"
    # ax.set_title(title_string, fontsize=9)
    # ax.legend(title="UMI per Cell")
    # ax.grid(True, alpha=0.3)

    # # print("Fitted T (Intercept) values:")
    # # for d, t in results.items():
    # #     print(f"Depth {d}: T = {t:.4f}")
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
def _(np, result2, rh_1):
    # here I extract the technical std from the kappa=10000 case
    # than I map it to all the other cases, making sure to keep
    # the external time and seq depth
    is_technical = result2['kappa'] == 10000
    tech_sigma_df = result2[is_technical][['sd_zt', 'seq_depth', 'external_time', 'inf_population_std']].drop_duplicates()
    tech_sigma_df['Technical_cSTD_h'] = tech_sigma_df['inf_population_std'] * rh_1
    tech_sigma_dict = dict(zip(tech_sigma_df['sd_zt'], tech_sigma_df['inf_population_std']))
    result2['Technical_cSTD'] = result2['sd_zt'].map(tech_sigma_dict)
    result2['Technical_cSTD_h'] = result2['Technical_cSTD'] * rh_1
    result2['Bio_cSTD'] = np.sqrt(result2['Data_cSTD'] ** 2 - result2['Technical_cSTD'] ** 2)
    result2['Bio_cSTD_h'] = result2['Bio_cSTD'] * rh_1
    # add the true desync converting kappa to cstd
    # # finally bio_std_hat
    result2['abs_error'] = np.abs(result2['Bio_cSTD'] - result2['true_std'])
    return (tech_sigma_df,)


@app.cell
def _(result2, sr):
    # from scritmo.circular import cstd2R, R2cstd

    # HERE TAKE NORMAL MEAN ONLY BECAUSE THE NUMBER OF POPULATIONS IS THE SAME FOR EACH GROUP
    resp_curve_df = (
        result2.groupby(["kappa", "seq_depth"])[["inf_R", "sim_R", "AE"]]
        .mean()
        .reset_index()
    )

    # convert back to cstd
    resp_curve_df["sim_population_std"] = sr.R2cstd(resp_curve_df["sim_R"])
    resp_curve_df["inf_population_std"] = sr.R2cstd(resp_curve_df["inf_R"])

    resp_curve_df["seq_depth"] = resp_curve_df["seq_depth"].astype(int)
    resp_curve_df = resp_curve_df.sort_values("seq_depth", ascending=True)
    resp_curve_df["true_std"] = resp_curve_df["kappa"].apply(
        lambda x: sr.kappa2circular_std(x)
    )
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
    curve_fit,
    fig,
    np,
    plt,
    quadrature_model,
    r2_score,
    resp_curve_df,
    rh_1,
    sr,
):
    _ax = axs['E']
    _ax.clear()
    _seq_depths = sorted(resp_curve_df['seq_depth'].unique())
    max_x = resp_curve_df['true_std'].max() * 1.1
    formula_string = '$\\sqrt{\\sigma_{\\text{bio}}^2 + \\sigma_{\\text{technical}}^2}$'
    sr.xy(color='black', linestyle='--', legend_label='y=x', ax=_ax)
    results = {}
    for _i, _depth in enumerate(_seq_depths):
        col_key = list(color_dict.keys())[_i]
        _subset = resp_curve_df[resp_curve_df['seq_depth'] == _depth].sort_values(by='true_std')
        x_data = _subset['true_std']
        y_data = _subset['inf_population_std']
        try:
            popt, pcov = curve_fit(quadrature_model, x_data, y_data, p0=[y_data.min()])
            T_est = popt[0]
            results[_depth] = T_est
        except Exception as e:
            print(f'Fit failed for {_depth}: {e}')
            T_est = 0
        x_fit = np.linspace(0, max_x, 200)
        y_fit = quadrature_model(x_fit, T_est)
        r2 = r2_score(y_data, quadrature_model(x_data, T_est))
        print(f'Seq Depth: {_depth}, Fitted T: {T_est:.4f}, R^2: {r2:.4f}')
        _ax.scatter(x_data * rh_1, y_data * rh_1, color=color_dict[col_key], s=60)
        _ax.plot(x_fit * rh_1, y_fit * rh_1, color=color_dict[col_key], linestyle='-')
    _ax.set_xlabel('$\\sigma_{\\text{TrueBio}}$ [h]')
    _ax.set_ylabel('$\\sigma_{\\text{data}}$ [h]')
    line_handle = plt.Line2D([0], [0], color='black', lw=2, label=formula_string)
    _ax.legend(handles=[line_handle], loc='lower right')
    line_handle_yx = plt.Line2D([0], [0], color='black', lw=2, label='y=x', linestyle='--')
    _ax.legend(handles=[line_handle, line_handle_yx], loc='lower right')
    _ax.grid(True, alpha=0.3)
    fig
    return


@app.cell
def _(axs, color_dict, sns, tech_sigma_df):
    _ax = axs['F']
    _ax.clear()
    sns.lineplot(data=tech_sigma_df, x='external_time', y='Technical_cSTD_h', hue='seq_depth', palette=color_dict, ax=_ax, legend=False)
    _ax.set_xlabel('True Phase [h]')
    _ax.set_ylabel('$\\sigma_{\\text{technical}}$ [h]')
    return


@app.cell
def _(axs, fig, result2, sns):
    _depth = 3000
    true_std_val = result2.true_std_h.unique()[2]
    mask = (result2['seq_depth'] == _depth) & (result2['true_std_h'] == true_std_val)
    _subset = result2[mask].sort_values(by='sim_population_std')
    _ax = axs['G']
    _ax.clear()
    sns.lineplot(data=_subset, x='external_time', y='inf_population_std_h', label='$\\sigma_{\\text{data}}$', ax=_ax)
    sns.lineplot(data=_subset, x='external_time', y='Technical_cSTD_h', label='$\\sigma_{\\text{technical}}$', ax=_ax)
    sns.lineplot(data=_subset, x='external_time', y='Bio_cSTD_h', label='$\\sigma_{\\text{bio}}$', ax=_ax)
    # dataaa
    _ax.axhline(true_std_val, color='gray', linestyle='--', label='$\\sigma_{\\text{TrueBio}}$')
    _ax.legend()
    _ax.set_ylabel('$\\sigma$ [h]')
    _ax.set_xlabel('True Phase [h]')
    _ax.set_title(f'Seq Depth = {_depth}, True ' + '$\\sigma_{{\\text{bio}}}$' + f' = {true_std_val:.2f} h', fontsize=9, fontweight='normal')  # hue="true_std_h",
    # technical
    # true bio
    fig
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
def _(axs, fig):
    from scritmo.plot.panels_plot_helpers import update_paper_figure, labels_panels_mosaic

    labels_panels_mosaic(axs)
    fig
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


if __name__ == "__main__":
    app.run()
