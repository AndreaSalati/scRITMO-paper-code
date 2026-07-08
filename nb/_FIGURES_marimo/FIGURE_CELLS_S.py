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
    import torch
    from scritmo import w, rh, ccg
    from matplotlib import pyplot as plt
    import seaborn as sns
    import pandas as pd
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # %reload_ext autoreload
    import scritmo as sr

    return ccg, np, pd, plt, rh, sc, sns, sr


@app.cell
def _(sc):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as main_path
    _path = main_path + f'/data/tmp_3t3//'
    data_path = _path + 'circadian_yfp.h5ad'
    path_lists = main_path + '/data/fourier_coeffs/'
    par_path = main_path + 'data/params_g/'
    adata = sc.read_h5ad(data_path)
    # Load the data
    adata = adata[:, ~adata.var_names.duplicated()]
    counts = adata.obs.s_counts

    # ===== result-variant switch (which inference run to load) =====
    # KILL_AMPS=False (standard) keeps template amplitudes; True -> old kill_amps run.
    # (smFISH / 3T3 / immune are always soft k_beta=2; only the kill_amps variant differs.)
    KILL_AMPS = False
    RUN_SUFFIX = "" if KILL_AMPS else "_nokillamps"
    return RUN_SUFFIX, adata, counts, main_path


@app.cell
def _(adata, np):
    from sklearn.metrics import r2_score
    from sklearn.linear_model import LinearRegression

    reverb_p = adata.obs.Nr1d1_fluo.values
    reverb_log_p = np.log1p(reverb_p)
    # rna
    reverb = adata[:, "Nr1d1"].X.toarray().squeeze()
    reverb_log = np.log1p(reverb)
    reverb_norm = adata[:, "Nr1d1"].layers["s_norm"].toarray().squeeze()
    reverb_norm_log = np.log1p(reverb_norm * 1e4)
    return reverb, reverb_log_p, reverb_norm, reverb_norm_log


@app.cell
def _(RUN_SUFFIX, main_path):
    _result_path = main_path + 'results/unsync_cells/3T3/'
    import pickle
    with open(_result_path + f'cmodel{RUN_SUFFIX}.pkl', 'rb') as _f:
        _cmodel = pickle.load(_f)
    params_g_inf = _cmodel.get_parameter_dataframe()
    post_mean_c = _cmodel.post_mean_c
    post_std_c = _cmodel.post_std_c
    post_mode_c = _cmodel.post_mode_c
    return params_g_inf, pickle, post_mode_c, post_std_c


@app.cell
def _(plt):
    layout = [['A'] * 3 + ['B'] * 3, ['C'] * 2 + ['D'] * 2 + ['E'] * 2]
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 10), constrained_layout=True, per_subplot_kw={'D': {'projection': 'polar'}})
    for i, (key, _ax) in enumerate(sorted(axs.items())):
        label = key
        _ax.text(-0.05, 1.05, label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')
    return axs, fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # FLASH
    """)
    return


@app.cell
def _(adata, counts, np):
    fluo_df = adata.obs[["Nr1d1_fluo", "H2b_fluo"]]
    fluo_df["Nr1d1_fluo_log"] = np.log1p(fluo_df["Nr1d1_fluo"])
    fluo_df["H2b_fluo_log"] = np.log1p(fluo_df["H2b_fluo"])
    fluo_df = fluo_df[fluo_df["Nr1d1_fluo_log"].notna() & fluo_df["H2b_fluo_log"].notna()]
    fluo_df["Nr1d1_fluo_norm"] = fluo_df["Nr1d1_fluo"] / counts
    fluo_df["H2b_fluo_norm"] = fluo_df["H2b_fluo"] / counts
    fluo_df["Nr1d1_fluo_norm_log"] = np.log1p(fluo_df["Nr1d1_fluo_norm"])
    fluo_df["H2b_fluo_norm_log"] = np.log1p(fluo_df["H2b_fluo_norm"])
    return (fluo_df,)


@app.cell
def _(adata, counts, fluo_df, np, reverb, reverb_norm, reverb_norm_log):
    df_reverb = fluo_df.loc[:, fluo_df.columns.str.startswith("Nr1d1")]
    df_reverb.columns = df_reverb.columns.str.replace("Nr1d1_", "", regex=False)
    df_reverb["rna"] = reverb
    df_reverb["rna_log"] = np.log1p(reverb)
    df_reverb["rna_norm"] = reverb_norm
    df_reverb["rna_norm_log"] = reverb_norm_log
    df_reverb["s_counts"] = counts
    df_reverb["u_counts"] = adata.obs.u_counts
    return


@app.cell
def _(adata, fluo_df, np, params_g_inf, post_mode_c, sc, sr):
    adata_2 = sc.AnnData(X=fluo_df)
    adata_2.var_names

    p_fit = sr.glm_gene_fit(
        adata_2,
        phases=post_mode_c,
        genes=["Nr1d1_fluo_log"],
        layer=None,
        n_jobs=1,
        noise_model="gaussian",
    )


    rna_log_fit = sr.glm_gene_fit(
        adata,
        phases=post_mode_c,
        genes=params_g_inf.index,
        layer="s_log",
        n_jobs=1,
        noise_model="gaussian",
    )

    rna_log_fit_YFP = sr.glm_gene_fit(
        adata,
        phases=post_mode_c,
        genes=["ENSMUS_YFP"],
        layer="s_log",
        n_jobs=1,
        noise_model="gaussian",
    )

    phi_x = np.linspace(0, 2 * np.pi, 100)
    y_p_log = p_fit.predict(phi=phi_x).squeeze()

    y_rna_log = sr.Beta(rna_log_fit_YFP.loc[["ENSMUS_YFP"]]).predict(phi=phi_x)[:, 0]
    return phi_x, y_p_log, y_rna_log


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # seq. dpth
    """)
    return


@app.cell
def _(adata, axs, ccg, fig, sns):
    _ax = axs['A']
    _ax.clear()
    df_counts = adata[:, ccg].to_df()
    sns.boxplot(data=df_counts, ax=_ax, showfliers=False)
    _ax.set_xlabel('Gene')
    _ax.set_ylabel('Reads count')
    _ax.set_yscale('log')
    _ax.tick_params(axis='x', rotation=45)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # teh YFP rna vs PROT
    """)
    return


@app.cell
def _(
    adata,
    axs,
    fig,
    np,
    phi_x,
    post_mode_c,
    reverb_log_p,
    rh,
    sns,
    y_p_log,
    y_rna_log,
):
    rna_fluo_rna = adata[:, 'ENSMUS_YFP'].layers['s_log'].toarray()
    rna_fluo_rna = np.array(rna_fluo_rna).squeeze()
    _ax = axs['B']
    _ax.clear()
    ax2 = _ax.twinx()
    # Create twin axis for second y-axis
    sns.lineplot(x=post_mode_c * rh, y=rna_fluo_rna, ax=_ax, linewidth=0, errorbar='ci', color='blue')
    _ax.plot(phi_x * rh, y_rna_log, color='blue', linestyle='--', label='YFP mRNA')
    # Plot on primary axis (RNA) - Only shaded CI
    _ax.set_ylabel('Log normalized (mRNA) expression', color='blue')
    _ax.tick_params(axis='y', labelcolor='blue')
    sns.lineplot(x=post_mode_c * rh, y=reverb_log_p, ax=ax2, linewidth=0, errorbar='ci', color='red')
    ax2.set_ylabel('Protein Log fluorescence', color='red')
    ax2.tick_params(axis='y', labelcolor='red')  # Removes the central line
    ax2.plot(phi_x * rh, y_p_log, color='red', linestyle='--', label='YFP fluorescence')  # Keeps the shaded area
    _ax.set_xlabel('Inferred Phase [h]')
    _ax.legend(loc='upper left')  # label="RNA",
    ax2.legend(loc='upper right')
    # Plot on secondary axis (Protein) - Only shaded CI
    fig  # Removes the central line  # Keeps the shaded area  # label="Protein",
    return


@app.cell
def _(plt, post_mode_c, post_std_c, rh, sns):
    sns.lineplot(x=post_mode_c * rh, y=post_std_c * rh)
    plt.show()

    sns.kdeplot(post_std_c * rh)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # FISH STARTS
    """)
    return


@app.cell
def _(RUN_SUFFIX, main_path, np, pd, sc):
    _path = main_path + 'data/smFISH/'
    _result_path = main_path + 'results/smFISH'
    adata_1 = sc.read_h5ad(_path + 'smFISH.h5ad')
    adata_1.obs['celltype'] = 'smFISH'
    use_only_day1 = False
    exlude_first_timepoint = True
    if use_only_day1:
        adata_1 = adata_1[adata_1.obs['day'] == 1, :]
    if exlude_first_timepoint:
        adata_1 = adata_1[adata_1.obs.ZT > 6, :]
    adata_1.layers['area_corr'] = adata_1.X.copy() / adata_1.obs.Area.values[:, None]
    cc = adata_1.layers['area_corr'][adata_1.layers['area_corr'] > 0].min()
    adata_1.layers['log_area_corr'] = np.log(adata_1.layers['area_corr'].copy() + cc)
    adata_1.layers['is_zero'] = adata_1.X == 0
    adata_1.obs['ccounts'] = adata_1.X.sum(axis=1)
    res_df = pd.read_csv(_result_path + f'/smFISH_results2{RUN_SUFFIX}.csv')
    return adata_1, res_df


@app.cell
def _(RUN_SUFFIX, main_path, pickle):
    fish_res = main_path + 'results/smFISH/'
    with open(fish_res + f'smFISH_cmodel{RUN_SUFFIX}.pkl', 'rb') as _f:
        _cmodel = pickle.load(_f)
    params_g_inf_1 = _cmodel.get_parameter_dataframe()
    return (params_g_inf_1,)


@app.cell
def _(axs, params_g_inf_1):
    _ax = axs['D']
    _ax.clear()
    params_g_inf_1.plot_circular(ax=_ax)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Boxplot
    """)
    return


@app.cell
def _(adata_1, axs, fig, sns):
    _ax = axs['C']
    _ax.clear()
    data_df = adata_1.to_df()
    data_long = data_df.melt(var_name='gene', value_name='expression')
    data_long
    sns.boxplot(x='gene', y='expression', data=data_long, ax=_ax, showfliers=False, color='#E6A15C')
    _ax.set_xlabel('')
    _ax.set_ylabel('SABERFISH RNA spots count')
    fig
    return


@app.cell
def _(res_df, rh):
    res_df["post_std_h"] = res_df["post_std_c"] * rh
    return


@app.cell
def _(axs, res_df, sns):
    _ax = axs['E']
    _ax.clear()
    sns.boxplot(data=res_df, x='ext_time_hours', y='post_std_h', showfliers=False, ax=_ax, native_scale=True, label='Data', color='lightblue')
    _ax.set_xlabel('Time Post-Dex [h]')
    _ax.set_ylabel('Posterior cSTD')  # boxprops=boxprops,
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # first and second day
    """)
    return


@app.cell
def _(res_df, sr):
    res_df["first_day"] = res_df.ext_time_hours < 30

    sr.plot_annotated_comparison(
        data=res_df,
        x="first_day",
        y="post_std_h",
        hue="first_day",
        plot_type="box",
    )
    return


@app.cell
def _(adata_1):
    adata_1
    return


@app.cell
def _(adata_1, params_g_inf_1, res_df, sr):
    mask = res_df.ext_time_hours < 30
    sr.glm_gene_fit(adata_1[mask], phases=res_df[mask].pred_phase, genes=params_g_inf_1.index, layer=None)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # save
    """)
    return


@app.cell
def _(axs, fig, main_path):
    from scritmo.plot.panels_plot_helpers import update_paper_figure, labels_panels_mosaic

    figurename = "S_FIGURE_CELLS"
    labels_panels_mosaic(axs)

    fig.savefig(f"{main_path}plot/FIGURES/{figurename}.pdf")
    fig.savefig(f"{main_path}plot/FIGURES/{figurename}.svg")

    filename = figurename + ".pdf"
    # update_paper_figure(fig, filename)  # (pushes to paper repo; uncomment to publish)

    fig
    return


if __name__ == "__main__":
    app.run()
