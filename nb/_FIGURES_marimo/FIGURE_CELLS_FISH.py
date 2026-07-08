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


    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # magic command not supported in marimo; please file an issue to add support
    # %reload_ext autoreload

    # Reset title weight to normal
    plt.rcParams["axes.titleweight"] = "normal"

    # If the axis labels (x and y) are also bold, use this:
    plt.rcParams["axes.labelweight"] = "normal"
    return np, pd, plt, rh, sc, sns, sr, torch, w


@app.cell
def _(sc):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as main_path

    _path = main_path + f'/data/tmp_3t3/'
    # path = main_path + f"/data/tmp_3t3/"
    data_path = _path + 'circadian_yfp.h5ad'
    path_lists = main_path + '/data/fourier_coeffs/'
    par_path = main_path + 'data/params_g/'
    adata = sc.read_h5ad(data_path)
    # Load the data
    adata = adata[:, ~adata.var_names.duplicated()]
    counts = adata.obs.s_counts
    return adata, counts, par_path


@app.cell
def _(counts):
    counts.median()
    return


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
    return (
        LinearRegression,
        r2_score,
        reverb,
        reverb_log_p,
        reverb_norm,
        reverb_norm_log,
    )


@app.cell
def _(torch):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    result_path = _main_path + "results/unsync_cells/3T3/"

    import pickle
    import sys
    import types
    import scritmo.ml.context_model as cm
    import functools


    # The cmodel.pkl was saved when this package was named `context_repo`; the
    # class is pickled as `context_repo.context_model.ContextModel`. The package
    # has since been renamed to `scritmo`, so we shim the old import path to the
    # new location. NB: pickle does `__import__("context_repo.context_model")`,
    # which forces Python to import the *parent* package first -- so we must
    # register a stand-in `context_repo` module too, otherwise unpickling raises
    # `ModuleNotFoundError: No module named 'context_repo'`.
    sys.modules.setdefault("context_repo", types.ModuleType("context_repo"))
    sys.modules["context_repo.context_model"] = cm

    # Force all torch tensors to load on CPU
    _original_torch_load = torch.load
    torch.load = functools.partial(_original_torch_load, map_location=torch.device("cpu"))


    with open(result_path + "cmodel.pkl", "rb") as f:
        cmodel = pickle.load(f)

    params_g_inf = cmodel.get_parameter_dataframe()
    post_mean_c = cmodel.post_mean_c
    post_std_c = cmodel.post_std_c
    post_mode_c = cmodel.post_mode_c
    return cmodel, params_g_inf, post_mode_c


@app.cell
def _(plt):
    layout = [['A', 'B', ''], ['C', 'E', 'E'], ['D', 'E', 'E'], ['F', 'G', 'H']]
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 15), constrained_layout=True, per_subplot_kw={'B': {'projection': 'polar'}, 'E': {'projection': 'polar'}})
    for i, (key, _ax) in enumerate(sorted(axs.items())):
        label = key
        _ax.text(-0.05, 1.05, label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')
    return axs, fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # fluo and RNA correlation
    """)
    return


@app.cell
def _(LinearRegression, axs, np, r2_score, reverb_log_p, reverb_norm_log):
    _ax = axs['A']
    _ax.clear()  # Clear the axis to remove the label for plotting
    # Replot with R2 calculation
    x = reverb_norm_log
    mask = x > 2.5
    x = x[mask]
    y = reverb_log_p[mask]
    _ax.scatter(x, y, s=1)
    reg = LinearRegression()
    reg.fit(x.reshape(-1, 1), y)
    _y_pred = reg.predict(x.reshape(-1, 1))
    # Linear regression
    r2 = r2_score(y, _y_pred)
    correlation = np.corrcoef(x, y)[0, 1]
    print(f'R^2: {r2:.2f}, Correlation: {correlation:.2f}')
    _ax.plot(np.sort(x), reg.predict(np.sort(x).reshape(-1, 1)), color='red', label='$R^2$' + f'={r2:.2f}')
    _ax.legend()
    _ax.set_xlabel('$Nr1d1$ mRNA expression (log normalized)')
    _ax.set_ylabel('Nr1d1-Venus total intensity (log)')
    # Plot fitted line
    # ax.set_title("Nr1d1: mRNA vs Fluorescence")
    # fig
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
def _(adata, torch):
    n_theta = 24
    prior_knowledge = True
    remove_0_cells = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    idx_cells = adata.obs.index
    Nc = adata.n_obs
    return (n_theta,)


@app.cell
def _(adata, np):
    adata.layers["log1p"] = np.log1p(adata.X)
    return


@app.cell
def _(adata, np, par_path, sr):
    params_g = sr.Beta(par_path + "ccg_zhang_context.csv")
    # remove mt- genes
    params_g = params_g[~params_g.index.str.startswith("mt-")]
    genes = np.intersect1d(adata.var_names, params_g.index)

    params_g = params_g.loc[genes]
    cadata = adata[:, genes].copy()
    # violin plots for the expression of genes
    return cadata, params_g


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # gene overview
    """)
    return


@app.cell
def _():
    # ax = axs["B"]
    # sc.pl.violin(cadata, keys=genes, rotation=90, size=1, log=True, ax=ax)
    return


@app.cell
def _(cadata, np):
    ccounts = np.array(cadata.layers["spliced"].sum(1)).squeeze()
    return


@app.cell
def _(adata):
    read_counts = adata.X.sum(1).squeeze()
    counts_1 = read_counts
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # gene polar plot
    """)
    return


@app.cell
def _():
    from scritmo.beta import plot_beta_shift

    # ax = axs["B"]
    # ax.clear()

    # # plot_beta_shift(
    # #     params_g_inf,
    # #     params_g,
    # #     ax=ax,
    # #     labels=[
    # #         "3T3",
    # #         "Zhang et al. Reference",
    # #     ],
    # #     title="",
    # #     fontsize=9,
    # # )

    # params_g_inf.plot_circular(ax=ax, adjust_polar=True)
    # fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # phase histo
    """)
    return


@app.cell
def _(axs, post_mode_c, sr):
    _ax = axs['B']
    sr.polar_plot(ax=_ax)
    sr.hist(post_mode_c, bins=24, ax=_ax)
    return


@app.cell
def _(cmodel, n_theta, np, rh):
    phi_range = np.linspace(0, 2 * np.pi, n_theta + 1)[:-1]
    phi_h = phi_range * rh
    disp = np.exp(cmodel.log_disp.detach().cpu().numpy())
    disp
    return


@app.cell
def _(adata):
    adata.layers["s_norm1"] = adata.X / adata.X.sum(1, keepdims=True)
    return


@app.cell
def _(adata, fluo_df, params_g_inf, post_mode_c, sc, sr):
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

    rna_log_fit_u = sr.glm_gene_fit(
        adata,
        phases=post_mode_c,
        genes=params_g_inf.index,
        layer="u_log",
        n_jobs=1,
        noise_model="gaussian",
    )
    return adata_2, p_fit, rna_log_fit, rna_log_fit_u


@app.cell
def _(np, p_fit, rh, rna_log_fit, rna_log_fit_u):
    phi_x = np.linspace(0, 2 * np.pi, 100)
    y_p_fit = p_fit.predict(phi_x)

    phase_protein = p_fit["phase"]
    phase_rna = rna_log_fit.loc["Nr1d1", "phase"]
    phase_rna_u = rna_log_fit_u.loc["Nr1d1", "phase"]

    print(f"phase Protein {phase_protein * rh} ")
    print(f"phase RNA (spliced) {phase_rna * rh}")
    print(f"phase RNA (unspliced) {phase_rna_u * rh}")
    return phi_x, y_p_fit


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # RNA vs PHASE
    """)
    return


@app.cell
def _():
    G = "Nr1d1"
    return (G,)


@app.cell
def _():
    # ax = axs["D"]
    # ax.clear()
    # s = 10
    # r2_val_rna = rna_log_fit.loc[G, "r2"]

    # sr.plot_circadian_data_and_fit(
    #     adata, post_mode_c, g=G, layer="s_log", params_g=rna_log_fit, exp=False, ax=ax, s=s
    # )
    # ax.set_title(f"{G} RNA r2={r2_val_rna:.2f}")
    # # plt.axvline(x=phase_rna * rh, color="black", linestyle="--", label="mRNA phase")

    # ax.set_xlabel("Inferred phase [h]")
    # ax.set_ylabel("log normalized counts")
    return


@app.cell
def _(G, adata, axs, params_g, phi_x, post_mode_c, rh, rna_log_fit):
    _ax = axs['C']
    _ax.clear()
    s = 10
    r2_val_rna = rna_log_fit.loc[G, 'r2']
    y_val = adata[:, G].layers['s_log'].toarray().squeeze()
    x_val = (post_mode_c * rh,)
    G_index = params_g.index.get_loc(G)
    _ax.scatter(x_val, y_val, s=s, rasterized=True, alpha=0.7)
    _y_pred = rna_log_fit.predict(phi_x)[:, G_index]
    _ax.plot(phi_x * rh, _y_pred, color='red', label=f'Fit, ' + f'$R^2$={r2_val_rna:.2f}')
    _ax.set_title(f'{G} RNA')
    _ax.set_xlabel('Inferred phase [h]')
    _ax.set_ylabel('Log normalized mRNA expression')
    _ax.legend()  # label=f"data",
    return (s,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PROTEIN vs PHASE
    """)
    return


@app.cell
def _(G, adata_2, axs, p_fit, phi_x, post_mode_c, rh, s, y_p_fit):
    _ax = axs['D']
    _ax.clear()
    r2_val_protein = p_fit.loc[f'{G}_fluo_log', 'r2']
    _ax.scatter(post_mode_c * rh, adata_2[:, f'{G}_fluo_log'].X, s=s, rasterized=True, alpha=0.7)
    _ax.plot(phi_x * rh, y_p_fit, color='red', label='Fit $R^2$' + f'={r2_val_protein:.2f}')
    _ax.set_title('Nr1d1-Venus Protein ')
    _ax.set_xlabel('Inferred phase [h]')
    _ax.set_ylabel('Log fluorescence (a.u.)')
    _ax.legend()
    # ax.axvline(
    #     x=phase_protein.values * rh, color="black", linestyle="--", label="Protein phase"
    # )
    # fig  # label=f"data",
    return


@app.cell
def _(G, np, p_fit, rna_log_fit, rna_log_fit_u):
    phi_x_1 = np.linspace(0, 2 * np.pi, 100)
    y_p_fit_1 = p_fit.predict(phi_x_1)
    mask_ = rna_log_fit_u.index == G
    y_s_fit = rna_log_fit.predict(phi_x_1)[:, mask_]
    y_u_fit = rna_log_fit_u.predict(phi_x_1)[:, mask_]
    # ax = axs["F"]
    # ax.clear()
    # # Plot mRNA (unspliced and spliced) on left y-axis
    # ax.plot(phi_x * rh, y_u_fit.squeeze(), label="Unspliced RNA", color="tab:blue")
    # ax.plot(phi_x * rh, y_s_fit.squeeze(), label="Spliced RNA", color="tab:green")
    # # Add phantom plot for Protein to include in legend
    # ax.plot([], [], color="tab:red", label="Protein (Fluorescence)")
    # ax.set_ylabel("log normalized mRNA counts")
    # ax.set_xlabel("Inferred phase (h)")
    # ax.legend(loc="upper left")
    # # Create right y-axis for protein using twinx
    # ax2 = ax.twinx()
    # ax2.plot(phi_x * rh, y_p_fit.squeeze(), color="tab:red")
    # ax2.set_ylabel("Protein log fluorescence")
    # # ax2.legend(loc="upper right")
    # fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # FISH STARTS
    """)
    return


@app.cell
def _(np, pd, sc):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    _path = _main_path + 'data/smFISH/'
    result_path_1 = _main_path + 'results/smFISH'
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
    res_df = pd.read_csv(result_path_1 + '/smFISH_results2.csv')
    return res_df, result_path_1


@app.cell
def _(res_df):
    res_df.ext_time_hours.unique()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MAE in FISH
    """)
    return


@app.cell
def _(axs, res_df, sns):
    _ax = axs['F']
    _ax.clear()
    sns.boxplot(data=res_df, x='ext_time_hours', y='MAE', showfliers=False, ax=_ax, native_scale=True, label='Data', color='lightblue')
    _ax.set_xlabel('Time Post-Dex [h]')
    _ax.set_ylabel('AE [h]')
    _ax.legend().set_visible(False)
    # remove legend
    # fig  # boxprops=boxprops,
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Deysnchoy in time
    """)
    return


@app.cell
def _(pd, result_path_1):
    # desync_df.to_csv(result_path + "/desync.csv")
    desync_df = pd.read_csv(result_path_1 + '/desync.csv')
    desync_df['time_dex'] = desync_df.sample_name.astype(int)
    # desync_df_ = desync_df[desync_df.time_dex > 10]
    desync_df_ = desync_df.sort_values('time_dex').copy()
    dex_time = desync_df_['time_dex'].values
    data_R = desync_df_['Data_R'].values
    bio_R = desync_df_['Bio_R'].values
    bio_sigma = desync_df_['Bio_cSTD'].values

    # scritmo native SE on sigma_bio (R2-3): aggregate the timepoints as batches of
    # the single 'smFISH' context -> one condition-level Bio_cSTD_SE (Kish N_eff +
    # delta method), drawn as the same +/-SE on every sigma_bio point below.
    from scritmo.ml.analysis_utils import desync_means
    bio_se = float(desync_means(desync_df_)['Bio_cSTD_SE'].iloc[0])
    return bio_se, bio_sigma, desync_df_, dex_time


@app.cell
def _(bio_sigma, dex_time, np):
    from scipy.optimize import curve_fit


    def linear_func(t, sigma_w, sigma_0):
        return sigma_w * t + sigma_0


    # initial guess for a and b
    initial_guess = [0.01, 0.0]
    # constraints for a and b
    lower_bounds = [0, -np.inf]
    upper_bounds = [np.inf, np.inf]


    # fit the curve
    popt_lin, pcov_lin = curve_fit(
        linear_func,
        dex_time[:],
        bio_sigma[:],
        p0=initial_guess,
        bounds=(lower_bounds, upper_bounds),
    )

    sigma_w, sigma_0 = popt_lin
    print(f"sigma_w: {sigma_w:.4f}, sigma_0: {sigma_0:.4f}")
    return linear_func, popt_lin, sigma_w


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # R1.10 sensitivity: refit excluding the 10h timepoint
    """)
    return


@app.cell
def _(bio_sigma, dex_time, linear_func, np):
    # Reviewer R1.10: the earliest (10h) point has an elevated sigma_bio; check that
    # the slope underlying sigma_T is robust to excluding it. NOTE the 10h point
    # sits at the *low-t* end, so dropping it does NOT flatten the slope -- if
    # anything it steepens it (the point pulls the intercept up / slope down).
    from scipy.optimize import curve_fit as _curve_fit

    _keep = dex_time > 10  # drop the 10h timepoint only
    _popt_no10, _ = _curve_fit(
        linear_func,
        dex_time[_keep],
        bio_sigma[_keep],
        p0=[0.01, 0.0],
        bounds=([0, -np.inf], [np.inf, np.inf]),
    )
    sigma_w_no10, sigma_0_no10 = _popt_no10
    print(
        f"[excl. 10h] sigma_w: {sigma_w_no10:.4f}, sigma_0: {sigma_0_no10:.4f} "
        f"(full-data fit is in the cell above)"
    )
    return (sigma_w_no10,)


@app.cell
def _(plot_period_distribution, plt, sigma_w, sigma_w_no10, w):
    # Translate both slopes into the period heterogeneity sigma_T (change of
    # variables omega -> T) to confirm the headline ~1.78 h is not driven by 10h.
    _figtmp, (_axa, _axb) = plt.subplots(1, 2, figsize=(10, 4))
    _, _, _, std_T_full = plot_period_distribution(
        sigma_fit=sigma_w * w, mean_period=24.0, ax=_axa, sigma_band="T"
    )
    _axa.set_title(f"All timepoints\n$\\sigma_T$ = {std_T_full:.2f} h")
    _, _, _, std_T_no10 = plot_period_distribution(
        sigma_fit=sigma_w_no10 * w, mean_period=24.0, ax=_axb, sigma_band="T"
    )
    _axb.set_title(f"Excluding 10h\n$\\sigma_T$ = {std_T_no10:.2f} h")
    _figtmp.tight_layout()
    print(f"sigma_T  all={std_T_full:.2f} h   excl-10h={std_T_no10:.2f} h")
    _figtmp
    return


@app.cell
def _(axs, bio_se, desync_df_, fig, linear_func, np, popt_lin, sns):
    _ax = axs['G']
    # figg, ax = plt.subplots(figsize=(6, 4))
    _ax.clear()
    # palette: sigma_data -> "C0", sigma_tech -> "0.45" (grey), sigma_bio -> "#66bb6a"
    _c_data, _c_tech, _c_bio = "C0", "0.45", "#66bb6a"
    sns.scatterplot(data=desync_df_, x='time_dex', y='Data_cSTD', color=_c_data, label='$\\sigma_{\\text{data}}$', ax=_ax)
    sns.lineplot(data=desync_df_, x='time_dex', y='Data_cSTD', color=_c_data, ax=_ax)
    sns.scatterplot(data=desync_df_, x='time_dex', y='Technical_cSTD', color=_c_tech, label='$\\sigma_{\\text{technical}}$', ax=_ax)
    sns.lineplot(data=desync_df_, x='time_dex', y='Technical_cSTD', color=_c_tech, ax=_ax)
    # sigma_bio with native SE error bars (same condition-level +/-SE on every point)
    _ax.errorbar(desync_df_['time_dex'], desync_df_['Bio_cSTD'], yerr=bio_se, fmt='o-', color=_c_bio, capsize=3, lw=1.5, markersize=5, label='$\\sigma_{\\text{bio}}$')
    x_fit = np.linspace(desync_df_['time_dex'].min(), desync_df_['time_dex'].max(), 100)
    y_fit = linear_func(x_fit, *popt_lin)
    _ax.plot(x_fit, y_fit, color='black', linestyle='--', label='Fitted line')
    _ax.set_ylim(bottom=0)
    _ax.set_xlabel('Time post-Dex [h]')
    _ax.set_ylabel('$\\sigma$ [h]')
    _ax.legend()
    # add the fitted line
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Period distribution
    """)
    return


@app.cell
def _(np, plt):
    from scipy.stats import norm

    def compute_period_pdf(sigma_fit, mean_period=24.0, n_points=1000):
        """
        Computes the PDF of the period T, given that angular velocity omega
        is Normally distributed: omega ~ N(2pi/mean_period, sigma_fit^2).

        Uses change of variables: since omega = 2pi/T,
        P(T) = P(omega=2pi/T) * |domega/dT| = P(omega) * 2pi/T^2

        Parameters:
        - sigma_fit:    std of omega distribution [rad/h]
        - mean_period:  mean period [h], defines mu_omega = 2pi/mean_period
        - n_points:     number of points in the output grid

        Returns:
        - T_values:  array of period values [h]
        - pdf_T:     corresponding probability densities
        """
        mu_omega = 2 * np.pi / mean_period
        w_min = max(0.001, mu_omega - 4 * sigma_fit)
        w_max = mu_omega + 4 * sigma_fit
        t_start = 2 * np.pi / w_max
        t_end = 2 * np.pi / w_min
        T_values = np.linspace(t_start, t_end, n_points)
        omega_at_T = 2 * np.pi / T_values
        pdf_omega = norm.pdf(omega_at_T, loc=mu_omega, scale=sigma_fit)
        jacobian = 2 * np.pi / T_values ** 2
        pdf_T = pdf_omega * jacobian
        return (T_values, pdf_T)

    def compute_period_variance(T_values, pdf_T):
        """
        Computes the variance of the period distribution by numerical integration.  # Change of variables: omega(T) = 2pi/T, |domega/dT| = 2pi/T^2

        Var(T) = E[T^2] - E[T]^2
               = int T^2 P(T) dT  -  (int T P(T) dT)^2

        Parameters:
        - T_values:  array of period values [h]
        - pdf_T:     corresponding probability densities (from compute_period_pdf)

        Returns:
        - mean_T:   mean of the distribution [h]
        - var_T:    variance of the distribution [h^2]
        - std_T:    standard deviation [h]
        """
        mean_T = np.trapz(T_values * pdf_T, T_values)
        mean_T2 = np.trapz(T_values ** 2 * pdf_T, T_values)
        var_T = mean_T2 - mean_T ** 2
        std_T = np.sqrt(var_T)
        return (mean_T, var_T, std_T)

    def plot_period_distribution(sigma_fit, mean_period=24.0, n_points=1000, sigma_band='omega', ax=None):
        """
        Plots the distribution of periods T, given omega ~ N(2pi/mean_period, sigma_fit^2).

        Parameters:
        - sigma_fit:    std of omega distribution [rad/h]
        - mean_period:  mean period [h]
        - n_points:     resolution of the PDF grid
        - sigma_band:   "omega" -> shade the +/-1 sigma_omega interval mapped to T-space
                        "T"     -> shade mean_T +/- std_T
        - ax:           optional matplotlib axis
        """
        T_values, pdf_T = compute_period_pdf(sigma_fit, mean_period, n_points)
        mean_T, var_T, std_T = compute_period_variance(T_values, pdf_T)
        std_T = np.round(std_T, 2)
        mu_omega = 2 * np.pi / mean_period
        if sigma_band == 'omega':
            band_lo = 2 * np.pi / (mu_omega + sigma_fit)
            band_hi = 2 * np.pi / (mu_omega - sigma_fit)
            band_label = '$\\pm1\\sigma_\\omega$ interval (mapped)'
        elif sigma_band == 'T':
            band_lo = mean_T - std_T
            band_hi = mean_T + std_T
            band_label = f'$\\pm\\sigma_T$ = {std_T:.2f} h'
        else:
            raise ValueError("sigma_band must be 'omega' or 'T'")
        # use the `ax` parameter, NOT `_ax` (marimo mangles underscore names in functions)
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(T_values, pdf_T, color='#2c3e50', lw=2, label='Period distribution')
        ax.axvline(mean_period, color='#e74c3c', linestyle='--', label=f'T = {mean_period} h')
        ax.axvspan(band_lo, band_hi, color='#e74c3c', alpha=0.1, label=band_label)
        ax.set_xlabel('Period [h]')
        ax.set_ylabel('Probability density')
        ax.set_title(f'Period distribution  ($\\omega \\sim \\mathcal{{N}}(\\mu, {sigma_fit}^2)$)\nstd(T) = {std_T:.2f} h')
        ax.legend()
        ax.grid(True, alpha=0.3)
        return (ax, mean_T, var_T, std_T)

    return (plot_period_distribution,)


@app.cell
def _(axs, plot_period_distribution, sigma_w, w):
    _ax = axs['H']
    _ax.clear()
    _ax, mean_T, var_T, std_T = plot_period_distribution(sigma_fit=sigma_w * w, mean_period=24.0, ax=_ax, sigma_band='T')
    print(f'Standard deviation of T distribution: {std_T:.2f} h')
    _ax.set_title('')
    # remove title
    # fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # gene polar plot (panel E)
    """)
    return


@app.cell
def _():
    # plot_panel_E(_df, ax=axs['E'])
    return


@app.cell
def _(axs):
    # 3T3 rhythmic-gene polar plot (Enrichr pathway categories). Lives in the
    # sibling script FIGURE_CELLS_panelE_goterm.py because it needs network access
    # (Enrichr); the flag lets it be skipped (e.g. headless batch / offline).
    add_panel_E = True
    if add_panel_E:
        import os as _os, sys as _sys
        _HERE = _os.path.dirname(_os.path.abspath(__file__))
        if _HERE not in _sys.path:
            _sys.path.insert(0, _HERE)
        from FIGURE_CELLS_panelE_goterm import load_rgenes, plot_panel_E

        axs['E'].clear()
        _df = load_rgenes()
        plot_panel_E(_df, ax=axs['E'], labels="polar")
    # fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # SAVE FIGURE
    """)
    return


@app.cell
def _(axs, fig):
    from scritmo.plot.panels_plot_helpers import (
        update_paper_figure,
        labels_panels_mosaic,
        save_files,
    )

    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    figurename = "FIGURE_CELLS_FISH"
    labels_panels_mosaic(axs, unbold=False)

    save_files(fig, figurename, path=_main_path + "plot/FIGURES/")
    filename = figurename + ".pdf"
    # update_paper_figure(fig, filename)

    fig
    return


if __name__ == "__main__":
    app.run()
