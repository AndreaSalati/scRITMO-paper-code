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
    # layout = [['A', 'B', ''], ['C', 'E', 'E'], ['D', 'E', 'E'], ['F', 'G', 'H']]
    # fig, axs = plt.subplot_mosaic(layout, figsize=(12, 15), constrained_layout=True, per_subplot_kw={'B': {'projection': 'polar'}, 'E': {'projection': 'polar'}})
    # for i, (key, _ax) in enumerate(sorted(axs.items())):
    #     label = key
    #     _ax.text(-0.05, 1.05, label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')

    layout = [['A', 'A', 'A', 'B', 'B', 'B'],
              ['C', 'C', 'E', 'E', 'E', 'E'],
              ['D', 'D', 'E', 'E', 'E', 'E'],
              ['F', 'F', 'G', 'G', 'H', 'H']]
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
def _(LinearRegression, axs, fig, np, r2_score, reverb_log_p, reverb_norm_log):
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
    _ax.set_ylim([9.8, None])
    # Plot fitted line
    # ax.set_title("Nr1d1: mRNA vs Fluorescence")
    fig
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
    # phase histo
    """)
    return


@app.cell
def _(axs, post_mode_c, sr):
    _ax = axs['B']
    _ax.clear()
    # plot_polar_histogram pins the bin edges to (0, 2*pi); sr.hist is a linear
    # histogram, whose auto-range [min, max] leaves the 23.5h-24h arc unbinned.
    sr.plot_polar_histogram(
        post_mode_c,
        bins=24,
        ax=_ax,
        alpha=1.0,
        xtick_fontsize=16,
        time_units='CT',
    )
    _ax.set_title('')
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
    _ax.set_title(f'{G} mRNA')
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

    # Result-variant switch (repo convention; smFISH is always soft, k_beta=5, so
    # there is no fixed-phase variant to select). KILL_AMPS=False is the standard
    # production regime -> the '_nokillamps' outputs of experiments/smfish.py.
    # The old suffix-less files (desync.csv, smFISH_results2.csv) are the Jan 2026
    # smFISH_run.ipynb outputs and are NOT reproducible with the current scritmo
    # (sigma_tech differs by up to 1.1 h); do not point this notebook back at them.
    KILL_AMPS = False
    RUN_SUFFIX = "" if KILL_AMPS else "_nokillamps"

    # --- v2 desync switch (panels G/H only) -------------------------------------
    # The FIT is unchanged, so RUN_SUFFIX above still selects the same cmodel and
    # per-cell results -> panels A-F and the whole supplementary figure are
    # untouched. Only the desynchrony table is re-read, from experiments/smfish_v2.py:
    #   v1 desync_nokillamps.csv  n_epochs_training=100, n_sim_runs=5   sigma_T 1.03 h
    #   v2 desync_v2.csv          n_epochs_training=0,   n_sim_runs=20  see below
    # The twin refit of v1 inflated the floor at the late timepoints and flattened
    # the slope; 0 is the scritmo default. See review/CLAUDE.md, "R2-3 ablation".
    DESYNC_SUFFIX = "_v2"

    # Bootstrap bands are computed IN THIS NOTEBOOK (see the cell below) from two
    # files that ship with the data deposit: the per-cell phases and the 50 twin
    # seeds. No GPU, ~2 s, so a reader reproduces the error bars on a laptop.
    #
    # Validated against the expensive alternative (a full end-to-end bootstrap that
    # re-runs warmup_and_train + estimate_phase_desynchrony per replicate,
    # review/scripts/run_fig2g_bootstrap.py, 71 GPU jobs): per-timepoint intervals
    # agree to within 0.1 h, and these are the WIDER of the two, because resampling
    # sigma_data and sigma_tech independently ignores their positive correlation.
    # Point that at the expensive CSV to redraw the comparison.
    N_BOOT = 2000
    BOOT_COMPARE_CSV = _main_path + "results/review/fig2g_bootstrap_v2.csv"  # optional, not shipped

    # Timepoints excluded from the sigma_bio slope fit (they are still PLOTTED, as
    # open symbols). 10 h is the first post-Dex sample: sigma_data = 3.96 h at the
    # timepoint that should be the MOST synchronized, i.e. a transient Dex artefact,
    # which the Results text already argues. Dropping it raises sigma_T in the old
    # run too (1.77 -> 2.23 h), so it is not a self-serving exclusion.
    EXCLUDE_TIMES = (10.0,)

    # Weight the slope fit by group_size? Chosen: NO -- the unweighted fit is the
    # published protocol and the simplest to describe, and it reproduces the review
    # ablation c2 (sigma_T 1.32 +/- 0.07 h).
    #
    # Known caveat, to state in the Methods rather than hide: the 18 h sample has
    # 116 cells against a median of 272, and its floor exceeds sigma_data by 0.023 h
    # (pooled over 50 seeds), so sigma_bio(18 h) is clamped to 0 -- i.e. it is
    # statistically indistinguishable from zero rather than large-and-wrongly-zeroed.
    # An exact zero at an EARLY timepoint steepens the line, so part of sigma_T
    # rests on it: weighting by n gives 1.11 h and dropping 18 h gives 0.90 h. The
    # sensitivity cell below prints all six conventions every run so the choice
    # stays visible.
    WEIGHT_BY_N = False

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
    # Per-cell phases come from the SAME smfish_v2.py run as the desync table, so
    # they carry DESYNC_SUFFIX rather than RUN_SUFFIX. Mixing the two would pair the
    # desync of one fit with the per-cell phases of another.
    res_df = pd.read_csv(result_path_1 + f'/smFISH_results2{DESYNC_SUFFIX}.csv')
    return (
        BOOT_COMPARE_CSV,
        DESYNC_SUFFIX,
        EXCLUDE_TIMES,
        N_BOOT,
        WEIGHT_BY_N,
        res_df,
        result_path_1,
    )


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
def _(DESYNC_SUFFIX, EXCLUDE_TIMES, np, pd, result_path_1):
    desync_df = pd.read_csv(result_path_1 + f'/desync{DESYNC_SUFFIX}.csv')
    desync_df['time_dex'] = desync_df.sample_name.astype(int)
    desync_df_ = desync_df.sort_values('time_dex').copy()
    dex_time = desync_df_['time_dex'].values
    data_R = desync_df_['Data_R'].values
    bio_R = desync_df_['Bio_R'].values
    bio_sigma = desync_df_['Bio_cSTD'].values
    group_n = desync_df_['group_size'].values.astype(float)
    in_fit = ~np.isin(dex_time.astype(float), EXCLUDE_TIMES)

    # scritmo native SE on sigma_bio: one condition-level Bio_cSTD_SE (Kish N_eff +
    # delta method). Superseded by the bootstrap below; kept as a cross-check.
    from scritmo.ml.analysis_utils import desync_means
    bio_se = float(desync_means(desync_df_)['Bio_cSTD_SE'].iloc[0])

    print(desync_df_[['time_dex', 'group_size', 'Data_cSTD', 'Technical_cSTD',
                      'Bio_cSTD']].round(3).to_string(index=False))
    _over = desync_df_[desync_df_.Technical_cSTD > desync_df_.Data_cSTD]
    if len(_over):
        print(
            "\n!! floor OVER-CORRECTS (sigma_tech > sigma_data) at t = "
            f"{list(_over.time_dex)} h -> sigma_bio clamped to 0 there. Those points "
            "enter the fit as zeros unless excluded or down-weighted."
        )
    return bio_se, bio_sigma, desync_df_, dex_time, group_n, in_fit


@app.cell
def _(
    N_BOOT,
    desync_df_,
    dex_time,
    np,
    res_df,
):
    # --- bootstrap bands, computed here (R2.3) ---------------------------------
    # ONE source of variation: resample this timepoint's inferred per-cell phases
    # with replacement (n unchanged, 116-362 cells, median 272) and recompute
    # sigma_data, then sigma_bio against the FIXED technical floor. ~2 s, no GPU,
    # and it reads only files that ship with the data deposit.
    #
    # Why the floor is fixed rather than resampled: the 50 twin seeds of
    # experiments/smfish_v2.py agree to within 0.03 h, so drawing from them moves
    # a band edge by at most 0.036 h (verified). Their spread is also the WRONG
    # uncertainty to propagate, since it varies only the simulation's RNG while
    # holding fixed the library sizes and mean phase that set the floor. The 50
    # seeds serve the POINT ESTIMATE (1000 pooled twin runs), not the band.
    #
    # This conditions on the fitted gene parameters, which is the conservative
    # direction: a bootstrap that refits per replicate returns intervals ~10 %
    # NARROWER, because it captures the correlation between sigma_data and the floor.
    from scritmo import cSTD as _cSTD, rh as _rh

    _rng = np.random.default_rng(1)
    _ph = {int(t): g.post_mode.values
           for t, g in res_df.groupby('ext_time_hours')}
    _tech_fixed = desync_df_.set_index('time_dex').Technical_cSTD

    boot_data = np.empty((N_BOOT, len(dex_time)))
    for _i in range(N_BOOT):
        for _j, _t in enumerate(dex_time):
            _p = _ph[int(_t)]
            _n = len(_p)
            boot_data[_i, _j] = _cSTD(_p[_rng.integers(0, _n, _n)]) * _rh
    _tech_row = _tech_fixed.reindex(dex_time).to_numpy(float)[None, :]
    boot_bio = np.sqrt(np.maximum(boot_data**2 - _tech_row**2, 0.0))

    # Technical_cSTD is absent on purpose: no band is drawn for it (see above).
    boot_band = {'Data_cSTD': boot_data, 'Bio_cSTD': boot_bio}
    print(f"bootstrap: {N_BOOT} cell resamples per timepoint "
          f"(n per timepoint: {[len(_ph[int(t)]) for t in dex_time]})")
    for _k, _v in boot_band.items():
        _lo, _hi = np.percentile(_v, [2.5, 97.5], axis=0)
        print(f"  {_k:<15s} median CI width {np.median(_hi - _lo):.2f} h")
    return boot_band, boot_bio


@app.cell
def _(EXCLUDE_TIMES, WEIGHT_BY_N, bio_sigma, dex_time, group_n, in_fit, np):
    from scipy.optimize import curve_fit


    def linear_func(t, sigma_w, sigma_0):
        return sigma_w * t + sigma_0


    def fit_sigma_w(t, y, weights=None):
        """Constrained (slope >= 0) linear fit of sigma_bio(t), as in v1.

        `weights` are group sizes; curve_fit takes 1/sigma, and the precision of a
        circular SD scales as sqrt(n), so sigma_i ~ 1/sqrt(n_i).
        """
        return curve_fit(
            linear_func,
            t,
            y,
            p0=[0.01, 0.0],
            bounds=([0, -np.inf], [np.inf, np.inf]),
            sigma=None if weights is None else 1.0 / np.sqrt(weights),
            absolute_sigma=False,
        )[0]


    popt_lin = fit_sigma_w(
        dex_time[in_fit], bio_sigma[in_fit], group_n[in_fit] if WEIGHT_BY_N else None
    )
    sigma_w, sigma_0 = popt_lin

    # every convention printed side by side, so the choice is visible and auditable.
    # NB the `weighted` rows always pass group_n -- they must not follow the
    # WEIGHT_BY_N toggle, or they would silently duplicate the unweighted rows.
    print(f"FIT USED: exclude={EXCLUDE_TIMES} h, weight_by_n={WEIGHT_BY_N} "
          f"(n={int(in_fit.sum())} of {len(dex_time)} timepoints)")
    print(f"  sigma_w = {sigma_w:.4f} h/h,  sigma_0 = {sigma_0:.4f} h\n")
    print("all conventions:")
    _all = np.ones_like(in_fit, dtype=bool)
    for _lbl, _m, _wt in [
        ("all 12 pts, unweighted", _all, False),
        ("all 12 pts, weighted", _all, True),
        (f"excl {EXCLUDE_TIMES}, unweighted", in_fit, False),
        (f"excl {EXCLUDE_TIMES}, weighted", in_fit, True),
    ]:
        _sw = fit_sigma_w(
            dex_time[_m], bio_sigma[_m], group_n[_m] if _wt else None
        )[0]
        print(f"  {_lbl:<32s} sigma_w = {_sw:.4f} h/h")
    return fit_sigma_w, linear_func, popt_lin, sigma_w


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Sensitivity of $\sigma_T$ to the fit convention

    Three things move $\sigma_T$, and all three are shown below so the reported
    number is never the only one visible:

    1. **the 10 h point** (transient Dex artefact, already argued in the Results);
    2. **weighting by `group_size`** — the 18 h sample has 116 cells against a
       median of 272, and is the one timepoint where the floor crosses
       $\sigma_{data}$;
    3. **excluding 18 h outright**, i.e. treating an over-corrected timepoint as a
       failed decomposition rather than as $\sigma_{bio}=0$.

    The published value was $\sigma_T = 1.78$ h, from an unweighted fit to all 12
    timepoints of a run that is no longer reproducible.
    """)
    return


@app.cell
def _(
    EXCLUDE_TIMES,
    WEIGHT_BY_N,
    bio_sigma,
    compute_period_pdf,
    compute_period_variance,
    dex_time,
    fit_sigma_w,
    group_n,
    np,
    pd,
    w,
):
    def sigma_T_of(slope):
        """sigma_w [h/h] -> period heterogeneity sigma_T [h]."""
        if not np.isfinite(slope) or slope <= 0:
            return np.nan
        tvals, pdf = compute_period_pdf(slope * w, mean_period=24.0)
        return float(compute_period_variance(tvals, pdf)[2])

    _rows = []
    for excl in [(), (10.0,), (10.0, 18.0)]:
        for wt in [False, True]:
            keep = ~np.isin(dex_time.astype(float), excl)
            slope = fit_sigma_w(
                dex_time[keep], bio_sigma[keep], group_n[keep] if wt else None
            )[0]
            _rows.append(
                dict(
                    excluded=str(excl) if excl else "none",
                    weighted=wt,
                    n_pts=int(keep.sum()),
                    sigma_w=round(float(slope), 4),
                    sigma_T=round(sigma_T_of(slope), 3),
                    used=(excl == tuple(EXCLUDE_TIMES) and wt == WEIGHT_BY_N),
                )
            )
    sigmaT_table = pd.DataFrame(_rows)
    print(sigmaT_table.to_string(index=False))
    print("\npublished (unweighted, all 12 pts, old non-reproducible run): 1.78 h")
    sigmaT_table
    return (sigma_T_of,)


@app.cell
def _(
    axs,
    bio_sigma,
    boot_band,
    desync_df_,
    dex_time,
    fig,
    in_fit,
    linear_func,
    np,
    popt_lin,
):
    _ax = axs['G']
    _ax.clear()
    # palette: sigma_data -> "C0", sigma_tech -> "0.45" (grey), sigma_bio -> "#66bb6a"
    _c_data, _c_tech, _c_bio = "C0", "0.45", "#66bb6a"

    for _col, _colr, _lab in [
        ('Data_cSTD', _c_data, '$\\sigma_{\\text{data}}$'),
        ('Technical_cSTD', _c_tech, '$\\sigma_{\\text{technical}}$'),
        ('Bio_cSTD', _c_bio, '$\\sigma_{\\text{bio}}$'),
    ]:
        _y = desync_df_[_col].values
        _ax.plot(dex_time, _y, '-', color=_colr, lw=1.5, zorder=2)
        # 2.5-97.5 percentile band from the in-notebook cell bootstrap.
        # DELIBERATELY NOT drawn for sigma_technical: resampling only the twin's RNG
        # seed holds the cells fixed, so it misses the cell-sampling uncertainty
        # (library sizes + the mean phase the twin is generated at) that dominates
        # this term. The resulting band is ~7x too narrow (median CI width 0.05 h
        # against 0.31 h for the full end-to-end bootstrap), so drawing it would
        # understate the uncertainty on the floor. The line is shown without a band
        # and the caption says the floor's uncertainty is not propagated.
        if _col != 'Technical_cSTD':
            _lo, _hi = np.percentile(boot_band[_col], [2.5, 97.5], axis=0)
            _ax.fill_between(
                dex_time, _lo, _hi, color=_colr, alpha=0.20, lw=0, zorder=1,
            )
        # timepoints kept in the fit are filled, excluded ones are open -- so the
        # exclusion is visible in the panel rather than buried in the caption
        _ax.plot(dex_time[in_fit], _y[in_fit], 'o', color=_colr, ms=5,
                 label=_lab, zorder=3)
        if (~in_fit).any():
            _ax.plot(dex_time[~in_fit], _y[~in_fit], 'o', mfc='white',
                     mec=_colr, mew=1.4, ms=5, zorder=3)

    # the fitted line spans only the timepoints it was fitted on
    _t_fit = dex_time[in_fit]
    x_fit = np.linspace(_t_fit.min(), _t_fit.max(), 100)
    y_fit = linear_func(x_fit, *popt_lin)
    _ax.plot(x_fit, y_fit, color='black', linestyle='--', lw=1.4,
             label='Fitted line', zorder=4)

    _ax.set_ylim(bottom=0)
    _ax.set_xlabel('Time post-Dex [h]')
    _ax.set_ylabel('$\\sigma$ [h]')
    _ax.legend(fontsize=8)
    print(
        f"panel G: {int(in_fit.sum())}/{len(dex_time)} timepoints in the fit; "
        f"open symbols = excluded ({list(dex_time[~in_fit])} h). "
        f"sigma_bio range {bio_sigma.min():.2f}-{bio_sigma.max():.2f} h"
    )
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
        mean_T = np.trapezoid(T_values * pdf_T, T_values)
        mean_T2 = np.trapezoid(T_values ** 2 * pdf_T, T_values)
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

    return compute_period_pdf, compute_period_variance, plot_period_distribution


@app.cell
def _(EXCLUDE_TIMES, WEIGHT_BY_N, axs, plot_period_distribution, sigma_w, w):
    _ax = axs['H']
    _ax.clear()
    # sigma_w comes from the fit convention set in the paths cell (EXCLUDE_TIMES /
    # WEIGHT_BY_N); the full sensitivity table is printed a few cells above.
    _ax, mean_T, var_T, std_T = plot_period_distribution(sigma_fit=sigma_w * w, mean_period=24.0, ax=_ax, sigma_band='T')
    print(
        f'panel H: sigma_T = {std_T:.2f} h  (sigma_w = {sigma_w:.4f} h/h, '
        f'exclude={EXCLUDE_TIMES}, weighted={WEIGHT_BY_N}) | published was 1.78 h'
    )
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
        import os as _os, sys as _sys, importlib as _importlib
        _HERE = _os.path.dirname(_os.path.abspath(__file__))
        if _HERE not in _sys.path:
            _sys.path.insert(0, _HERE)
        # reload: the kernel caches the module in sys.modules, so without this an
        # edit to FIGURE_CELLS_panelE_goterm.py (e.g. a new kwarg) only lands after
        # a kernel restart -- the stale function then dies on the call below and,
        # because axs['E'] was already cleared, panel E comes out blank.
        import FIGURE_CELLS_panelE_goterm as _panelE
        _panelE = _importlib.reload(_panelE)
        load_rgenes, plot_panel_E = _panelE.load_rgenes, _panelE.plot_panel_E

        axs['E'].clear()
        _df = load_rgenes()
        # v3 style pass (panel E only): "polar" (adjust_polar_text) placed labels
        # accurately but dropped the per-category color/bold/italic styling and
        # rendered markers at the un-scaled size, both hard to read at print size.
        # "adjusttext_cartesian" restores label color-coding (fw=bold for clock
        # genes, category color otherwise, as in the pre-rewrite
        # nb/3T3/genome_explor.ipynb panel) while still de-overlapping labels in
        # the crowded CT18-21 cluster ("default"'s fixed radial offset stacks them);
        # size_scale enlarges every marker (and the R^2 legend) to match.
        plot_panel_E(
            _df, ax=axs['E'], labels="adjusttext_cartesian", label_fontsize=11,
            size_scale=2.5,
        )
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

    # The PDF is NOT pushed to
    # paper-scritmo (update_paper_figure below is deliberately commented out --
    # Andrea edits the SVG in Inkscape before it goes into the manuscript).
    figurename = "FIGURE_CELLS_FISH"
    labels_panels_mosaic(axs, unbold=False)

    save_files(fig, figurename, path=_main_path + "plot/FIGURES/")
    filename = figurename + ".pdf"
    # update_paper_figure(fig, filename)

    fig
    return


if __name__ == "__main__":
    app.run()
