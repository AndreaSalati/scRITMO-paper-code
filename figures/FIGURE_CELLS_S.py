import marimo

__generated_with = "0.23.16"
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

    return ccg, np, pd, plt, rh, sc, sns, sr, w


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
    return params_g_inf, pickle, post_mode_c


@app.cell
def _(plt):
    # Row 3 (F, G) holds the bootstrap CI panels for Fig 2G (R2.3). Appended rather
    # than inserted so that the A-E references already in the Results text stay valid.
    layout = [['A'] * 3 + ['B'] * 3, ['C'] * 2 + ['D'] * 2 + ['E'] * 2, ['F'] * 3 + ['G'] * 3]
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 14), constrained_layout=True, per_subplot_kw={'D': {'projection': 'polar'}})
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
    # the YFP rna vs PROT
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
    _ax.plot(phi_x * rh, y_rna_log, color='blue', linestyle='--', label='Venus mRNA')
    # Plot on primary axis (RNA) - Only shaded CI
    _ax.set_ylabel('Log normalized (mRNA) expression', color='blue')
    _ax.tick_params(axis='y', labelcolor='blue')
    sns.lineplot(x=post_mode_c * rh, y=reverb_log_p, ax=ax2, linewidth=0, errorbar='ci', color='red')
    ax2.set_ylabel('Protein Log fluorescence', color='red')
    ax2.tick_params(axis='y', labelcolor='red')  # Removes the central line
    ax2.plot(phi_x * rh, y_p_log, color='red', linestyle='--', label='Venus fluorescence')  # Keeps the shaded area
    _ax.set_xlabel('Inferred Phase [h]')
    _ax.legend(loc='upper left')  # label="RNA",
    ax2.legend(loc='upper right')
    # Plot on secondary axis (Protein) - Only shaded CI
    fig  # Removes the central line  # Keeps the shaded area  # label="Protein",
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
def _(axs, fig, params_g_inf_1):
    _ax = axs['D']
    _ax.clear()
    params_g_inf_1.plot_circular(ax=_ax, time_units="CT")
    # cosmetics: smaller CT labels with padding, radial ticks moved to an empty
    # sector, gene names in italic and offset from their points
    for _t in list(_ax.texts):
        _t.remove()
    for _gene, (_amp, _phase) in params_g_inf_1[["log2fc", "phase"]].iterrows():
        _ax.annotate(_gene, (_phase, _amp), xytext=(-5, 5), textcoords="offset points", ha="right", fontsize=11, fontstyle="italic")
    _ax.tick_params(axis="x", labelsize=12, pad=6)
    _ax.tick_params(axis="y", labelsize=8)
    _ax.set_rlabel_position(240)

    help(params_g_inf_1.plot_circular)
    fig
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
def _(adata_1, params_g_inf_1, res_df, sr):
    mask = res_df.ext_time_hours < 30
    # size factor = cell Area, as in experiments/smfish.py (4 genes: their count sum is not a library size)
    sr.glm_gene_fit(adata_1[mask], phases=res_df[mask].pred_phase, genes=params_g_inf_1.index, layer=None,
                    counts=adata_1[mask].obs.Area.values)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CI diagnostics for Fig 2G (R2.3) -- STANDALONE, not yet in the mosaic

    Backs the three significance claims in the Results text. Reads only files that
    ship with the data deposit (no GPU, ~10 s):

    * `smFISH_results2_v2.csv` -- per-cell inferred phases
    * `desync_v2.csv`          -- point-estimate desynchrony table (the fixed floor)
    * `desync_v2_seeds.csv`    -- the same table recomputed under 50 twin-simulation seeds

    Same convention as panel G of `FIGURE_CELLS_FISH.py`: resample cells within
    timepoint, hold the technical floor at its point estimate.
    """)
    return


@app.cell
def _(main_path, np, pd):
    # ---- inputs for the CI panels -------------------------------------------
    # Deliberately independent of RUN_SUFFIX above: these must match the v2
    # desynchrony run (experiments/smfish_v2.py), whose per-cell phases carry the
    # _v2 suffix. Pairing the v2 floor with the _nokillamps phases would mix fits.
    _fish = main_path + 'results/smFISH/'
    N_BOOT_CI = 2000
    EXCLUDE_CI = (10.0,)          # first post-Dex sample, a transient artefact
    LATE_FROM = 34.0              # "late" timepoints for the contrast
    EARLY_TO = 22.0               # "early" timepoints (10 h excluded with EXCLUDE_CI)

    cells_ci = pd.read_csv(_fish + 'smFISH_results2_v2.csv')
    desync_ci = pd.read_csv(_fish + 'desync_v2.csv')
    desync_ci['t'] = desync_ci.sample_name.astype(int)
    desync_ci = desync_ci.sort_values('t')
    seeds_ci = pd.read_csv(_fish + 'desync_v2_seeds.csv')

    tps_ci = desync_ci.t.values.astype(float)
    tech_ci = desync_ci.Technical_cSTD.to_numpy(float)
    bio_pt_ci = desync_ci.Bio_cSTD.to_numpy(float)
    keep_ci = ~np.isin(tps_ci, EXCLUDE_CI)
    late_ci = tps_ci >= LATE_FROM
    early_ci = (tps_ci <= EARLY_TO) & ~np.isin(tps_ci, EXCLUDE_CI)
    return (
        EXCLUDE_CI,
        N_BOOT_CI,
        bio_pt_ci,
        cells_ci,
        early_ci,
        keep_ci,
        late_ci,
        seeds_ci,
        tech_ci,
        tps_ci,
    )


@app.cell
def _(np, w):
    from scipy.optimize import curve_fit as _curve_fit
    from scipy.stats import norm as _norm

    def fit_slope_ci(t, y):
        """Slope of sigma_bio vs time, constrained >= 0 (as in the figure notebook)."""
        return _curve_fit(
            lambda tt, a, b: a * tt + b, t, y, p0=[0.01, 0.0],
            bounds=([0, -np.inf], [np.inf, np.inf]),
        )[0][0]

    def sigma_T_ci(slope, n=1000):
        """Map a desynchronization rate sigma_w [h/h] to the period SD sigma_T [h]."""
        if not np.isfinite(slope) or slope <= 0:
            return np.nan
        mu, so = w, slope * w
        T = np.linspace(2 * np.pi / (mu + 4 * so), 2 * np.pi / max(1e-3, mu - 4 * so), n)
        pdf = _norm.pdf(2 * np.pi / T, loc=mu, scale=so) * (2 * np.pi / T**2)
        pdf = pdf / np.trapezoid(pdf, T)
        m = np.trapezoid(T * pdf, T)
        return float(np.sqrt(np.trapezoid(T**2 * pdf, T) - m**2))

    return fit_slope_ci, sigma_T_ci


@app.cell
def _(
    N_BOOT_CI,
    cells_ci,
    early_ci,
    fit_slope_ci,
    keep_ci,
    late_ci,
    np,
    sigma_T_ci,
    tech_ci,
    tps_ci,
):
    # ---- the cell bootstrap -------------------------------------------------
    # ONE source of variation: redraw each timepoint's cells with replacement (n
    # unchanged), recompute sigma_data, subtract the FIXED floor, refit the slope.
    from scritmo import cSTD as _cSTD, rh as _rh

    _rng = np.random.default_rng(1)
    _ph = {t: cells_ci.loc[cells_ci.ext_time_hours == t, 'post_mode'].values
           for t in tps_ci}

    boot_data_ci = np.empty((N_BOOT_CI, len(tps_ci)))
    for _i in range(N_BOOT_CI):
        for _j, _t in enumerate(tps_ci):
            _p = _ph[_t]
            _n = len(_p)
            boot_data_ci[_i, _j] = _cSTD(_p[_rng.integers(0, _n, _n)]) * _rh
    boot_bio_ci = np.sqrt(np.maximum(boot_data_ci**2 - tech_ci[None, :]**2, 0.0))

    boot_sw = np.array([fit_slope_ci(tps_ci[keep_ci], _b[keep_ci]) for _b in boot_bio_ci])
    boot_sT = np.array([sigma_T_ci(_s) for _s in boot_sw])
    boot_delta = boot_bio_ci[:, late_ci].mean(1) - boot_bio_ci[:, early_ci].mean(1)

    print(f'n_boot = {N_BOOT_CI}, n cells per timepoint = '
          f'{[len(_ph[t]) for t in tps_ci]}')
    for _name, _v in [('sigma_w [h/h]', boot_sw), ('sigma_T [h]', boot_sT),
                      ('late-early [h]', boot_delta)]:
        _f = np.isfinite(_v)
        print(f'  {_name:16s} median {np.median(_v[_f]):.4f}  '
              f'95% CI [{np.percentile(_v[_f], 2.5):.4f}, '
              f'{np.percentile(_v[_f], 97.5):.4f}]  '
              f'P(<=0) = {(_v[_f] <= 0).mean():.4f}')
    return boot_bio_ci, boot_delta, boot_sT, boot_sw


@app.cell
def _(
    EXCLUDE_CI,
    axs,
    bio_pt_ci,
    boot_bio_ci,
    boot_delta,
    boot_sT,
    boot_sw,
    fig,
    fit_slope_ci,
    keep_ci,
    np,
    seeds_ci,
    sigma_T_ci,
    tps_ci,
):
    # ---- CI panels F and G of the mosaic ------------------------------------
    # Two panels only. The sigma_omega slope histogram is deliberately omitted:
    # sigma_T is a monotone reparametrisation of the slope, so its panel carries
    # the same information (its "positive in every resample" becomes "finite in
    # every resample", printed in the title). The seed-vs-bootstrap SD comparison
    # is also dropped as a panel; its numbers are still printed below, and they
    # are what justifies holding sigma_tech fixed in the bootstrap.
    axs_ci = [axs['F'], axs['G']]
    for _a in axs_ci:
        _a.clear()

    def _hist_panel(ax, samples, point, xlabel, color, null=None):
        """Bootstrap histogram + 95% CI + point estimate, optional null line."""
        s = np.asarray(samples)
        s = s[np.isfinite(s)]
        lo, hi = np.percentile(s, [2.5, 97.5])
        ax.hist(s, bins=50, color=color, alpha=0.55, edgecolor='none')
        ax.axvspan(lo, hi, color=color, alpha=0.15, lw=0)
        ax.axvline(point, color='k', lw=1.8, label=f'point estimate = {point:.3g}')
        ax.axvline(lo, color=color, lw=1.2, ls='--')
        ax.axvline(hi, color=color, lw=1.2, ls='--',
                   label=f'95% CI [{lo:.3g}, {hi:.3g}]')
        if null is not None:
            ax.axvline(null, color='red', lw=1.2, ls=':',
                       label=f'null ({null:g}); P$\\leq$null = {(s <= null).mean():.3f}')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('bootstrap replicates')
        ax.legend(fontsize=9, loc='upper right', framealpha=0.9)

    _d_pt = bio_pt_ci[tps_ci >= 34].mean() - bio_pt_ci[(tps_ci <= 22) &
                                                       ~np.isin(tps_ci, EXCLUDE_CI)].mean()
    _hist_panel(axs_ci[0], boot_delta, _d_pt,
                r'late ($\geq$34h) $-$ early $\sigma_{\rm bio}$  [h]',
                'tab:blue', null=0.0)
    axs_ci[0].set_title('Late timepoints are more desynchronized', fontsize=11)

    _sw_pt = fit_slope_ci(tps_ci[keep_ci], bio_pt_ci[keep_ci])
    _hist_panel(axs_ci[1], boot_sT, sigma_T_ci(_sw_pt),
                r'$\sigma_T$  [h]', 'tab:purple')
    axs_ci[1].set_title(f'Implied period SD ($\\sigma_\\omega$ = {_sw_pt:.3f} h/h, '
                        f'{(np.asarray(boot_sw) > 0).sum()}/{len(boot_sw)} resamples '
                        '$>$ 0)', fontsize=11)

    # Seed arm, printed rather than plotted: the 50 twin seeds vary ONLY the
    # technical floor, so sigma_data is seed-invariant by construction (sd = 0 at
    # every timepoint, verified below). The seed spread of sigma_tech is an order
    # of magnitude under the cell-sampling spread of sigma_bio, which is why the
    # bootstrap holds the floor fixed and Fig 2G draws no band on sigma_tech.
    _seed_sd = seeds_ci.groupby('sample_name')[['Data_cSTD', 'Technical_cSTD',
                                                'Bio_cSTD']].std()
    _seed_sd = _seed_sd.reindex(tps_ci.astype(int))
    _boot_sd = boot_bio_ci.std(0)

    print(f'seed SD, max over timepoints: sigma_data {_seed_sd.Data_cSTD.max():.4f} h, '
          f'sigma_tech {_seed_sd.Technical_cSTD.max():.4f} h, '
          f'sigma_bio {_seed_sd.Bio_cSTD.max():.4f} h '
          f'(worst at t = {int(_seed_sd.Bio_cSTD.idxmax())} h, on the sigma_bio=0 clamp)')
    print(f'median cell-bootstrap SD of sigma_bio: {np.median(_boot_sd):.3f} h')
    fig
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
