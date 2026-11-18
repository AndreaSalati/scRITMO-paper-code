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
    import anndata
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    import pickle
    from matplotlib.backends.backend_pdf import PdfPages
    import torch
    import scritmo as sr
    from scritmo import w, rh
    from scritmo import compute_posterior_statistics, circular_deviation
    import os
    import scritmo.ml as cr
    from scritmo.ml.utils import assemble_mp, get_params_g
    from scipy.stats import vonmises
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # %reload_ext autoreload
    from statannotations.Annotator import Annotator

    return np, pd, pickle, plt, rh, sc, sns, sr, w


@app.cell
def _():
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _REPO
    main_path = _REPO + "data/"

    # ===== result-variant switch (which inference run to load) =====
    # KILL_AMPS=False (standard) keeps template amplitudes; True -> old kill_amps run.
    # (smFISH / 3T3 / immune are always soft k_beta=2; only the kill_amps variant differs.)
    KILL_AMPS = False
    RUN_SUFFIX = "" if KILL_AMPS else "_nokillamps"
    return RUN_SUFFIX, main_path


@app.cell
def _(main_path, sc):
    adata = sc.read_h5ad(main_path + "SKIN/adata_immune_only.h5ad")
    # remove "?" from celltype annotations
    adata = adata[adata.obs["celltype"] != "?"]
    print(adata.shape)
    # adata = sc.read_h5ad(f"{main_path}data/{ORGAN}/concatenated.h5ad")
    return (adata,)


@app.cell
def _(adata, main_path, sc):
    adata_aorta = sc.read_h5ad(main_path + 'AORTA/concatenated.h5ad')
    adata_aorta = adata_aorta[adata_aorta.obs['celltype'] == 'Macrophage']
    adata_aorta.obs['celltype'] = 'Aorta Macrophage'
    # add them to immune adata
    adata_1 = adata.concatenate(adata_aorta)
    return (adata_1,)


@app.cell
def _(adata_1, np, sr, w):
    ccg = np.intersect1d(sr.ccg, adata_1.var_names)
    print('number of cells ', adata_1.n_obs)
    print('median counts per cell ', np.median(adata_1.obs.n_counts))
    _ccounts = np.array(adata_1[:, ccg].layers['spliced'].sum(1)).squeeze()
    zero_cc = np.where(_ccounts == 0)[0]
    print(f'Number of cells with zero counts: {len(zero_cc)}')
    print(f'Number of cells with >1 ccounts: {np.sum(_ccounts > 1)}')
    adata_2 = adata_1[_ccounts > 0, :].copy()
    ext_phase = adata_2.obs.ZTmod.values * w
    _ccounts = _ccounts[_ccounts > 0]
    return (adata_2,)


@app.cell
def _(main_path, sr):
    # params_g_ref = cr.get_ccg_pars()
    params_g_ref = sr.Beta(main_path + 'params_g/ccg_zhang_context.csv')
    ccg_1 = params_g_ref.index
    params_g_ref = params_g_ref.loc[ccg_1, :].copy()
    return (ccg_1,)


@app.cell
def _(adata_2):
    adata_2.layers['mix'] = adata_2.layers['spliced'] + adata_2.layers['unspliced']
    return


@app.cell
def _(plt):
    layout = [['A', 'B', 'C'], ['D', 'E', 'F']]
    from scritmo.plot.panels_plot_helpers import update_paper_figure, labels_panels_mosaic
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 8), constrained_layout=True)
    # Implementation
    # fig, axd = plt.subplot_mosaic(layout, constrained_layout=True, figsize=(12, 8))
    labels_panels_mosaic(axs)  # ["G", "H", "I"],  # per_subplot_kw={  #     "D": {"projection": "polar"},  #     "E": {"projection": "polar"},  #     "F": {"projection": "polar"},  #     "G": {"projection": "polar"},  #     "H": {"projection": "polar"},  #     "I": {"projection": "polar"},  # },
    return axs, fig, labels_panels_mosaic, update_paper_figure


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Immune celltypes analsys
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## barplots
    """)
    return


@app.cell
def _(adata_2, np):
    celltypes = adata_2.obs['celltype'].values
    print(celltypes[0])
    ctu = np.unique(celltypes)
    print(ctu[0])
    return


@app.cell
def _(adata_2):
    # Define a simplified celltype mapping
    def simplify_celltype(celltype):
        if 'Macrophage' in celltype:
            return 'Macrophage'
        elif 'T-cell' in celltype or 'NK' in celltype or 'Lymphocyte' in celltype:
            return 'Lymphocyte'
        elif celltype == 'Dendritic':
            return 'Dendritic'
        else:
            return 'Other'
    adata_2.obs['simple_celltype'] = [simplify_celltype(ct) for ct in adata_2.obs['celltype']]
    adata_2.obs['simple_celltype'].value_counts()

    # Display names for the figure labels only (data and result files keep the
    # original annotation). The marker genes are Lyve1 and Ear2 ("Earl2" in the
    # annotation is a typo: the gene in adata.var_names is Ear2).
    def nice_name(celltype):
        return (
            str(celltype)
            .replace('Earl2+', 'Ear2+')
            .replace('Lyve+', 'Lyve1+')
            .replace('Macrophage', 'Mac')
        )
    adata_2.obs['celltype_label'] = [nice_name(ct) for ct in adata_2.obs['celltype']]
    return nice_name, simplify_celltype


@app.cell
def _(adata_2, ccg_1, np):
    label_font = 7
    _ccounts = np.array(adata_2[:, ccg_1].layers['spliced'].sum(1)).squeeze()
    ccounts_u = np.array(adata_2[:, ccg_1].layers['unspliced'].sum(1)).squeeze()
    adata_2.obs['Circadian Counts'] = _ccounts
    adata_2.obs['Circadian Fraction'] = _ccounts / adata_2.obs['total_counts']
    adata_2.obs['Circadian Counts Unspliced'] = ccounts_u
    return (label_font,)


@app.cell
def _(adata_2, axs, label_font, sns, sr):
    _ax = axs['A']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=adata_2.obs, x='celltype_label', y='Circadian Counts', hue='simple_celltype', kind='bar', estimator=len, errorbar=None, ax=_ax, rotation='breakline', xticks_fontsize=label_font)
    _ax.set_ylabel('Number of cells')
    _ax.set_xlabel('')
    sns.move_legend(_ax, 'upper left', title=None, fontsize=label_font)
    return


@app.cell
def _(adata_2, axs, label_font, sr):
    _ax = axs['B']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=adata_2.obs, x='celltype_label', y='Circadian Counts', hue='simple_celltype', kind='box', showfliers=False, rotation='breakline', xticks_fontsize=label_font, ax=_ax)
    _ax.legend_.remove()
    _ax.set_xlabel('')
    return


@app.cell
def _():
    # ax = axs["C"]
    # ax.clear()

    # sr.plot_dual_layer_hatch(
    #     data=adata.obs,
    #     x="celltype",
    #     y="Circadian Fraction",
    #     hue="simple_celltype",
    #     kind="box",
    #     showfliers=False,
    #     rotation="breakline",
    #     xticks_fontsize=label_font,
    #     ax=ax,
    # )

    # fig
    return


@app.cell
def _(adata_2, axs, fig, sns):
    _ax = axs['C']
    _ax.clear()
    sns.lineplot(data=adata_2.obs, x='ZTmod', y='Circadian Counts', hue='celltype_label', ci=None, ax=_ax)
    _ax.set_xlabel('External Time [h]')
    sns.move_legend(_ax, 'upper right', title=None, fontsize=7)
    fig
    return


@app.cell
def _(adata_2):
    # Melt the columns Circadian Counts and Circadian Counts Unspliced
    df_counts_ = adata_2.obs[['Circadian Counts', 'Circadian Counts Unspliced', 'celltype']]
    df_counts_ = df_counts_.melt(id_vars=['celltype'], value_vars=['Circadian Counts', 'Circadian Counts Unspliced'], var_name='count_type', value_name='count')
    df_counts_.shape
    return


@app.cell
def _():
    # from scritmo.plot.utils import plot_annotated_barplot

    # sns.barplot(df_counts_, x="celltype", y="count", hue="count_type", estimator=np.median)
    # plt.xticks(rotation=45)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## fitting genes
    """)
    return


@app.cell
def _():
    # par_ct_ = {}

    # for CT in ctu:
    #     if CT == "?":
    #         continue
    #     mask = adata.obs["celltype"] == CT
    #     ad = adata[mask, :].copy()
    #     print(f"{CT} shape {ad.shape}")
    #     par = sr.glm_gene_fit(
    #         ad,
    #         ext_phase[mask],
    #         genes=None,
    #         layer="spliced",
    #         n_jobs=-1,
    #         outlier_threshold=95,
    #         pseudobulk_by=["celltype", "sample_name"],
    #     )
    #     par_ct_[CT] = par
    #     # print if there are nans
    #     nans = par.isna().sum().sum()
    #     if nans > 0:
    #         print(f"Found {nans} NaNs in celltype: {CT}")

    # import pickle

    # with open(main_path + "params_g/IMMUNE/par_ct_immune_skin_PB.pkl", "wb") as f:
    #     pickle.dump(par_ct_, f)
    return


@app.cell
def _(ccg_1, main_path, np, pickle):
    with open(main_path + 'params_g/IMMUNE/par_ct_immune_skin_PB.pkl', 'rb') as f:
        par_ct_tot = pickle.load(f)
    par_ct = {}
    ccg_common = ccg_1.copy()
    for _key in par_ct_tot.keys():
        print(_key)
        _par = par_ct_tot[_key]
        _ccg_ = np.intersect1d(_par.index.values, ccg_1)
        ccg_common = np.intersect1d(ccg_common, _ccg_)
        print(f'len ccg_: {len(_ccg_)} len ccg: {len(ccg_1)}')
        par_ct[_key] = _par.loc[_ccg_]
    return par_ct, par_ct_tot


@app.cell
def _(ccg_1, np, par_ct_tot, sr):
    par_ct_r = {}
    for _key in par_ct_tot.keys():
        print(_key)
        _par = par_ct_tot[_key]
        par_r = _par.quick_filtering(min_log2fc=1.0, min_pval=0.001, min_mean=-13)
        rgenes = par_r.index.values
        _ccg_ = np.intersect1d(_par.index, ccg_1)
        rgenes = sr.add_ccg_back(_ccg_, rgenes, verbose=False)
        print(len(rgenes))
        par_ct_r[_key] = _par.loc[rgenes]
    return


@app.cell
def _(adata_2):
    adata_2.layers['snorm1'] = adata_2.layers['s_norm'] / 10000.0
    return


@app.cell
def _():
    # ct = ctu[0]
    # g = "Dbp"

    # celltypes_to_plot = [
    #     "T-cell / NK",
    #     "Earl2+ Macrophage",
    #     "Ly6c2+ Macrophage",
    #     "Lyve+ Macrophage",
    #     "Aorta Macrophage",
    # ]

    # for g in ccg_common:
    #     fig, axs = plt.subplots(1, 5, figsize=(25, 5), sharey=True)

    #     for i, ct_plot in enumerate(celltypes_to_plot):
    #         mask_ct_plot = adata.obs["celltype"] == ct_plot
    #         n_cell_ct_plot = np.sum(mask_ct_plot)
    #         pct_0_cell_ct_plot = (
    #             np.sum(adata[mask_ct_plot, g].layers["spliced"] == 0) / n_cell_ct_plot
    #         )
    #         sr.plot_circadian_data_and_fit(
    #             adata=adata[mask_ct_plot],
    #             g=g,
    #             phis=ext_phase[mask_ct_plot],
    #             params_g=par_ct[ct_plot],
    #             layer="snorm1",
    #             ax=axs[i],
    #         )
    #         axs[i].set_title(f"{ct_plot} n={n_cell_ct_plot} pct_0={pct_0_cell_ct_plot:.2f}")
    #     # set suptitle
    #     plt.suptitle(f"{g}")
    #     plt.tight_layout()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## shift plots
    """)
    return


@app.cell
def _(par_ct, pd, sns):
    par_ct
    df_params = pd.DataFrame()
    # concatenate the dictionary suing key as celltype column
    for ct in par_ct.keys():
        _par = par_ct[ct].copy()
        _par['celltype'] = ct
        df_params = pd.concat([df_params, _par], axis=0)
    sns.barplot(data=df_params, x='celltype', y='r2')
    return (df_params,)


@app.cell
def _(df_params, nice_name, simplify_celltype, sr):
    df_params_1 = sr.Beta(df_params)
    df_filtered = df_params_1.quick_filtering()
    all_celltypes = df_params_1['celltype'].unique()
    df_plot = df_filtered.reset_index()
    # Ensure all celltypes are present, even if zero genes after filtering
    df_plot = df_plot.groupby('celltype').size().reindex(all_celltypes, fill_value=0).reset_index()
    df_plot.columns = ['celltype', 'count']
    df_plot['simple_celltype'] = df_plot['celltype'].apply(simplify_celltype)
    df_plot['celltype_label'] = df_plot['celltype'].apply(nice_name)
    return (df_plot,)


@app.cell
def _(axs, df_plot, fig, label_font, sr):
    _ax = axs['D']
    sr.plot_dual_layer_hatch(ax=_ax, data=df_plot, x='celltype_label', y='count', kind='bar', hue='simple_celltype', rotation='breakline', show_color_legend=False, xticks_fontsize=label_font)
    _ax.set_ylabel(r'Number of rhythmic genes in $\mathit{Clock}$-$\mathit{Reference}$')
    _ax.set_xlabel('')
    _ax.legend_.remove()
    # ax.set_xlabel("Celltype")nes")
    fig
    return


@app.cell
def _():
    # ct = "Ly6c2+ Macrophage"
    # ax = axs["D"]
    # ax.clear()
    # sr.beta.plot_beta_shift(params_g_ref, par_ct[ct], labels=["ref", ct], ax=ax)
    # ax.set_title(f"{ct}")
    # fig
    return


@app.cell
def _():
    # letters = ["E", "F", "G", "H", "I"]

    # for i in range(5):
    #     ct = ctu[i]
    #     letter = letters[i]
    #     ax = axs[letter]
    #     ax.clear()

    #     sr.beta.plot_beta_shift(params_g_ref, par_ct[ct], labels=["ref", ct], ax=ax)
    #     ax.set_title(f"{ct}")

    # fig
    return


@app.cell
def _():
    # # ct = "Earl2+ Macrophage"
    # g = "Bmal1"

    # df = pd.DataFrame(
    #     {
    #         "ZT": adata.obs["ZTmod"].values,
    #         "Expression": adata[:, g].layers["spliced"].toarray().squeeze(),
    #         "Celltype": adata.obs["celltype"].values,
    #         "Celltype simple": adata.obs["simple_celltype"].values,
    #     }
    # )

    # sns.lineplot(data=df, x="ZT", y="Expression", hue="Celltype", ci=None)
    # plt.title(g)
    # plt.show()

    # sns.barplot(data=df, x="Celltype", y="Expression", hue="Celltype simple")
    # plt.xticks(rotation=45)
    # plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # inference
    """)
    return


@app.cell
def _(RUN_SUFFIX, pd):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _REPO
    results_path = _REPO + "results/immune/"
    df_res = pd.read_csv(results_path + f"spliced_soft{RUN_SUFFIX}.csv", index_col=0)
    # soft = phi_g refit under Von-Mises prior k_beta=2 (experiments/immune.py)
    # df_res = pd.read_csv(results_path + "spliced.csv", index_col=0)          # old fixed
    # df_res = pd.read_csv(results_path + "spliced_unfixed.csv", index_col=0)  # free, no prior
    return (df_res,)


@app.cell
def _(axs, df_res, label_font, nice_name, simplify_celltype, sr):
    df_res['simple_context'] = df_res['context'].apply(simplify_celltype)
    df_res['context_label'] = df_res['context'].apply(nice_name)
    _ax = axs['E']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_res, x='context_label', y='MAE', kind='box', hue='simple_context', ax=_ax, rotation='breakline', xticks_fontsize=label_font)
    _ax.legend_.remove()
    _ax.set_ylabel('AE [h]')
    _ax.set_xlabel('')
    return


@app.cell
def _(df_res, rh):
    df_res["post_std_h"] = df_res["post_std_c"] * rh
    df_res.head()
    return


@app.cell
def _(axs, df_res, fig, label_font, sr):
    _ax = axs['F']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_res, x='context_label', y='post_std_c', kind='box', hue='simple_context', ax=_ax, rotation='breakline', xticks_fontsize=label_font)
    _ax.legend_.remove()
    _ax.set_ylabel('Posterior cSTD [h]')
    _ax.set_xlabel('')
    fig
    return


@app.cell
def _(axs, fig, labels_panels_mosaic, update_paper_figure):
    from scritmo.plot.panels_plot_helpers import save_files

    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    filename = 'S_FIGURE_IMMUNE.pdf'
    labels_panels_mosaic(axs)
    save_files(fig, "S_FIGURE_IMMUNE", path=_main_path + "plot/FIGURES/")
    # update_paper_figure(fig, filename)  # (pushes to paper repo; uncomment to publish)
    # Example Usage:
    fig
    return


if __name__ == "__main__":
    app.run()
