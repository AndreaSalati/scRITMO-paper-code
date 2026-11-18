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
    from statannotations.Annotator import Annotator
    from scritmo.ml.analysis_utils import create_results_dataframe, aggregate_real_results, aggregate_simulated_results, desync_results
    from scritmo import median_dispersion
    from scritmo.ml.analysis_utils import desync_means
    from adjustText import adjust_text
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # %reload_ext autoreload
    from scritmo.plot.utils import adjust_polar_text

    return desync_means, np, pd, pickle, plt, rh, sc, sns, sr, w


@app.cell
def _():
    import sys
    import types

    # ── pickle compatibility shim ─────────────────────────────────────────────────
    # Models saved before the scritmo migration used context_repo.context_model.
    # Register alias so pickle.load resolves to the current scritmo class.
    import scritmo.ml.context_model as _cm_mod
    import scritmo.ml.simulations.simulate_populations as _sp_mod

    _fake_cr = types.ModuleType("context_repo")
    _fake_cm = types.ModuleType("context_repo.context_model")
    _fake_cm.ContextModel = _cm_mod.ContextModel
    _fake_sims = types.ModuleType("context_repo.simulations")
    _fake_sp = types.ModuleType("context_repo.simulations.simulate_populations")

    sys.modules.setdefault("context_repo", _fake_cr)
    sys.modules["context_repo.context_model"] = _fake_cm
    sys.modules["context_repo.simulations"] = _fake_sims
    sys.modules["context_repo.simulations.simulate_populations"] = _fake_sp
    return


@app.cell
def _(sc):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as main_path

    result_path = main_path + "results/droso/separate/"
    # ===== result-variant switches (which inference run to load) =====
    # SOFT=True  -> soft Von-Mises phi_g prior (k_beta=2);  False -> hard-fixed run
    # KILL_AMPS=False (standard) keeps template amplitudes;  True -> old kill_amps run
    SOFT = True
    KILL_AMPS = False
    RUN_SUFFIX = ("_soft" if SOFT else "") + ("" if KILL_AMPS else "_nokillamps")
    path = main_path + "data/DROSOPHILA/MA_2021_DRO/"
    path_params = main_path + "data/params_g/DROSOPHILA/"
    plot_path = main_path + "plot/DROSOPHILA/separate/"
    adata = sc.read_h5ad(path + "021225_MA_2021.h5ad")
    return RUN_SUFFIX, adata, path_params, result_path


@app.cell
def _(adata):
    # Remove cells with duplicated obs_names (index)
    adata_1 = adata[~adata.obs.index.duplicated(keep=False)].copy()
    print(f'After removing duplicated obs_names: {adata_1.shape}')
    return (adata_1,)


@app.cell
def _(adata_1):
    adata_1.obs['ZTmod'] = adata_1.obs.ZT.astype(int) % 24
    return


@app.cell
def _(plt):
    layout = [['A', 'A', 'B'], ['C', 'D', 'E']]
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 10), constrained_layout=True)
    for i, (_key, _ax) in enumerate(sorted(axs.items())):
        label = _key  # ["G", "G", "H"],
    # 2. Label the empty axes FIRST
        _ax.text(-0.05, 1.05, label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')  # per_subplot_kw={  #     "A": {"projection": "polar"},  #     "D": {"projection": "polar"},  # },  # You can customize the letter list if keys aren't 'A', 'B', 'C'  # Or string.ascii_uppercase[i]
    return axs, fig


@app.cell
def _(path_params, sr):
    # params_g_ref = sr.Beta(path_params + "cedric_best_FULL.csv")
    # params_g_ref = sr.Beta(path_params + "andrea_best_common.csv")
    params_g_ref = sr.Beta(path_params + "dry_best.csv")
    ccg = params_g_ref.index
    ccg = ccg[ccg != "lncRNA:alphagamma-element:CR32865"]

    params_g_ref = params_g_ref.loc[ccg, :].copy()
    return ccg, params_g_ref


@app.cell
def _(adata_1, ccg, np, sc, w):
    adata_1.obs['celltype'] = adata_1.obs.cell_name.copy()
    adata_1.obs['ZTmod'] = adata_1.obs['ZT'].astype(float) % 24
    adata_1.obs['celltype_condition'] = adata_1.obs['celltype'].astype(str) + '_' + adata_1.obs['condition'].astype(str)
    cellt_cond = adata_1.obs.celltype_condition.values
    # adata.layers["spliced"] = adata.layers["counts"].copy()
    cellt_cond_u = np.unique(cellt_cond)
    condition = adata_1.obs.condition.values
    library_size = adata_1.X.sum(axis=1).A1
    adata_1.layers['spliced'] = adata_1.layers['real_spliced'].copy()
    adata_1.layers['s_norm'] = sc.pp.normalize_total(adata_1.copy(), inplace=False, target_sum=1)['X']
    adata_1.layers['s_norm_log1p'] = np.log1p(adata_1.layers['s_norm'])
    p_threshold = 0
    min_cells_threshold = int(p_threshold * adata_1.n_obs)
    sc.pp.filter_genes(adata_1, min_cells=min_cells_threshold)  # compute the library size before gene filtering
    true_phase = adata_1.obs['ZT'].astype(float).values * w
    adata_1.obs['true_phase'] = true_phase
    adata_1.obs['ZTmod'] = adata_1.obs['ZT'].astype(float).values % 24
    samples = adata_1.obs['cond_ZT'].values
    samples_u = np.unique(samples)
    counts = library_size
    celltype = adata_1.obs.celltype.values
    celltype_u = np.unique(celltype)
    celltype_family_map = {'DN1a': 'DN1a', 'DN1p': 'DN1p', 'DN1p_AstA': 'DN1p', 'DN1p_CNMa': 'DN1p', 'DN1p_CNMa_AstC': 'DN1p', 'DN1p_Rh7': 'DN1p', 'DN1p_sNPF': 'DN1p', 'DN2': 'DN2', 'DN3': 'DN3', 'DN3_VGlut': 'DN3', 'LN_ITP': 'LN', 'LNd_NPF': 'LNd', 'LNd_Trissin': 'LNd', 'l-LNv': 'LNv', 's-LNv': 'LNv', 'LPN': 'LPN'}
    adata_1.obs['celltype_family'] = adata_1.obs['celltype'].map(celltype_family_map)
    adata_1.obs['celltype_family_condition'] = adata_1.obs['celltype_family'].astype(str) + '_' + adata_1.obs['condition'].astype(str)
    adata_1.obs['celltype_family_condition']  # gene filtering threshold: keep genes expressed in at least p_threshold of the cells
    celltypes_condition = adata_1.obs['celltype'].astype(str) + '_' + adata_1.obs['condition'].astype(str)
    adata_1.obs['celltypes_condition'] = celltypes_condition
    good_ct = np.array(['DN1p_CNMa_AstC', 'DN1p_Rh7', 'LNd_NPF', 's-LNv'])
    good_ct_cond = [f'{ct}_CT' for ct in good_ct] + [f'{ct}_ZT' for ct in good_ct]
    good_ct_mask = adata_1.obs.celltype.isin(good_ct)
    ccounts = np.array(adata_1[:, ccg].layers['spliced'].sum(1)).squeeze()
    ccounts_u = np.array(adata_1[:, ccg].layers['unspliced'].sum(1)).squeeze()
    adata_1.obs['Circadian Counts'] = ccounts
    adata_1.obs['Circadian Counts Unspliced'] = ccounts_u
    # good_ct = np.array(["DN1p_CNMa_AstC", "DN1p_Rh7", "DN1p", "LNd_NPF", "s-LNv"])
    # sns.barplot(data=adata.obs, x="celltype", y="total_counts", hue="celltype")
    # plt.xticks(rotation=90)
    # plt.ylabel("UMI / cell")
    # plt.show()
    # sns.barplot(data=adata.obs, x="celltype", y="Circadian Counts", hue="celltype")
    ccounts.mean()  # subtype of DN3, was missing → NaN family → empty bar
    return celltype_family_map, good_ct, good_ct_mask


@app.cell
def _():
    # # 1. Define the unique categories — sort for deterministic, consistent color assignment
    # #    (unique() order-of-first-appearance is fragile and can differ between runs/notebooks)
    # families_u = sorted(adata.obs["celltype_family"].dropna().unique().tolist())

    # # 2. Get distinct colors from Set2
    # colors = sns.color_palette("Set2", n_colors=len(families_u)).as_hex()

    # # 3. Create the coherent mapping dictionary
    # custom_colors = dict(zip(families_u, colors))

    custom_colors = {
        "DN1p": "#66c2a5",
        "LNv": "#fc8d62",
        "LN": "#8da0cb",
        "LNd": "#e78ac3",
        "DN2": "#a6d854",
        "DN1a": "#ffd92f",
        "DN3": "#e5c494",
        "LPN": "#b3b3b3",
        "nan": "#66c2a5",
    }
    return (custom_colors,)


@app.cell
def _(adata_1):
    # Define a function to perform the transformation
    def transform_string(s):
        parts = s.split('_')
        return parts[0] + ' ' + ' '.join(parts[1:])  # Capitalize the first part and join with the rest of the parts with a space
    adata_1.obs['celltype_name'] = adata_1.obs['celltype'].apply(transform_string)
    return (transform_string,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # cell count boxplot
    """)
    return


@app.cell
def _(
    adata_1,
    axs,
    celltype_family_map,
    custom_colors,
    fig,
    pd,
    sns,
    transform_string,
):
    _ax = axs['A']
    _ax.clear()
    celltype_counts = adata_1.obs['celltype'].value_counts()
    celltype_counts = celltype_counts[celltype_counts > 0]
    celltype_counts = pd.DataFrame({'celltype': celltype_counts.index, 'count': celltype_counts.values})
    celltype_counts['celltype_family'] = celltype_counts['celltype'].map(celltype_family_map)
    celltype_counts['celltype_name'] = celltype_counts['celltype'].apply(transform_string)
    ct_order = celltype_counts['celltype'].tolist()
    sns.barplot(x='celltype', y='count', hue='celltype_family', data=celltype_counts, ax=_ax, palette=custom_colors, dodge=False, order=ct_order)
    ct_names = celltype_counts['celltype_name'].tolist()
    staggered_labels = [ct if i % 2 == 0 else '\n' + ct for i, ct in enumerate(ct_names)]
    _ax.set_xticklabels(staggered_labels, rotation=0, fontsize=8)
    _ax.set_xlabel('')
    _ax.set_ylabel('Number of Cells')
    _ax.axhline(130, color='black', linestyle='--')
    sns.move_legend(_ax, 'upper right', title=None, fontsize=11)
    sns.despine(ax=_ax)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # seq. depth plo
    """)
    return


@app.cell
def _(adata_1, np):
    layer_list = list(adata_1.layers)
    print(layer_list)
    for lay in layer_list:
        cc = np.array(adata_1.layers[lay].sum(axis=1))
        cc = np.median(cc)
        print(f'{lay}: {cc}')
    return


@app.cell
def _(adata_1):
    adata_1.obs['s_counts'] = adata_1.layers['spliced'].sum(axis=1)
    adata_1.obs['s_counts'].median()
    return


@app.cell
def _(adata_1, good_ct):
    _df = adata_1.obs[adata_1.obs.celltype.isin(good_ct)].copy()
    _df['celltype']
    return


@app.cell
def _(good_ct, transform_string):
    # cell type names without underscores, staggered on two levels
    good_ct_breakline = [
        transform_string(str(ct)) if i % 2 == 0 else "\n" + transform_string(str(ct))
        for i, ct in enumerate(good_ct)
    ]
    good_ct_breakline
    return (good_ct_breakline,)


@app.cell
def _(adata_1, axs, custom_colors, fig, good_ct, good_ct_breakline, sns):
    _df = adata_1.obs[adata_1.obs.celltype.isin(good_ct)].copy()
    _df['celltype'] = _df['celltype'].astype('string')
    _ax = axs['B']
    _ax.clear()
    sns.boxplot(data=_df, x='celltype', y='s_counts', hue='celltype_family', ax=_ax, palette=custom_colors, dodge=False, order=good_ct)
    _ax.set_xticklabels(good_ct_breakline, rotation=0)
    _ax.set_xlabel('')
    _ax.set_ylabel('Seq. Depth (UMI/cell)')
    sns.move_legend(_ax, 'upper right', title=None, fontsize=10)
    sns.despine(ax=_ax)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # means plot
    """)
    return


@app.cell
def _(plt):
    # Reset title weight to normal
    plt.rcParams["axes.titleweight"] = "normal"

    # If the axis labels (x and y) are also bold, use this:
    plt.rcParams["axes.labelweight"] = "normal"
    return


@app.cell
def _(axs, fig, params_g_ref, sns):
    log_means = params_g_ref.log10_mean
    nonlog_means = 10 ** log_means
    _ax = axs['C']
    _ax.clear()
    sns.barplot(x=nonlog_means.index, y=nonlog_means.values, ax=_ax)
    _ax.set_xticklabels(_ax.get_xticklabels(), rotation=90, fontsize=6)
    _ax.set_xlabel('')
    _ax.set_yscale('log')
    _ax.set_ylabel('Baseline Expression (log10)')
    sns.despine(ax=_ax)
    # ax.set_ylabel("log10(mean)")
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # count lineplot
    """)
    return


@app.cell
def _(adata_1):
    adata_1.obs.celltype.value_counts()
    return


@app.cell
def _(adata_1, axs, fig, good_ct_mask, sns, transform_string):
    filtered_df = adata_1.obs[good_ct_mask].copy()
    filtered_df['celltype'] = filtered_df['celltype'].cat.remove_unused_categories()
    _ax = axs['D']
    filtered_df['celltype_label'] = filtered_df['celltype'].astype(str).apply(transform_string)
    sns.lineplot(data=filtered_df, x='ZTmod', y='Circadian Counts', hue='celltype_label', hue_order=sorted(filtered_df['celltype_label'].unique()), ci=None, ax=_ax)
    _ax.set_xlabel('External time [h]')
    _ax.set_xticks(sorted(filtered_df['ZTmod'].unique()))
    sns.move_legend(_ax, 'center left', title=None)
    sns.despine(ax=_ax)
    fig
    return


@app.cell
def _(adata_1):
    # Melt the columns Circadian Counts and Circadian Counts Unspliced
    df_counts_ = adata_1.obs[['Circadian Counts', 'Circadian Counts Unspliced', 'celltype']]
    df_counts_ = df_counts_.melt(id_vars=['celltype'], value_vars=['Circadian Counts', 'Circadian Counts Unspliced'], var_name='count_type', value_name='count')
    df_counts_.shape
    return


@app.cell
def _():
    def clean_context_names(vec):
        return [s.replace("_", " ") for s in vec]


    def get_condition(vec):
        return [s.split("_")[-1] for s in vec]


    def get_celltype_clean(vec):
        return [" ".join(s.split("_")[:-1]) for s in vec]


    def get_celltype(vec):
        return ["_".join(s.split("_")[:-1]) for s in vec]

    return clean_context_names, get_condition


@app.cell
def _(adata_1):
    context_col = 'celltype_condition'
    context_celltype = adata_1.obs[context_col]
    context_celltype_u = adata_1.obs[context_col].unique()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # results
    """)
    return


@app.cell
def _(
    RUN_SUFFIX,
    adata_1,
    clean_context_names,
    desync_means,
    get_condition,
    pd,
    pickle,
    result_path,
):
    # andrea/cedric set loading removed — the saved Drosophila figure uses only the
    # 'dry' set (_set_type='dry'); the cross-set comparison cells were inline-only.
    nice_set_names = {'dry': 'Dry Run'}
    df_res_dry = pd.read_csv(result_path + f'dry{RUN_SUFFIX}_run.csv', index_col=0)
    df_res_dry['set_type'] = nice_set_names['dry']
    df_res_dry['celltype_family'] = adata_1.obs.celltype_family.loc[df_res_dry.index].values
    df_desync_dry = pd.read_csv(result_path + f'dry{RUN_SUFFIX}_desync_run.csv', index_col=0)
    df_desync_dry['context_names'] = clean_context_names(df_desync_dry['context'])
    df_desync_dry['condition'] = get_condition(df_desync_dry['context'])
    with open(result_path + f'dry{RUN_SUFFIX}_cmodels.pkl', 'rb') as f:
        dry_cmodels = pickle.load(f)
    dry_params = {}
    for _key, cmodel in dry_cmodels.items():
        par = cmodel.get_parameter_dataframe()
        dry_params[_key] = par
    des_means_dry = desync_means(df_desync_dry)
    df_concat = df_res_dry
    for _key in nice_set_names.keys():
        _set_type = nice_set_names[_key]
        mae = df_concat[df_concat['set_type'] == _set_type]['MAE']
        print(f'{_set_type} MAE: {mae.median():.4f} ± {mae.std():.4f}')
    return (
        df_concat,
        df_desync_dry,
        df_res_dry,
        dry_params,
    )


@app.cell
def _(
    celltype_family_map,
    df_desync_dry,
    df_res_dry,
    dry_params,
):
    _set_type = 'dry'
    df_res = df_res_dry
    df_desync = df_desync_dry
    params_inferred = dry_params
    df_desync['celltype'] = df_desync['context'].apply(lambda s: '_'.join(s.split('_')[:-1]))
    df_desync['celltype_family'] = df_desync['celltype'].map(celltype_family_map)
    return (df_res,)


@app.cell
def _(pd):
    # palette = ["black", "orange"]

    human_names = [
        "technical",
        "bio",
        "data",
        "MAE",
    ]

    labels_axis = [
        r"$\sigma_{\text{technical}}$ [h]",
        r"$\sigma_{\text{bio}}$ [h]",
        r"$\sigma_{\text{data}}$ [h]",
        r"MAE [h]",
    ]

    col_names = [
        "Technical_cSTD",
        "Bio_cSTD",
        "Data_cSTD",
        "MAE",
    ]

    my_dict = dict(zip(col_names, labels_axis))
    # make a df with human as index and col_names and labels_axis as columns
    df_labels = pd.DataFrame(
        {"col_name": col_names, "label_axis": labels_axis}, index=human_names
    )
    return


@app.cell
def _(df_res):
    context_u = df_res["context"].unique()
    context = df_res["context"].values
    return context, context_u


@app.cell
def _(context, context_u, np, transform_string):
    organ_celltype_name = np.array([transform_string(s) for s in context_u])
    organs_celltype_name_long = np.array([transform_string(s) for s in context])
    # remove elements with ? in the `name
    organ_celltype_name = [s for s in organ_celltype_name if "?" not in s]
    return


@app.cell
def _():
    # for i, ct in enumerate(context_u):
    #     print(f"\n ct {ct} \n")
    #     ct_mask = context == ct
    #     phases_ct = df_res["pred_phase"].values[ct_mask]
    #     time_ct = df_res["ext_time_hours"].values[ct_mask]
    #     cad_ct = df_res["MAE"].values[ct_mask]
    #     mad = np.median(cad_ct)

    #     fig, ax = sr.plot_phase_polar_population(
    #         phases=phases_ct,
    #         time=time_ct,
    #         show_grid=False,
    #         show_rlabels=False,
    #         title=f"{ct} mad {mad:.2f}h,",
    #         bins=24,
    #         hist_density=False,
    #         inner_ring_size=0.2,
    #         show_legend=False,
    #     )
    #     ax.set_title(f"{organ_celltype_name[i]} - MAE={mad:.2f}h", fontsize=25)
    #     # fig = plt.gcf()
    #     fig.savefig(plot_path + f"histo_{ct}_{set_type}.pdf")
    #     fig.savefig(plot_path + f"histo_{ct}_{set_type}.svg")
    #     plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # cstd baxplots
    """)
    return


@app.cell
def _(clean_context_names, df_res, good_ct, rh):
    df_res["celltype_name"] = clean_context_names(df_res["celltype"])
    df_res_ = df_res[df_res["celltype"].isin(good_ct)]

    df_res_["post_std_h"] = df_res_["post_std_c"] * rh

    condition_map = {
        "CT": "DD",
        "ZT": "LD",
    }

    df_res_["condition2"] = df_res_["condition"].map(condition_map)
    return (df_res_,)


@app.cell
def _(axs, custom_colors, df_res_, fig, sns, sr):
    _ax = axs['E']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_res_, x='celltype', y='post_std_h', hue='condition2', color_col='celltype_family', palette=custom_colors, kind='box', ax=_ax, hue_order=['LD', 'DD'], showfliers=False, xticks_col='celltype_name', rotation='breakline', show_color_legend=False)
    _ax.set_ylabel('sc Posterior cSTD [h]')
    _ax.set_xlabel('')
    sns.despine(ax=_ax)
    fig  # The binary split (Light/Dark)  # The base color category  # Your color dict  # <--- Box mode  # Explicit order ensures Light/Dark logic matches  # kwargs passed to seaborn
    return


@app.cell
def _(clean_context_names, df_concat):
    df_concat["context_names"] = clean_context_names(df_concat["context"])
    return


@app.cell
def _():
    # sns.barplot(data=df_concat, x="context_names", y="MAE", hue="set_type")
    # plt.xticks(rotation=90)

    # plt.ylabel("MAE [h]")
    # plt.legend(title="Gene Set")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # bin cSTD boxplot
    """)
    return


@app.cell
def _(df_res_):
    df_res_["Posterior cSTD bin"] = df_res_.groupby(["context", "ext_time_hours"])[
        "post_std_h"
    ].transform(lambda x: ["high" if v > x.median() else "low" for v in x])
    return


@app.cell
def _(clean_context_names, df_res_):
    df_res_["context_names"] = clean_context_names(df_res_["context"])
    df_res_.head()
    return


@app.cell
def _():
    # ax = axs["D"]
    # ax.clear()
    # sr.plot_dual_layer_hatch(
    #     data=df_res_,
    #     x="context_names",
    #     y="MAE",
    #     hue="Posterior cSTD bin",  # The binary split (Light/Dark)
    #     color_col="celltype_family",  # The base color category
    #     palette=custom_colors,  # Your color dict
    #     kind="box",  # <--- Box mode
    #     ax=ax,
    #     hue_order=[
    #         "high",
    #         "low",
    #     ],  # Explicit order ensures Light/Dark logic matches
    #     showfliers=False,  # kwargs passed to seaborn
    #     # xticks_col="celltype1",
    #     rotation="breakline",
    #     add_pvalues=True,
    # )

    # ax.set_ylabel("AE [h]")
    # ax.get_legend().set_title("Posterior cSTD")

    # fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # save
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

    figurename = "S_FIGURE_DROSO"
    labels_panels_mosaic(axs)

    save_files(fig, figurename, path=_main_path + "plot/FIGURES/")

    # filename = figurename + ".pdf"

    # update_paper_figure(fig, filename)
    fig
    return


if __name__ == "__main__":
    app.run()
