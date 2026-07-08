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
    from scritmo.plot.utils import adjust_polar_text
    plt.rcParams['axes.titleweight'] = 'normal'
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # %reload_ext autoreload
    # Reset title weight to normal
    # If the axis labels (x and y) are also bold, use this:
    plt.rcParams['axes.labelweight'] = 'normal'
    return (
        adjust_polar_text,
        desync_means,
        np,
        os,
        pd,
        pickle,
        plt,
        rh,
        sc,
        sns,
        sr,
        w,
    )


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
    # ─────────────────────────────────────────────────────────────────────────────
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
    WIDTH = 36
    layout = []
    # HEIGHT = 6
    # for y in range(HEIGHT):
    #     if y < 2:
    #         row = ["A"] + ["B"] + ["B"]
    #     elif y < 2:
    #         row = ["D"] + ["E1"] + ["E2"]
    #     elif y == 3:
    #         row = ["D"] + ["E3"] + ["E4"]
    #     elif y > 3:
    #         row = ["F"] + ["G"] + ["H"]
    #     layout.append(row)
    HEIGHT = 8
    for y in range(HEIGHT):
        if y < 2:
            row = ['A'] * 2 + ['B'] * 2 + ['B'] * 2
        elif y < 4:
            row = ['C'] * 2 + ['B'] * 2 + ['B'] * 2
        elif y == 4:
            row = ['D'] * 2 + ['E1'] * 2 + ['E2'] * 2
        elif y == 5:
            row = ['D'] * 2 + ['E3'] * 2 + ['E4'] * 2
        elif y > 3:
            row = ['F'] * 3 + ['G'] * 3
        layout.append(row)
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 15), constrained_layout=True, per_subplot_kw={'A': {'projection': 'polar'}, 'B': {'projection': 'polar'}})
    for _i, (_key, _ax) in enumerate(sorted(axs.items())):
        _label = _key
    # # Force aspect ratio for E panels
    # for key in ["E1", "E2", "E3", "E4"]:
    #     axs[key].set_aspect("equal", adjustable="box")
    # 2. Label the empty axes FIRST
        _ax.text(-0.05, 1.05, _label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')  # You can customize the letter list if keys aren't 'A', 'B', 'C'  # Or string.ascii_uppercase[i]
    return axs, fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # gene plot
    """)
    return


@app.cell
def _(axs, fig, path_params, sr):
    # params_g_ref = sr.Beta(path_params + "cedric_best_FULL.csv")
    # params_g_ref = sr.Beta(path_params + "andrea_best_common.csv")
    params_g_ref = sr.Beta(path_params + 'dry_best.csv')
    ccg = params_g_ref.index
    ccg = ccg[ccg != 'lncRNA:alphagamma-element:CR32865']
    params_g_ref = params_g_ref.loc[ccg, :].copy()
    _ax = axs['A']
    _ax.clear()
    params_g_ref.plot_circular(ax=_ax, adjust_polar=True, fontsize=9, polar_plot_args={'xtick_fontsize': 13})
    fig
    return ccg, params_g_ref


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # means plot
    """)
    return


@app.cell
def _(params_g_ref):
    log_means = params_g_ref.log10_mean
    nonlog_means = 10 ** (log_means)


    # ax = axs["B"]
    # ax.clear()
    # sns.barplot(x=nonlog_means.index, y=nonlog_means.values, ax=ax)
    # ax.set_xticklabels(ax.get_xticklabels(), rotation=90)
    # ax.set_xlabel("Gene")
    # ax.set_ylabel("log10(mean)")
    # ax.set_yscale("log")
    # ax.set_title("log10 Mean Expression")

    # fig
    return


@app.cell
def _(adata_1, np, sc, w):
    adata_1.obs['celltype'] = adata_1.obs.cell_name.copy()
    adata_1.obs['ZTmod'] = adata_1.obs['ZT'].astype(float) % 24
    # adata.layers["spliced"] = adata.layers["counts"].copy()
    adata_1.obs['celltype_condition'] = adata_1.obs['celltype'].astype(str) + '_' + adata_1.obs['condition'].astype(str)
    cellt_cond = adata_1.obs.celltype_condition.values
    cellt_cond_u = np.unique(cellt_cond)
    condition = adata_1.obs.condition.values
    library_size = adata_1.X.sum(axis=1).A1
    adata_1.layers['s_norm'] = sc.pp.normalize_total(adata_1.copy(), inplace=False, target_sum=1)['X']
    adata_1.layers['s_norm_log1p'] = np.log1p(adata_1.layers['s_norm'])
    p_threshold = 0
    min_cells_threshold = int(p_threshold * adata_1.n_obs)  # compute the library size before gene filtering
    sc.pp.filter_genes(adata_1, min_cells=min_cells_threshold)
    true_phase = adata_1.obs['ZT'].astype(float).values * w
    adata_1.obs['true_phase'] = true_phase
    adata_1.obs['ZTmod'] = adata_1.obs['ZT'].astype(float).values % 24
    samples = adata_1.obs['cond_ZT'].values
    samples_u = np.unique(samples)
    counts = library_size
    celltype = adata_1.obs.celltype.values
    celltype_u = np.unique(celltype)
    celltype_family_map = {'DN1a': 'DN1a', 'DN1p': 'DN1p', 'DN1p_AstA': 'DN1p', 'DN1p_CNMa': 'DN1p', 'DN1p_CNMa_AstC': 'DN1p', 'DN1p_Rh7': 'DN1p', 'DN1p_sNPF': 'DN1p', 'DN2': 'DN2', 'DN3': 'DN3', 'DN3_VGlut': 'DN3', 'LN_ITP': 'LN', 'LNd_NPF': 'LNd', 'LNd_Trissin': 'LNd', 'l-LNv': 'LNv', 's-LNv': 'LNv', 'LPN': 'LPN'}
    condition_map = {'CT': 'DD', 'ZT': 'LD'}  # gene filtering threshold: keep genes expressed in at least p_threshold of the cells
    adata_1.obs['celltype_family'] = adata_1.obs['celltype'].map(celltype_family_map)
    adata_1.obs['celltype_family_condition'] = adata_1.obs['celltype_family'].astype(str) + '_' + adata_1.obs['condition'].astype(str)
    adata_1.obs['celltype_family_condition']
    celltypes_condition = adata_1.obs['celltype'].astype(str) + '_' + adata_1.obs['condition'].astype(str)
    adata_1.obs['condition2'] = adata_1.obs['condition'].map(condition_map)
    adata_1.obs['celltypes_condition'] = celltypes_condition  # subtype of DN3, was missing → NaN family → empty bar
    return celltype_family_map, condition_map


@app.cell
def _(adata_1, np):
    # good_ct = np.array(["DN1p_CNMa_AstC", "DN1p_Rh7", "DN1p", "LNd_NPF", "s-LNv"])
    good_ct = np.array(['DN1p_CNMa_AstC', 'DN1p_Rh7', 'LNd_NPF', 's-LNv'])
    good_ct_cond = [f'{ct}_CT' for ct in good_ct] + [f'{ct}_ZT' for ct in good_ct]
    good_ct_mask = adata_1.obs.celltype.isin(good_ct)
    return good_ct, good_ct_cond, good_ct_mask


@app.cell
def _(adata_1, ccg, np):
    ccounts = np.array(adata_1[:, ccg].layers['spliced'].sum(1)).squeeze()
    ccounts_u = np.array(adata_1[:, ccg].layers['unspliced'].sum(1)).squeeze()
    adata_1.obs['Circadian Counts'] = ccounts
    # sns.barplot(data=adata.obs, x="celltype", y="total_counts", hue="celltype")
    # plt.xticks(rotation=90)
    # plt.ylabel("UMI / cell")
    # plt.show()
    # sns.barplot(data=adata.obs, x="celltype", y="Circadian Counts", hue="celltype")
    adata_1.obs['Circadian Counts Unspliced'] = ccounts_u
    return (ccounts,)


@app.cell
def _(ccounts):
    ccounts.mean()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # count lineplot
    """)
    return


@app.cell
def _(adata_1, good_ct_mask):
    # Create the filtered dataframe
    filtered_df = adata_1.obs[good_ct_mask].copy()
    # Drop the categories that are no longer present
    # ax = axs["C"]
    # sns.lineplot(
    #     data=filtered_df,
    #     x="ZTmod",
    #     y="Circadian Counts",
    #     hue="celltype",
    #     ci=None,
    #     ax=ax,
    # )
    # ax.set_xlabel("External time [h]")
    # fig
    filtered_df['celltype'] = filtered_df['celltype'].cat.remove_unused_categories()
    return (filtered_df,)


@app.cell
def _(filtered_df):
    filtered_df["Circadian Counts"].sum()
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

    return clean_context_names, get_celltype, get_celltype_clean, get_condition


@app.cell
def _(adata_1):
    context_col = 'celltype_condition'
    context_celltype = adata_1.obs[context_col]
    context_celltype_u = adata_1.obs[context_col].unique()
    return (context_celltype_u,)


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
    # 'dry' set (set_type_1='dry'); the cross-set comparison cells were inline-only.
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
        set_type = nice_set_names[_key]
        mae = df_concat[df_concat['set_type'] == set_type]['MAE']
        print(f'{set_type} MAE: {mae.median():.4f} ± {mae.std():.4f}')
    return (
        des_means_dry,
        df_concat,
        df_desync_dry,
        df_res_dry,
        dry_params,
        nice_set_names,
    )


@app.cell
def _(df_concat, sns):
    sns.boxplot(data=df_concat, x="set_type", y="MAE", hue="condition", showfliers=False)
    return


@app.cell
def _(celltype_family_map, df_desync_dry, df_res_dry, dry_params):
    set_type_1 = 'dry'
    df_res = df_res_dry
    df_desync = df_desync_dry
    params_inferred = dry_params
    df_desync['celltype'] = df_desync['context'].apply(lambda s: '_'.join(s.split('_')[:-1]))
    df_desync['celltype_family'] = df_desync['celltype'].map(celltype_family_map)
    return df_res, params_inferred, set_type_1


@app.cell
def _(pd):
    # palette = ["black", "orange"]
    human_names = ['technical', 'bio', 'data', 'MAE']
    labels_axis = ['$\\sigma_{\\text{technical}}$ [h]', '$\\sigma_{\\text{bio}}$ [h]', '$\\sigma_{\\text{data}}$ [h]', 'MAE [h]']
    col_names = ['Technical_cSTD', 'Bio_cSTD', 'Data_cSTD', 'MAE']
    my_dict = dict(zip(col_names, labels_axis))
    # make a df with human as index and col_names and labels_axis as columns
    _df_labels = pd.DataFrame({'col_name': col_names, 'label_axis': labels_axis}, index=human_names)
    return


@app.cell
def _(df_res):
    context_u = df_res["context"].unique()
    context = df_res["context"].values
    return context, context_u


@app.cell
def _(adata_1, sns):
    # 1. Define the unique categories
    families_u = adata_1.obs['celltype_family'].unique().tolist()
    # families_u = sorted(adata.obs["celltype_family"].dropna().unique().tolist())
    colors = sns.color_palette('Set2', n_colors=len(families_u)).as_hex()
    # 2. Get 6 distinct colors from a reliable Seaborn palette (e.g., 'colorblind')
    # 3. Create the coherent mapping dictionary
    custom_colors = dict(zip(families_u, colors))
    return (custom_colors,)


@app.cell
def _(custom_colors):
    custom_colors
    return


@app.cell
def _(context, context_u, np):
    # Define a function to perform the transformation
    def transform_string(s):
        parts = s.split("_")
        # Capitalize the first part and join with the rest of the parts with a space
        return parts[0] + " " + " ".join(parts[1:])


    organ_celltype_name = np.array([transform_string(s) for s in context_u])
    organs_celltype_name_long = np.array([transform_string(s) for s in context])
    # remove elements with ? in the `name
    organ_celltype_name = [s for s in organ_celltype_name if "?" not in s]
    return (transform_string,)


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
    # context plot
    """)
    return


@app.cell
def _(
    celltype_family_map,
    context_celltype_u,
    df_res,
    get_celltype,
    get_celltype_clean,
    get_condition,
    params_inferred,
    pd,
):
    from scritmo.ml.utils import get_shift_y, calculate_aposteriori_lambda_y

    ct_subset = context_celltype_u
    params_ccg_ = {k: v for k, v in params_inferred.items() if k in ct_subset}
    df_res_ccg_ = df_res[df_res["context"].isin(ct_subset)].copy()

    # 2. Calculate Scores
    lambda_y = calculate_aposteriori_lambda_y(params_ccg_, scale_factor=1.0, mean_col="a_0")
    # get the phase shifts relative ot the external time
    shift_y = get_shift_y(
        df_res_ccg_["true_phase"].values,
        df_res_ccg_["pred_phase"].values,
        df_res_ccg_["context"].values,
        center=True,
    )


    shift_y = shift_y.loc[ct_subset]
    lambda_y = lambda_y.loc[ct_subset]

    df_polar_plot = pd.DataFrame(
        {
            "shift": -shift_y,
            "lambda": lambda_y,
            "context": ct_subset,
        }
    )

    df_polar_plot["celltype_clean"] = get_celltype_clean(df_polar_plot["context"])
    df_polar_plot["celltype"] = get_celltype(df_polar_plot["context"])
    df_polar_plot["condition"] = get_condition(df_polar_plot["context"])
    df_polar_plot["celltype_family"] = df_polar_plot["celltype"].map(celltype_family_map)


    # sr.polar_plot_shifts(angle=np.pi / 2)
    # # plt.scatter(shift_y, lambda_y_rescaled, s=100)
    # sns.scatterplot(data=df_polar_plot, x="shift", y="lambda", hue="celltype_family", s=200)
    # sr.scatter_with_labels(shift_y, lambda_y, organ_celltype_name, fontsize=8, adjust=True)

    # plt.savefig(plot_path + "context_plot.pdf", dpi=300)
    return (df_polar_plot,)


@app.cell
def _(condition_map, df_polar_plot):
    df_polar_plot["Condition"] = df_polar_plot["condition"].map(condition_map)
    df_polar_plot["Cell-type Family"] = df_polar_plot["celltype_family"]
    return


@app.cell
def _(
    adjust_polar_text,
    axs,
    custom_colors,
    df_polar_plot,
    fig,
    np,
    sns,
    sr,
    transform_string,
):
    _ax = axs['B']
    _ax.clear()
    sr.polar_plot_shifts(angle=1.5 * np.pi, title='', show_radial_grid=False, show_angular_grid=True, ax=_ax)
    sns.scatterplot(data=df_polar_plot, x='shift', y='lambda', hue='Cell-type Family', palette=custom_colors, style='Condition', markers=['D', 'o'], s=50, alpha=0.7, edgecolor='black', ax=_ax)
    for ct in df_polar_plot.celltype:
        mask = df_polar_plot.celltype == ct
        points_to_join = df_polar_plot[mask][['shift', 'lambda']]
        _ax.plot(points_to_join['shift'].values, points_to_join['lambda'].values, color='gray', alpha=0.5, linewidth=1, zorder=0, linestyle='dotted')
    _df_labels = df_polar_plot[df_polar_plot['condition'] == 'CT']
    _df_labels['celltype_name'] = _df_labels['celltype'].map(lambda s: transform_string(s))
    adjust_polar_text(df=_df_labels, theta_col='shift', r_col='lambda', label_col='celltype_name', ax=_ax, expand_points=(2, 2), arrowprops=dict(arrowstyle='-', color='black', lw=0.5), fontsize=11)
    _ax.set_xlabel('')
    _ax.set_ylabel('')
    _ax.legend(fontsize=10, title_fontsize=13)
    # # annotate only the CT part
    # for i, ct in enumerate(context_u):
    #     if "_ZT" not in ct:
    #         df_ = df_polar_plot.loc[ct]
    #         ax.text(
    #             df_["shift"],
    #             df_["lambda"],
    #             df_["celltype_clean"],
    #             fontsize=8,
    #             ha="center",
    #             va="center",
    #             zorder=10,
    #         )
    fig  # dotted line  # Push hard away from points  # force_text=(1.0, 1.0),  # Nudge text away from overlaps  # , loc="lower right")
    return


@app.cell
def _(df_polar_plot, rh):
    df_collapsed = (
        df_polar_plot.pivot_table(
            index=["celltype", "celltype_clean", "celltype_family"],
            columns="condition",
            values="shift",
            aggfunc="first",  # handles any potential duplicates
        )
        .assign(**{"delta shift": lambda x: x["ZT"] - x["CT"]})
        .reset_index()[["celltype", "celltype_clean", "celltype_family", "delta shift"]]
    )
    df_collapsed["delta_shift_h"] = df_collapsed["delta shift"] * rh
    df_collapsed
    return (df_collapsed,)


@app.cell
def _(custom_colors, df_collapsed, plt, sns):
    sns.barplot(
        data=df_collapsed,
        x="celltype",
        y="delta_shift_h",
        hue="celltype_family",
        palette=custom_colors,
    )

    plt.ylabel("Phase Shift (ZT - CT) [h]")
    plt.xticks(rotation=90)
    return


@app.cell
def _(custom_colors, df_collapsed, good_ct, plt, sns):
    mask_goodct = df_collapsed.celltype.isin(good_ct)

    sns.barplot(
        data=df_collapsed[mask_goodct],
        x="celltype",
        y="delta_shift_h",
        hue="celltype_family",
        palette=custom_colors,
    )

    plt.ylabel("Phase Shift (ZT - CT) [h]")
    plt.xticks(rotation=90)
    return


@app.cell
def _():
    # NOTE: this was a ZT-only polar phase-shift scatter targeting axs["D"]. In the
    # origin notebook it was commented out (panel D holds the cartesian s-LNv scatter
    # built below, and "D" is NOT a polar axis in the mosaic — only A and B are).
    # The marimo conversion accidentally revived it, which crashed because
    # sr.polar_plot_shifts() calls ax.set_theta_zero_location() on a non-polar Axes.
    # The active polar phase-shift scatter lives on axs["B"] above.
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # gene phase shifts
    """)
    return


@app.cell
def _():
    # mask_ct = df_res.celltype == "DN1p_Rh7"
    # mask_time = df_res.ext_time_hours == 10.0
    # mask_ZT = df_res.condition == "ZT"
    # mask_CT = df_res.condition == "CT"
    # mask_ZT = mask_ct & mask_time & mask_ZT
    # mask_CT = mask_ct & mask_time & mask_CT

    # print(mask_ZT.sum())
    # print(mask_CT.sum())

    # phases_ZT = df_res["pred_phase"][mask_ZT].values
    # phases_CT = df_res["pred_phase"][mask_CT].values

    # sns.kdeplot(phases_ZT, alpha=0.5, label="ZT")
    # sns.kdeplot(phases_CT, alpha=0.5, label="CT")
    # plt.legend()


    # df_res.head()
    return


@app.cell
def _(np, plt, sns):
    def plot_celltype_scatter(df_res, ctp, ax=None, legend=True):
        # NB: use the `ax` parameter, NOT `_ax` — marimo rewrites underscore-prefixed
        # names as cell-private, which mangles them inside a function body and crashes.
        if ax is None:
            ax = plt.gca()
        df_ = df_res[df_res.celltype == ctp].copy()
        jitter = 0.2
        jitter_v = np.random.randn(df_.shape[0]) * jitter
        df_['ext_time_jitter'] = df_['ext_time_hours'] + jitter_v
        sns.scatterplot(x='ext_time_jitter', y='pred_phase_h', hue='condition2', alpha=0.7, data=df_, ax=ax)
        ax.set_title(f'{ctp}')
        ax.set_xlabel('External Time [h]')
        ax.set_ylabel('Inferred Phase [h]')
        ax.legend(title='Condition')
        if not legend:
            ax.legend_.remove()
        return ax  # size="post_std_c",

    return (plot_celltype_scatter,)


@app.cell
def _(condition_map, df_res):
    df_res["condition2"] = df_res["condition"].map(condition_map)
    df_res
    return


@app.cell
def _(good_ct):
    good_ct
    return


@app.cell
def _(axs, df_res, fig, plot_celltype_scatter):
    _ax = axs['C']
    _ax.clear()
    plot_celltype_scatter(df_res, 'DN1p_Rh7', ax=_ax)
    _ax = axs['D']
    _ax.clear()
    plot_celltype_scatter(df_res, 's-LNv', ax=_ax, legend=False)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Panel E
    """)
    return


@app.cell
def _(np, plt, sr):
    def double_circadian_plot(adata, phase, g, celltype, n_bins=None, s=50, ax=None, alpha=0.5, legend=True, ax_labels=True):
        celltype_mask = adata.obs['celltype'] == celltype
        print(f'Number of cells in {celltype}: {np.sum(celltype_mask)}')
        adata = adata[celltype_mask]
        phase = phase[celltype_mask]
        LD_mask = adata.obs['condition2'] == 'LD'
        DD_mask = adata.obs['condition2'] == 'DD'
        # use the `ax` parameter, NOT `_ax` (marimo mangles underscore names in functions)
        if ax is None:
            fig, ax = plt.subplots()
        sr.plot_circadian_data(adata=adata[LD_mask], phis=phase[LD_mask], g=g, layer='s_norm', n_bins=n_bins, s=s, label='LD', ax=ax, c='tab:orange', alpha=alpha)
        sr.plot_circadian_data(adata=adata[DD_mask], phis=phase[DD_mask], g=g, layer='s_norm', n_bins=n_bins, s=s, label='DD', ax=ax, c='tab:blue', alpha=alpha)
        title = f'Gene: {g}'
        if celltype is not None:
            title = title + f', {celltype}'
        ax.set_title(title)
        ax.legend(title='Condition')
        if not legend:
            ax.legend_.remove()
        ax.set_xlabel('Binned Inferred Phase [h]')
        ax.set_ylabel('Binned Normalized Expression')
        if not ax_labels:
            ax.set_xlabel('')
            ax.set_ylabel('')
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.1e}'))
        ax.tick_params(axis='y', labelsize=8, rotation=45)

    return (double_circadian_plot,)


@app.cell
def _(adata_1, ccg, df_res, double_circadian_plot, np, plt):
    _good_g_2_show = ['Argk1', 'vri', 'chn', 'tim']
    pred_phase = df_res['pred_phase'].loc[adata_1.obs.index].values
    ct1, ct2 = ('DN1p_Rh7', 's-LNv')
    g = np.random.choice(ccg)
    figg, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    double_circadian_plot(adata=adata_1, phase=pred_phase, g=g, celltype=ct1, n_bins=6, s=20, ax=ax1, alpha=0.8)
    double_circadian_plot(adata=adata_1, phase=pred_phase, g=g, celltype=ct2, n_bins=6, s=20, ax=ax2, alpha=0.8, ax_labels=False)
    return ct1, ct2, pred_phase


@app.cell
def _(adata_1, axs, ct1, ct2, double_circadian_plot, fig, pred_phase):
    gene = 'tim'
    _ax = axs['E1']
    _ax.clear()
    double_circadian_plot(adata=adata_1, phase=pred_phase, g=gene, celltype=ct1, n_bins=6, s=20, ax=_ax, alpha=0.8, legend=True, ax_labels=True)
    _ax = axs['E2']
    _ax.clear()
    double_circadian_plot(adata=adata_1, phase=pred_phase, g=gene, celltype=ct2, n_bins=6, s=20, ax=_ax, alpha=0.8, legend=False, ax_labels=False)
    _ax.set_xlabel('Binned Inferred Phase [h]')
    gene = 'Clk'
    _ax = axs['E3']
    _ax.clear()
    double_circadian_plot(adata=adata_1, phase=pred_phase, g=gene, celltype=ct1, n_bins=6, s=20, ax=_ax, alpha=0.8, legend=False, ax_labels=False)
    _ax.set_xlabel('Binned Inferred Phase [h]')
    _ax = axs['E4']
    _ax.clear()
    double_circadian_plot(adata=adata_1, phase=pred_phase, g=gene, celltype=ct2, n_bins=6, s=20, ax=_ax, alpha=0.8, legend=False, ax_labels=False)
    _ax.set_xlabel('Binned Inferred Phase [h]')
    fig
    return


@app.cell
def _():
    # CT = "s-LNv"


    # for i, gene in enumerate(good_g_2_show):
    #     ax = axs[f"G{i+1}"]
    #     ax.clear()

    #     double_circadian_plot(
    #         adata=adata,
    #         phase=pred_phase,
    #         g=gene,
    #         n_bins=6,
    #         s=20,
    #         ax=ax,
    #         alpha=0.8,
    #         celltype=CT,
    #     )
    #     ax.set_xlabel("")
    #     if i + 1 == 1:
    #         ax.set_ylabel("Normalized expression")
    #         ax.legend(fontsize=8, title_fontsize=10)
    #         ax.set_xlabel("Binned Inferred Phase [h]")
    #     else:
    #         ax.set_ylabel("")
    #         ax.legend_.remove()
    # # fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MAE baxplots
    """)
    return


@app.cell
def _(clean_context_names, df_res, good_ct):
    df_res["celltype_name"] = clean_context_names(df_res["celltype"])
    df_res_ = df_res[df_res["celltype"].isin(good_ct)]
    return (df_res_,)


@app.cell
def _():
    # ax = axs["E"]
    # ax.clear()

    # sns.boxplot(
    #     data=df_res_, x="celltype", y="MAE", hue="condition", showfliers=False, ax=ax
    # )
    # ax.set_xticklabels(ax.get_xticklabels(), rotation=45)
    # ax.set_ylabel("MAE [h]")
    # ax.set_xlabel("")
    # fig
    return


@app.cell
def _(axs, custom_colors, df_res_, fig, sr):
    _ax = axs['F']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_res_, x='celltype', y='MAE', hue='condition2', color_col='celltype_family', palette=custom_colors, kind='box', ax=_ax, hue_order=['LD', 'DD'], showfliers=False, xticks_col='celltype_name', rotation=30, show_color_legend=False)
    _ax.set_ylabel('AE [h]')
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
    # Sigma Bio
    """)
    return


@app.cell
def _():
    custom_palette = {
        "Technical": "#7f8c8d",  # Muted cool grey
        "Bio": "#c83322",  # Vibrant but soft green
        "Data": "#f1ed0f",  # Warm amber/yellow
    }
    return


@app.cell
def _(des_means_dry):
    des_means_dict = {}
    des_means_dict["dry"] = des_means_dry
    return (des_means_dict,)


@app.cell
def _():
    oredered_ctc = [
        "DN1p CNMa AstC CT",
        "DN1p CNMa AstC ZT",
        "DN1p CT",
        "DN1p ZT",
        "DN1p Rh7 CT",
        "DN1p Rh7 ZT",
        "LNd NPF CT",
        "LNd NPF ZT",
        "s-LNv CT",
        "s-LNv ZT",
    ]
    return


@app.cell
def _(clean_context_names, des_means_dict, good_ct_cond, nice_set_names):
    des_long_dict = {}
    for _i, st in enumerate(nice_set_names.keys()):
        des_means = des_means_dict[st].copy()
        des_means['context_names'] = clean_context_names(des_means.index)
        des_means_long = des_means.reset_index().melt(id_vars=['context_names', 'condition', 'ct'], value_vars=['Technical_cSTD', 'Bio_cSTD', 'Data_cSTD'], var_name='metric', value_name='value')
        des_means_long['context'] = des_means_long['ct']
        des_means_long = des_means_long[des_means_long['context'].isin(good_ct_cond)].copy()
        des_means_long['metric'] = des_means_long['metric'].map({'Technical_cSTD': 'Technical', 'Bio_cSTD': 'Bio', 'Data_cSTD': 'Data'})  # des_means["ct"] = des_means.index
        des_long_dict[st] = des_means_long  # Melt the first 3 columns (Technical_cSTD, Bio_cSTD, Data_cSTD) to long format
    return (des_means,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## the plot
    """)
    return


@app.cell
def _(condition_map, des_means):
    des_means["condition2"] = des_means["condition"].map(condition_map)
    des_means
    return


@app.cell
def _(set_type_1):
    set_type_1
    return


@app.cell
def _(
    axs,
    celltype_family_map,
    clean_context_names,
    condition_map,
    custom_colors,
    des_means_dict,
    fig,
    good_ct,
    set_type_1,
    sr,
):
    _ax = axs['G']
    _ax.clear()
    sigma_bio_errorbars = False
    des_means_1 = des_means_dict[set_type_1].copy()
    des_means_1['context'] = des_means_1.index
    des_means_1['context_names'] = clean_context_names(des_means_1.index)
    des_means_1['celltype'] = des_means_1['context'].apply(lambda s: '_'.join(s.split('_')[:-1]))
    des_means_1['celltype_names'] = des_means_1['context_names'].apply(lambda s: ' '.join(s.split(' ')[:-1]))
    des_means_1['celltype_family'] = des_means_1['celltype'].map(celltype_family_map)
    good_ct_desync = [ct for ct in good_ct if ct != 'DN1p']
    des_means_1 = des_means_1[des_means_1['celltype'].isin(good_ct_desync)].copy()
    des_means_1['condition2'] = des_means_1['condition'].map(condition_map)
    sr.plot_dual_layer_hatch(data=des_means_1, x='celltype_names', y='Bio_cSTD', hue='condition2', color_col='celltype_family', palette=custom_colors, kind='bar', ax=_ax, hue_order=['LD', 'DD'], rotation=30, show_color_legend=False)
    _ax.set_ylabel('$\\sigma_{\\text{bio}}$ [h]')
    if sigma_bio_errorbars:
        for _i, bar in enumerate(_ax.patches):
            if _i < len(des_means_1):
                _ax.errorbar(bar.get_x() + bar.get_width() / 2, bar.get_height(), yerr=des_means_1['Bio_cSTD_SE'].iloc[_i], fmt='none', c='black', capsize=3)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # save
    """)
    return


@app.cell
def _(axs):
    for _i, (_key, _ax) in enumerate(sorted(axs.items())):
        if 'E' not in _key:  # You can customize the letter list if keys aren't 'A', 'B', 'C'
            _label = _key
            _ax.text(-0.05, 1.05, _label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')  # Or string.ascii_uppercase[i]
        elif _key == 'E1':
            _ax.text(-0.05, 1.05, 'E', transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')
    return


@app.cell
def _(axs, fig, os):
    import sys as _sys
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    path_felix = _main_path + 'plot/felix_presentation/DROSO/'
    os.makedirs(path_felix, exist_ok=True)
    label_texts = []
    for _key, _ax in axs.items():
        for txt in _ax.texts:
            if txt.get_fontweight() == 'bold' and txt.get_fontsize() == 20:
                txt.set_visible(False)
                label_texts.append(txt)
    for _key, _ax in axs.items():
        if _key.startswith('L'):
            continue
        for a in axs.values():
            a.set_visible(False)
        _ax.set_visible(True)
        fig.savefig(os.path.join(path_felix, f'panel_{_key}.png'), dpi=300, bbox_inches='tight', pad_inches=0.15, facecolor=fig.get_facecolor())
        print(f'Saved panel_{_key}.png')
    for a in axs.values():
        a.set_visible(True)
    for txt in label_texts:
        txt.set_visible(True)
    return


@app.cell
def _(fig):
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

    figurename = "FIGURE_DROSO"

    # labels_panels_mosaic(axs)
    # labels_panels_mosaic(axs, unbold=False)
    save_files(fig, figurename, path=_main_path + "plot/FIGURES/")
    filename = figurename + ".pdf"

    # update_paper_figure(fig, filename)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # scatter plots
    """)
    return


@app.cell
def _():
    # n_bins = 6
    # alpha = 0.6

    # for g in ["Thor", "Hug", "CG16812", "Pal1"]:
    #     # for g in params_g_ref.index:
    #     # double plot side by side
    #     figg, (ax_1, ax_2) = plt.subplots(1, 2, figsize=(12, 5))

    #     double_circadian_plot(
    #         adata=adata,
    #         phase=true_phase,
    #         g=g,
    #         n_bins=n_bins,
    #         s=50,
    #         ax=ax_1,
    #         alpha=alpha,
    #         celltype="s-LNv",
    #     )
    #     ax_1.set_xlabel(f"External phase [h]")
    #     double_circadian_plot(
    #         adata=adata,
    #         phase=pred_phase,
    #         g=g,
    #         n_bins=n_bins,
    #         s=50,
    #         ax=ax_2,
    #         alpha=alpha,
    #         celltype="s-LNv",
    #     )
    #     ax_2.set_xlabel(f"Predicted phase [h]")
    return


@app.cell
def _():
    _good_g_2_show = ['Argk1', 'vri', 'chn', 'tim']
    return


@app.cell
def _():
    # n_bins = 6
    # alpha = 0.6
    # CT = "DN1p_Rh7"

    # # for g in ["tim", "per", "vri", "Clk"]:
    # for g in params_g_ref.index:
    #     # double plot side by side
    #     figg, (ax_1, ax_2) = plt.subplots(1, 2, figsize=(12, 5))

    #     double_circadian_plot(
    #         adata=adata,
    #         phase=true_phase,
    #         g=g,
    #         n_bins=n_bins,
    #         s=50,
    #         ax=ax_1,
    #         alpha=alpha,
    #         celltype=CT,
    #     )
    #     ax_1.set_xlabel(f"External phase [h]")

    #     double_circadian_plot(
    #         adata=adata,
    #         phase=pred_phase,
    #         g=g,
    #         n_bins=n_bins,
    #         s=50,
    #         ax=ax_2,
    #         alpha=alpha,
    #         celltype=CT,
    #     )
    #     ax_2.set_xlabel(f"Predicted phase [h]")
    return


if __name__ == "__main__":
    app.run()
