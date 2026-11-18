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
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # %reload_ext autoreload
    from scritmo.ml.analysis_utils import desync_means

    return desync_means, np, os, pd, pickle, plt, rh, sc, sr, w


@app.cell
def _():
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as main_path

    data_path = main_path + "data/"
    plot_path = main_path + "plot/separate/"
    result_path = main_path + "results/separate/"
    # ===== result-variant switches (which inference run to load) =====
    # SOFT=True  -> soft Von-Mises phi_g prior (k_beta=2);  False -> hard-fixed run
    # KILL_AMPS=False (standard) keeps template amplitudes;  True -> old kill_amps run
    SOFT = True
    KILL_AMPS = False
    RUN_SUFFIX = ("_soft" if SOFT else "") + ("" if KILL_AMPS else "_nokillamps")
    return RUN_SUFFIX, data_path, main_path, result_path


@app.cell
def _(data_path, sc):
    adata = sc.read_h5ad(data_path + "MEGA_data2.h5ad")
    # remove "?" from celltype annotations
    adata = adata[adata.obs["new_celltype"] != "?"]
    adata = adata[~adata.obs["new_celltype"].str.contains("NK")].copy()
    print(adata.shape)
    # Remove cells with duplicated obs_names (index)
    adata = adata[~adata.obs.index.duplicated(keep=False)].copy()
    print(f"After removing duplicated obs_names: {adata.shape}")

    adata = adata[adata.obs.new_celltype != "?"].copy()
    return (adata,)


@app.cell
def _(adata, np, sr, w):
    _ccg = np.intersect1d(sr.ccg, adata.var_names)
    # print median number of UMI
    print('number of cells ', adata.n_obs)
    print('median counts per cell ', np.median(adata.obs.n_counts))
    ccounts = np.array(adata[:, _ccg].layers['spliced'].sum(1)).squeeze()
    zero_cc = np.where(ccounts == 0)[0]
    # cells with zero ccounts
    print(f'Number of cells with zero counts: {len(zero_cc)}')
    print(f'Number of cells with >1 ccounts: {np.sum(ccounts > 1)}')
    ext_phase = adata.obs.ZTmod.values * w
    # filter out zero ccg cells
    # adata = adata[ccounts > 0, :].copy()
    ccounts = ccounts[ccounts > 0]
    return


@app.cell
def _(data_path, sr):
    # params_g_ref = cr.get_ccg_pars()
    params_g_ref = sr.Beta(data_path + 'params_g/ccg_zhang_context.csv')
    _ccg = params_g_ref.index
    params_g_ref = params_g_ref.loc[_ccg, :].copy()
    return


@app.cell
def _(adata, np):
    celltypes = adata.obs["new_celltype"].values
    ctu = np.unique(celltypes)
    return


@app.cell
def _(adata):
    adata.obs.new_celltype.value_counts()
    return


@app.cell
def _(plt):
    layout = [['A'] * 3 + ['B'] * 3, ['C'] * 3 + ['D'] * 3, ['E'] * 2 + ['F'] * 2 + ['G'] * 2]
    # Implementation
    # fig, axd = plt.subplot_mosaic(layout, constrained_layout=True, figsize=(12, 8))
    fig, axs = plt.subplot_mosaic(layout, figsize=(12, 12), constrained_layout=True, per_subplot_kw={'E': {'projection': 'polar'}, 'F': {'projection': 'polar'}})
    return axs, fig


@app.function
def clean_context_names(vec):
    return [s.replace("_", " ") for s in vec]


@app.cell
def _(adata):
    context_col = "organ_ncelltype"
    context_celltype = adata.obs[context_col]
    context_celltype_u = adata.obs[context_col].unique()
    return


@app.function
def get_celltype(context):
    return " ".join(context.split("_")[1:])


@app.cell
def _(RUN_SUFFIX, desync_means, pd, pickle, result_path):
    nice_set_names = {'ccg': 'Core Clock genes', 'big': 'Enlarged Set', 'zero': 'No-training'}
    df_res_ccg = pd.read_csv(result_path + f'ccg{RUN_SUFFIX}_run.csv', index_col=0)
    df_res_ccg['set_type'] = nice_set_names['ccg']
    df_desync_ccg = pd.read_csv(result_path + f'ccg{RUN_SUFFIX}_desync_run.csv', index_col=0)
    df_desync_ccg['context_names'] = clean_context_names(df_desync_ccg['context'])
    with open(result_path + f'params_ccg{RUN_SUFFIX}.pkl', 'rb') as _f:
        params_ccg = pickle.load(_f)
    # ccg
    des_means_ccg = desync_means(df_desync_ccg)
    df_res_big = pd.read_csv(result_path + f'big{RUN_SUFFIX}_run.csv', index_col=0)
    df_res_big['set_type'] = nice_set_names['big']
    df_desync_big = pd.read_csv(result_path + f'big{RUN_SUFFIX}_desync_run.csv', index_col=0)
    df_desync_big['context_names'] = clean_context_names(df_desync_big['context'])
    with open(result_path + f'params_big{RUN_SUFFIX}.pkl', 'rb') as _f:
        params_big = pickle.load(_f)
    des_means_big = desync_means(df_desync_big)
    # big
    df_res_zero = pd.read_csv(result_path + f'zero_run.csv', index_col=0)
    df_res_zero['set_type'] = nice_set_names['zero']
    df_desync_zero = pd.read_csv(result_path + f'zero_desync_run.csv', index_col=0)
    df_desync_zero['context_names'] = clean_context_names(df_desync_zero['context'])
    with open(result_path + f'params_zero.pkl', 'rb') as _f:
        params_zero = pickle.load(_f)
    des_means_zero = desync_means(df_desync_zero)
    _df_list = []
    # zero
    _df_list.append(df_res_ccg)
    _df_list.append(df_res_big)
    df_concat = pd.concat(_df_list, axis=0)
    des_means_dict = {'ccg': des_means_ccg, 'big': des_means_big}
    df_concat['context_names'] = clean_context_names(df_concat['context'])
    # concatenate dataframes for the set comparison
    # df_list.append(df_res_zero)
    df_concat['celltype1'] = df_concat['context'].apply(get_celltype)  # "zero": des_means_zero,
    return (df_concat,)


@app.cell
def _(df_concat):
    df_concat["celltype1"]
    return


@app.cell
def _(RUN_SUFFIX, pd, pickle, result_path):
    set_type = 'big'
    df_res = pd.read_csv(result_path + f'{set_type}{RUN_SUFFIX}_run.csv', index_col=0)
    # load files
    df_desync = pd.read_csv(result_path + f'{set_type}{RUN_SUFFIX}_desync_run.csv', index_col=0)
    with open(result_path + f'params_{set_type}{RUN_SUFFIX}.pkl', 'rb') as _f:
        params_inferred = pickle.load(_f)
    df_res['context_names'] = clean_context_names(df_res['context'])
    df_desync['context_names'] = clean_context_names(df_desync['context'])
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
def _(np):
    good_ct = np.array(
        [
            "AORTA_Fibroblast",
            "AORTA_Smc",
            # "AORTA_Macrophage",
            # "AORTA_Endothelial",
            "LIVER_Hepatocyte",
            "SKIN_Fibroblast",
            "SKIN_Lyve+_Macrophage",
        ]
    )
    return (good_ct,)


@app.cell
def _(plt):
    plt.rcParams["axes.titleweight"] = "normal"
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # seq. depth
    """)
    return


@app.cell
def _():
    organ_colors = {
        "AORTA": "#e41a1c",  # Set1 Red
        "LIVER": "#4daf4a",  # Set1 Green
        "SKIN": "#377eb8",  # Set1 Blue
    }
    return (organ_colors,)


@app.cell
def _(adata):
    adata.obs["new_celltype2"].unique()
    return


@app.cell
def _(adata, axs, good_ct, organ_colors, sr):
    _ax = axs['A']
    _ax.clear()
    adata.obs['new_celltype2'] = adata.obs['new_celltype2'].astype(str)
    adata.obs['organ_ncelltype'] = adata.obs['organ_ncelltype'].astype(str)
    mm = adata.obs['new_celltype2'] == 'Lyve+ Macrophage'
    adata.obs['new_celltype2'][mm] = 'Lyve1+ Mac'
    sr.plot_dual_layer_hatch(data=adata.obs[adata.obs.organ_ncelltype.isin(good_ct)], x='organ_ncelltype', y='s_counts', hue='organ_ncelltype', color_col='organ', palette=organ_colors, kind='box', ax=_ax, xticks_col='new_celltype2', rotation='breakline', add_pvalues=False, hatch_density='', showfliers=False, remove_hatch_legend=True)
    _ax.set_yscale('log')
    _ax.set_ylabel('Seq. depth (UMI/cell)')  # The base color category  # Your color dict
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # integrated MAE plots
    """)
    return


@app.cell
def _(df_res, rh):
    df_res["post_std_h"] = df_res["post_std_c"] * rh

    df_res["celltype1"] = [" ".join(x.split("_")[1:]) for x in df_res["context"]]
    df_res["celltype1"] = [
        "Lyve1+ Mac" if x == "Lyve+ Macrophage" else x for x in df_res["celltype1"]
    ]
    return


@app.cell
def _(np, sr):
    def plot_integrated_col(ax, df_res, col, x=None):
        if x is None:
            x = np.linspace(0, 12, 100)
        for ct in df_res['context_names'].unique():
            mask = df_res['context_names'] == ct
            error = df_res[col][mask].values
            y = sr.integrated_histo(v=error, tr_vec=x)
            ax.plot(x, y, label=ct)
            ax.legend()

    return


@app.cell
def _(df_concat, rh):
    # dict that maps Core Clock genes" to "Clock-Reference" and "Enlarged Set" to "Extended-Set"
    map_set_names = {
        "Core Clock genes": "Clock-Reference",
        "Enlarged Set": "Extended-Set",
    }

    map_organ_names = {
        "Aorta": "Auberbach et al., Aorta",
        "Liver": "Droin et al., Liver",
        "Skin": "Duan et al., Skin",
    }

    # map the organ_colors keys as well to the new names
    organ_colors_2 = {
        "Auberbach et al., Aorta": "#e41a1c",  # Set1 Red
        "Droin et al., Liver": "#4daf4a",  # Set1 Green
        "Duan et al., Skin": "#377eb8",  # Set1 Blue
    }

    df_concat["set_type2"] = df_concat["set_type"].map(map_set_names)
    df_concat["organ2"] = df_concat["organ"].map(map_organ_names)
    df_concat["post_std_h"] = df_concat["post_std_c"] * rh

    df_concat["celltype1"] = [" ".join(x.split("_")[1:]) for x in df_concat["context"]]
    df_concat["celltype1"] = [
        "Lyve1+ Mac" if x == "Lyve+ Macrophage" else x for x in df_concat["celltype1"]
    ]
    return


@app.cell
def _():
    # ax = axs["B"]
    # ax.clear()

    # col = "MAE"


    # plot_integrated_col(ax, df_res[df_res["context"].isin(good_ct)], col="MAE")
    # ax.set_xlabel("Threshold [h]")
    # ax.set_ylabel("AE Integrated Density")
    return


@app.cell
def _(axs, df_concat, fig, good_ct, organ_colors, sr):
    _ax = axs['B']
    _ax.clear()
    df_concat_1 = df_concat[df_concat.context.isin(good_ct)].copy()
    sr.plot_dual_layer_hatch(data=df_concat_1, x='context', y='post_std_h', hue='set_type2', color_col='organ', palette=organ_colors, kind='box', ax=_ax, showfliers=False, xticks_col='celltype1', rotation='breakline', show_color_legend=False)
    _ax.set_ylabel('Posterior cSTD [h]')
    fig
    return (df_concat_1,)


@app.cell
def _():
    # ax = axs["C"]
    # ax.clear()

    # col = "post_std_h"
    # x = np.linspace(0, 6, 100)


    # plot_integrated_col(ax, df_res[df_res["context"].isin(good_ct)], col=col, x=x)
    # ax.set_xlabel("Threshold [h]")
    # ax.set_ylabel("Posterior cSTD Integrated Density")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # posterior STD plots
    """)
    return


@app.cell
def _(df_res, rh):
    df_res["post_std_h"] = df_res.post_std_c * rh
    # df_res["Posterior cSTD bin"] = "high"
    df_res["Posterior cSTD bin"] = df_res.groupby(["context", "ext_time_hours"])[
        "post_std_h"
    ].transform(lambda x: ["high" if v > x.median() else "low" for v in x])
    # df_res["Posterior cSTD bin"] = df_res.groupby(["context"])["post_std_h"].transform(
    #     lambda x: ["high" if v > x.median() else "low" for v in x]
    # )
    return


@app.cell
def _(axs, df_res, good_ct, organ_colors, sr):
    _ax = axs['C']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_res[df_res.context.isin(good_ct)], x='context_names', y='MAE', hue='Posterior cSTD bin', color_col='organ', palette=organ_colors, kind='box', ax=_ax, hue_order=['high', 'low'], showfliers=False, xticks_col='celltype1', rotation='breakline', add_pvalues=True)
    _ax.set_ylabel('AE [h]')
    _ax.get_legend().set_title('Posterior cSTD')  # The binary split (Light/Dark)  # The base color category  # Your color dict  # <--- Box mode  # Explicit order ensures Light/Dark logic matches  # kwargs passed to seaborn
    return


@app.cell
def _(adata, df_res):
    df_res["counts"] = adata[df_res.index].obs["total_counts"]
    return


@app.cell
def _(df_res):
    df_res["Counts bin"] = df_res.groupby(["context", "ext_time_hours"])[
        "counts"
    ].transform(lambda x: ["high" if v > x.median() else "low" for v in x])
    return


@app.cell
def _(axs, df_res, good_ct, organ_colors, sr):
    _ax = axs['D']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_res[df_res.context.isin(good_ct)], x='context_names', y='MAE', hue='Counts bin', color_col='organ', palette=organ_colors, kind='box', ax=_ax, hue_order=['high', 'low'], showfliers=False, xticks_col='celltype1', rotation='breakline', add_pvalues=True)
    _ax.set_ylabel('AE [h]')
    _ax.get_legend().set_title('Library size')  # The binary split (Light/Dark)  # The base color category  # Your color dict  # <--- Box mode  # Explicit order ensures Light/Dark logic matches  # kwargs passed to seaborn
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Histos
    """)
    return


@app.cell
def _(df_res):
    celltype = ["_".join(string.split("_")[1:]) for string in df_res["context"]]
    df_res["celltype"] = celltype
    context_u = df_res["context"].unique()
    context = df_res["context"].values
    return context, context_u


@app.cell
def _(context, context_u, np):
    # Define a function to perform the transformation
    def transform_string(s):
        parts = s.split("_")
        # Capitalize the first part and join with the rest of the parts with a space
        return parts[0].capitalize() + " " + " ".join(parts[1:])


    organ_celltype_name = np.array([transform_string(s) for s in context_u])
    organs_celltype_name_long = np.array([transform_string(s) for s in context])
    # remove elements with ? in the `name
    organ_celltype_name = [s for s in organ_celltype_name if "?" not in s]
    return


@app.cell
def _():
    # def hist_plot_mosaic(
    #     ax_dict,
    #     letter,
    #     ct,
    #     set_type,
    #     xtick_fontsize=15,
    #     title_fontisize=15,
    #     title=None,
    #     show_legend=False,
    #     n_phase_ticks=6,
    #     df=df_concat,
    # ):
    #     ct_mask = context_list == ct
    #     st_mask = set_type_list == set_type
    #     mask = ct_mask & st_mask
    #     print(mask.sum())
    #     organ = ct.split("_")[0].capitalize()
    #     celltype = " ".join(ct.split("_")[1:])
    #     phases_ct = df["pred_phase"].values[mask]
    #     time_ct = df["ext_time_hours"].values[mask]
    #     cad_ct = df["MAE"].values[mask]
    #     mad = np.median(cad_ct)
    #     ax = ax_dict[letter]
    #     if title is None:
    #         title = f"{set_type} - MAE {mad:.2f}h"
    #     elif title is "add_info":
    #         title = f"{organ} {celltype}\n{set_type} - MAE {mad:.2f}h"

    #     _, _ = sr.plot_phase_polar_population(
    #         phases=phases_ct,
    #         time=time_ct,
    #         show_grid=False,
    #         show_rlabels=False,
    #         title=title,
    #         bins=24,
    #         hist_density=False,
    #         inner_ring_size=0.2,
    #         show_legend=show_legend,
    #         xtick_fontsize=xtick_fontsize,
    #         ax=ax,
    #         n_phase_ticks=n_phase_ticks,
    #     )
    #     ax.set_title(ax.get_title(), fontsize=title_fontisize)

    # # hist_plot_mosaic(
    # #     ax_dict=axs,
    # #     letter="A",
    # #     ct="LIVER_Hepatocyte",
    # #     set_type="Core Clock genes",
    # #     title_fontisize=12,
    # #     xtick_fontsize=15,
    # #     title="add_info",
    # #     show_legend=True,
    # #     n_phase_ticks=6,
    # # )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # histograms for binned cstd
    """)
    return


@app.cell
def _(df_res):
    df_res["Posterior cSTD bin"]
    df_res.head()
    return


@app.cell
def _(np, sr):
    def plot_phase_polar_population_strat(df, ct, val, ax, strat_col='Posterior cSTD bin', title_fontisize=15, show_legend=False):
        ct_mask = df['context'] == ct
        cstd_mask = df[strat_col] == val
        mask = ct_mask & cstd_mask
        cad_ct = df['MAE'].values[mask]
        mad = np.median(cad_ct)
        time_ct = df['ext_time_hours'].values[mask]
        phases_ct = df['pred_phase'].values[mask]
        organ = ct.split('_')[0].capitalize()
        celltype = ' '.join(ct.split('_')[1:])
        title = f'Posterior cSTD: {val} -  MAE {mad:.2f}h'
        # use the `ax` param, NOT `_ax` (marimo mangles underscore names in functions)
        _, _ = sr.plot_phase_polar_population(phases=phases_ct, time=time_ct, show_grid=False, show_rlabels=False, bins=24, hist_density=False, inner_ring_size=0.2, show_legend=show_legend, xtick_fontsize=11, ax=ax, title=title, time_units='CT')
        ax.set_title(ax.get_title(), fontsize=title_fontisize)  # title=title,  # n_phase_ticks=n_phase_ticks,

    return (plot_phase_polar_population_strat,)


@app.cell
def _(axs, df_res, fig, plot_phase_polar_population_strat):
    ct = 'LIVER_Hepatocyte'
    # ct = "SKIN_Lyve+_Macrophage"
    _ax = axs['E']
    _ax.clear()
    plot_phase_polar_population_strat(df_res, ct=ct, val='high', ax=_ax, show_legend=True, title_fontisize=12)
    # one legend for E and F, placed between the two panels so it does not cover the phase labels
    _leg = _ax.get_legend()
    if _leg is not None:
        _leg.set_title('ZT')
        _leg.set_loc('upper left')
        _leg.set_bbox_to_anchor((1.1, 1.15))
    _ax = axs['F']
    _ax.clear()
    plot_phase_polar_population_strat(df_res, ct=ct, val='low', ax=_ax, show_legend=False, title_fontisize=12)
    fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # desync exmaple
    """)
    return


@app.cell
def _():
    # ax = axs["H"]

    # sigma_h = 1.3

    # simga_rad = sigma_h / rh
    # kappa_desynch = sr.kappa2circular_std(simga_rad)

    # phases_sim = vonmises.rvs(kappa_desynch, loc=np.pi, size=10000)
    # phases_sim = phases_sim % (2 * np.pi)
    # phases_sim *= rh

    # ax.hist(phases_sim, bins=50, density=True, alpha=0.7)
    # title_string = r"$\sigma_{\text{bio}}$ = " + f"{sigma_h:.1f}h"
    # ax.set_title(title_string)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # tempo stuff
    """)
    return


@app.cell
def _(main_path):
    result_path_big = main_path + f"results/tempo/big/"
    result_path_ccg = main_path + f"results/tempo/ccg/"
    return result_path_big, result_path_ccg


@app.cell
def _(adata, os, pd, result_path_big, result_path_ccg):
    organ_celltype_u = adata.obs['organ_celltype'].unique()
    file_list = os.listdir(result_path_big)
    # use os to get list of files in result_path
    _df_list = []
    for _f in file_list:
        if _f == 'comparison_times.csv' or _f == 'failed_celltypes.csv':
            continue
        df = pd.read_csv(result_path_big + _f, index_col=0)
        df['organ'] = df['context'].str.split('_').str[0]
        df['celltype'] = df['context'].str.split('_').str[1]
        _df_list.append(df)
    df_tempo_big = pd.concat(_df_list)
    df_tempo_big['context_name'] = clean_context_names(df_tempo_big['context'])
    file_list_ccg = os.listdir(result_path_ccg)
    df_list_ccg = []
    for _f in file_list_ccg:
        if _f == 'comparison_times.csv' or _f == 'failed_celltypes.csv':
            continue
        df = pd.read_csv(result_path_ccg + _f, index_col=0)
        df['organ'] = df['context'].str.split('_').str[0]
        df['celltype'] = df['context'].str.split('_').str[1]
        df_list_ccg.append(df)
    df_tempo_ccg = pd.concat(df_list_ccg)
    df_tempo_ccg['context_name'] = clean_context_names(df_tempo_ccg['context'])
    method_name_map = {'TEMPO': 'Tempo', 'RITMO': 'scRitmo'}
    df_tempo_big['method'] = df_tempo_big['method'].map(method_name_map)
    df_tempo_ccg['method'] = df_tempo_ccg['method'].map(method_name_map)
    return


@app.cell
def _(pd, result_path_big):
    time_df = pd.read_csv(result_path_big + "comparison_times.csv", index_col=0)
    time_df_melted = time_df.melt(
        id_vars="celltype",
        value_vars=["time_ritmo", "time_tempo"],
        var_name="method",
        value_name="time",
    )
    time_df_melted["method"] = time_df_melted["method"].str.replace("time_", "")
    # strings have to be all caps
    time_df_melted["method"] = time_df_melted["method"].str.upper()
    return (time_df_melted,)


@app.cell
def _(time_df_melted):
    time_df_melted["organ"] = time_df_melted["celltype"].str.split("_").str[0]
    time_df_melted["celltype_name"] = (
        time_df_melted["celltype"].str.split("_").str[1:].apply(lambda x: " ".join(x))
    )
    time_df_melted["method"] = time_df_melted["method"].replace(
        {"RITMO": "scRitmo", "TEMPO": "Tempo"}
    )
    time_df_melted["celltype_name"] = time_df_melted["celltype_name"].replace(
        {"Lyve+ Macrophage": "Lyve1+ Mac"}
    )


    time_df_melted.head()
    return


@app.cell
def _(axs, fig, good_ct, organ_colors, sns, sr, time_df_melted):
    time_df__ = time_df_melted[time_df_melted['celltype'].isin(good_ct)]
    _ax = axs['G']
    _ax.clear()
    sr.plot_dual_layer_hatch(data=time_df__, x='celltype', y='time', hue='method', color_col='organ', palette=organ_colors, kind='bar', ax=_ax, hue_order=['scRitmo', 'Tempo'], xticks_col='celltype_name', rotation='breakline', add_pvalues=False)
    _ax.set_ylabel('Run Time (s)')
    # legend above the axes so it does not cover the bars
    sns.move_legend(_ax, 'lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=9, frameon=False, columnspacing=1.0, handletextpad=0.4)
    fig  # The binary split (Light/Dark)  # The base color category  # Your color dict  # <--- Box mode  # Explicit order ensures Light/Dark logic matches
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # save figures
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

    figurename = "S_FIGURE_MAMMAL"

    labels_panels_mosaic(axs)
    save_files(fig, figurename, path=_main_path + "plot/FIGURES/")

    # update_paper_figure(axs, filename, repo_path="/paper-scritmo/")
    fig
    return


@app.cell
def _(df_concat_1, rh):
    df_concat_1['post_std_h'] = df_concat_1['post_std_c'] * rh
    df_concat_1.head()
    return


@app.cell
def _(df_concat_1, organ_colors, plt, sr):
    figg, _ax = plt.subplots(figsize=(6, 4))
    _ax.clear()
    sr.plot_dual_layer_hatch(data=df_concat_1, x='context', y='post_std_h', hue='set_type', color_col='organ', palette=organ_colors, kind='box', ax=_ax, showfliers=False, xticks_col='celltype', rotation='breakline')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)
    return


if __name__ == "__main__":
    app.run()
