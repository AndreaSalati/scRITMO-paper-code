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
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    # %reload_ext autoreload
    from scritmo.ml.analysis_utils import desync_means

    return desync_means, np, os, pd, pickle, plt, sc, sns, sr, w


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
def _(adata):
    adata.obs["new_celltype"].str.contains("NK").sum()
    return


@app.cell
def _(adata, np, sr, w):
    ccg = np.intersect1d(sr.ccg, adata.var_names)
    # print median number of UMI
    print("number of cells ", adata.n_obs)
    print("median counts per cell ", np.median(adata.obs.n_counts))

    ccounts = np.array(adata[:, ccg].layers["spliced"].sum(1)).squeeze()
    # cells with zero ccounts
    zero_cc = np.where(ccounts == 0)[0]
    print(f"Number of cells with zero counts: {len(zero_cc)}")
    print(f"Number of cells with >1 ccounts: {np.sum(ccounts>1)}")

    # filter out zero ccg cells
    # adata = adata[ccounts > 0, :].copy()
    ext_phase = adata.obs.ZTmod.values * w
    ccounts = ccounts[ccounts > 0]
    return


@app.cell
def _(data_path, sr):
    # params_g_ref = cr.get_ccg_pars()
    params_g_ref = sr.Beta(data_path + 'params_g/ccg_zhang_context.csv')
    ccg_1 = params_g_ref.index
    params_g_ref = params_g_ref.loc[ccg_1, :].copy()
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
def _(np):
    np.array([12.0, 15.0]) * 1.5
    return


@app.cell
def _(plt):
    from scritmo.plot.panels_plot_helpers import labels_panels_mosaic
    layout_0 = [['A'] * 4 + ['B'] * 4 + ['C'] * 4, ['D'] * 3 + ['E'] * 3 + ['F'] * 3 + ['G'] * 3, ['H'] * 4 + ['I'] * 4 + ['J'] * 4, ['K'] * 4 + ['L'] * 4 + ['M'] * 4]
    WIDTH = 36
    HEIGHT = 8
    layout = []
    for y in range(HEIGHT):
        if y < 2:
            row = ['A'] * 12 + ['B'] * 12 + ['C'] * 12  # 1. Setup Figure: constrained_layout=True prevents y-labels from invading neighbors
        elif y < 4:
            row = ['D'] * 9 + ['E'] * 9 + ['F'] * 9 + ['G'] * 9
        elif y < 6:
            row = ['H'] * 12 + ['I'] * 12 + ['J'] * 12
        elif y == 6:
            row = ['K'] * 12 + ['L1'] * 8 + ['L2'] * 8 + ['L3'] * 8
        elif y == 7:
            row = ['K'] * 12 + ['L4'] * 8 + ['L5'] * 8 + ['L6'] * 8
        layout.append(row)
    fig, axs = plt.subplot_mosaic(layout, figsize=(18, 22.5), constrained_layout=True, per_subplot_kw={'A': {'projection': 'polar'}, 'B': {'projection': 'polar'}, 'C': {'projection': 'polar'}, 'D': {'projection': 'polar'}, 'E': {'projection': 'polar'}, 'F': {'projection': 'polar'}, 'G': {'projection': 'polar'}, 'I': {'projection': 'polar'}})
    for _i, (_key, _ax) in enumerate(sorted(axs.items())):
        if 'L' not in _key:
            _label = _key
            _ax.text(-0.05, 1.05, _label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')
        elif _key == 'L1':
            _ax.text(-0.05, 1.05, 'L', transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')  # You can customize the letter list if keys aren't 'A', 'B', 'C'  # Or string.ascii_uppercase[i]
    return axs, fig


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Results
    """)
    return


@app.function
def clean_context_names(vec):
    return [s.replace("_", " ") for s in vec]


@app.cell
def _(adata):
    context_col = "organ_ncelltype"
    context_celltype = adata.obs[context_col]
    context_celltype_u = adata.obs[context_col].unique()
    return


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
    _df_list.append(df_res_zero)
    df_concat = pd.concat(_df_list, axis=0)
    # concatenate dataframes for the set comparison
    des_means_dict = {'ccg': des_means_ccg, 'big': des_means_big, 'zero': des_means_zero}
    return (
        des_means_dict,
        df_concat,
        df_res_big,
        df_res_ccg,
        nice_set_names,
        params_big,
        params_ccg,
    )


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
    return df_desync, df_res, set_type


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


@app.cell
def _():
    organ_colors = {
        "AORTA": "#e41a1c",  # Set1 Red
        "LIVER": "#4daf4a",  # Set1 Green
        "SKIN": "#377eb8",  # Set1 Blue
    }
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## First row
    """)
    return


@app.cell
def _(df_concat):
    set_type_list = df_concat.set_type
    context_list = df_concat.context
    return context_list, set_type_list


@app.cell
def _(np, set_type_list):
    np.unique(set_type_list)
    return


@app.cell
def _(set_type_list):
    set_type_list_ = set_type_list.replace("Core Clock genes", "Clock-Reference")
    set_type_list_ = set_type_list_.replace("Enlarged Set", "Extended-Set")
    return (set_type_list_,)


@app.cell
def _(adata):
    adata.obs["circadian_fraction"] = adata.obs["Circadian Counts"] / adata.obs["s_counts"]
    return


@app.cell
def _():
    # adata.obs["Circadian Counts"]

    # sns.boxplot(
    #     data=adata.obs[adata.obs["organ_celltype"] == "LIVER_Hepatocyte"],
    #     x="ZTmod",
    #     # y="Circadian Counts",
    #     y="circadian_fraction",
    #     # hue="new_celltype",
    #     showfliers=False,
    # )

    # plt.show()

    # msk = adata.obs["organ_celltype"] == "LIVER_Hepatocyte"
    # df_res
    # sns.lineplot(
    #     x=df_res["pred_phase_h"][msk],
    #     # y=adata.obs[msk]["Circadian Counts"],
    #     y=adata.obs[msk]["circadian_fraction"],
    #     # hue="new_celltype",
    # )
    return


@app.cell
def _(context_list, df_concat, np, set_type_list_, sr):
    def hist_plot_mosaic(ax, ct, set_type, xtick_fontsize=15, title_fontisize=15, title=None, show_legend=False, n_phase_ticks=6, df=df_concat):
        ct_mask = context_list == ct
        st_mask = set_type_list_ == set_type
        mask = ct_mask & st_mask
        print(mask.sum())
        organ = ct.split('_')[0].capitalize()
        celltype = ' '.join(ct.split('_')[1:])
        phases_ct = df['pred_phase'].values[mask]
        time_ct = df['ext_time_hours'].values[mask]
        cad_ct = df['MAE'].values[mask]
        mad = np.median(cad_ct)
        if title is None:
            title = f'{set_type} - MAE {mad:.2f}h'
        elif title is 'add_info':
            title = f'{organ} {celltype}\n{set_type} - MAE {mad:.2f}h'
        # use the `ax` param, NOT `_ax` (marimo mangles underscore names in functions)
        _, _ = sr.plot_phase_polar_population(phases=phases_ct, time=time_ct, show_grid=False, show_rlabels=False, title=title, bins=24, hist_density=False, inner_ring_size=0.2, show_legend=show_legend, xtick_fontsize=xtick_fontsize, ax=ax, n_phase_ticks=n_phase_ticks, legend_title='ZT')
        ax.set_title(ax.get_title(), fontsize=title_fontisize)
        if show_legend:
            leg = ax.get_legend()
            if leg:
                leg.set_bbox_to_anchor((1.0, 1))
                for text in leg.get_texts():
                    text.set_fontsize(11)
                leg.get_title().set_fontsize(13)  # set legend title to "ZT"  # ax.legend(title="ZT", loc="upper right", bbox_to_anchor=(1.3, 1))  # upper right loccation  # move closer, adjust this number  # label fontsize

    return (hist_plot_mosaic,)


@app.cell
def _(axs, hist_plot_mosaic):
    _ax = axs['A']
    _ax.clear()  # Clear the polar plot area for the first plot
    hist_plot_mosaic(ax=_ax, ct='LIVER_Hepatocyte', set_type='Clock-Reference', title_fontisize=12, xtick_fontsize=15, show_legend=True, n_phase_ticks=6)
    _ax = axs['B']
    _ax.clear()
    hist_plot_mosaic(ax=_ax, ct='LIVER_Hepatocyte', set_type='Extended-Set', title_fontisize=12, xtick_fontsize=15, n_phase_ticks=0, title='add_info')
    # ax.legend(fontsize=11, loc="upper right")
    # Tweak the existing legend without replacing it
    # fig  # title="add_info",  # Clear the polar plot area for the first plot
    return


@app.cell
def _(RUN_SUFFIX, axs, main_path, np, pd, sr):
    # load the dry results
    dry_result_path = main_path + 'results/liver_set/'
    df_res_dry = pd.read_csv(dry_result_path + f'dry{RUN_SUFFIX}_run.csv', index_col=0)
    _ax = axs['C']
    _ax.clear()
    cad_ct = df_res_dry['MAE']
    mad = np.median(cad_ct)
    title = f'KO-based set - MAE {mad:.2f}h'
    print(title)
    _, _ = sr.plot_phase_polar_population(phases=df_res_dry['pred_phase'].values, time=df_res_dry['ext_time_hours'].values, show_grid=False, show_rlabels=False, title=title, bins=24, inner_ring_size=0.2, show_legend=False, xtick_fontsize=15, ax=_ax, n_phase_ticks=0)
    _ax.set_title(_ax.get_title(), fontsize=12)
    # elif title is "add_info":
    #     title = f"{organ} {celltype}\n{set_type} - MAE {mad:.2f}h"
    # fig  # hist_density=True,
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## second row
    """)
    return


@app.cell
def _(axs, hist_plot_mosaic):
    _ax = axs['D']
    _ax.clear()
    hist_plot_mosaic(ax=_ax, ct='AORTA_Smc', set_type='Clock-Reference', title_fontisize=12, xtick_fontsize=15)
    _ax = axs['E']
    _ax.clear()
    hist_plot_mosaic(ax=_ax, ct='AORTA_Smc', set_type='Extended-Set', title_fontisize=12, xtick_fontsize=15, n_phase_ticks=0, title='add_info')
    _ax = axs['F']
    _ax.clear()
    hist_plot_mosaic(ax=_ax, ct='SKIN_Fibroblast', set_type='Clock-Reference', title_fontisize=12, xtick_fontsize=15, show_legend=True)  # title="add_info",
    _ax = axs['G']
    _ax.clear()
    hist_plot_mosaic(ax=_ax, ct='SKIN_Fibroblast', set_type='Extended-Set', title_fontisize=12, xtick_fontsize=15, n_phase_ticks=0, title='add_info')  # title="add_info",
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
    # set_type comparison
    """)
    return


@app.cell
def _():
    organ_colors_1 = {'Aorta': '#e41a1c', 'Liver': '#4daf4a', 'Skin': '#377eb8'}  # Set1 Red  # Set1 Green  # Set1 Blue
    return (organ_colors_1,)


@app.cell
def _(df_concat, good_ct):
    df_concat["context_names"] = clean_context_names(df_concat["context"])
    df_concat_ = df_concat[df_concat.set_type.isin(["Core Clock genes", "Enlarged Set"])]
    df_concat_ = df_concat_[df_concat_.context.isin(good_ct)]
    return (df_concat_,)


@app.cell
def _(df_concat_):
    df_concat_["celltype1"] = [" ".join(x.split("_")[1:]) for x in df_concat_["context"]]
    df_concat_["celltype1"] = [
        "Lyve+ Mac" if x == "Lyve+ Macrophage" else x for x in df_concat_["celltype1"]
    ]
    return


@app.cell
def _(df_concat_):
    df_concat_["organ"] = df_concat_["context_names"].str.split(" ").str[0].str.capitalize()

    celltype_fontsize = 11
    y_axis_fontsize = 15
    y_ticks_fontsize = 11
    return celltype_fontsize, y_axis_fontsize, y_ticks_fontsize


@app.cell
def _():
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
    return map_organ_names, map_set_names, organ_colors_2


@app.cell
def _(df_concat_):
    df_concat_.celltype1.value_counts()
    return


@app.cell
def _(
    axs,
    celltype_fontsize,
    df_concat_,
    map_organ_names,
    map_set_names,
    organ_colors_2,
    sr,
    y_axis_fontsize,
    y_ticks_fontsize,
):
    _ax = axs['H']
    _ax.clear()
    context_to_organ = df_concat_.set_index('context_names')['organ'].to_dict()
    # Lookup: Context Name -> Organ
    my_hue_order = ['Core Clock genes', 'Enlarged Set']
    context_order = df_concat_['context_names'].unique()
    # Your specific Hue Order
    df_concat_['set_type2'] = df_concat_['set_type'].map(map_set_names)
    df_concat_['organ2'] = df_concat_['organ'].map(map_organ_names)
    sr.plot_dual_layer(data=df_concat_, x='context_names', y='MAE', hue='set_type2', color_col='organ2', palette=organ_colors_2, kind='box', ax=_ax, hue_order=['Clock-Reference', 'Extended-Set'], showfliers=False, xticks_col='celltype1', rotation=0, xticks_fontsize=celltype_fontsize, add_pvalues=True)
    _legend = _ax.get_legend()
    if _legend is not None:
        for _text in _legend.get_texts():
            _text.set_fontsize(14)
    _ax.set_ylabel('AE [h]')
    _ax.set_ylabel(_ax.get_ylabel(), fontsize=y_axis_fontsize)
    _ax.tick_params(axis='y', labelsize=y_ticks_fontsize)  # The binary split (Light/Dark)
    # fig  # The base color category  # Your color dict  # <--- Box mode  # Explicit order ensures Light/Dark logic matches  # kwargs passed to seaborn  # text.set_fontweight("bold")
    return


@app.cell
def _():
    # sr.plot_dual_layer_hatch(data=df_concat_, x='context_names', y='post_std_c', hue='set_type2', color_col='organ', palette=organ_colors_1, kind='box', ax=None, hue_order=['Clock-Reference', 'Extended-Set'], showfliers=False, xticks_col='celltype1', rotation=0, xticks_fontsize=celltype_fontsize, add_pvalues=True)  # The binary split (Light/Dark)  # The base color category  # Your color dict  # <--- Box mode  # Explicit order ensures Light/Dark logic matches  # kwargs passed to seaborn
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # context plot
    """)
    return


@app.cell
def _(df_res_ccg, params_ccg, pd):
    from scritmo.ml.utils import get_shift_y, calculate_aposteriori_lambda_y

    ct_subset = [
        "AORTA_Fibroblast",
        "AORTA_Smc",
        # "AORTA_Macrophage",
        # "AORTA_Endothelial",
    ]

    # append neww string
    ct_subset.extend(["LIVER_Hepatocyte", "SKIN_Fibroblast", "SKIN_Lyve+_Macrophage"])
    params_ccg_ = {k: v for k, v in params_ccg.items() if k in ct_subset}
    df_res_ccg_ = df_res_ccg[df_res_ccg["context"].isin(ct_subset)].copy()

    # 2. Calculate Scores
    lambda_y = calculate_aposteriori_lambda_y(params_ccg_, scale_factor=3.0, mean_col="a_0")
    organ_ct_organ = [x.split("_")[0] for x in ct_subset]
    organ_ct_organ = [x.capitalize() for x in organ_ct_organ]
    celltype_ct_organ = [" ".join(x.split("_")[1:]) for x in ct_subset]
    # get the phase shifts relative ot the external time
    shift_y = get_shift_y(
        df_res_ccg_["true_phase"].values,
        df_res_ccg_["pred_phase"].values,
        df_res_ccg_["context"].values,
        center=True,
    )

    shift_y = shift_y.loc[ct_subset]
    lambda_y = lambda_y.loc[ct_subset]

    df = pd.DataFrame(
        {
            "shift": shift_y,
            "lambda": lambda_y,
            "context": ct_subset,
            "organ": organ_ct_organ,
            "celltype": celltype_ct_organ,
        }
    )
    return celltype_ct_organ, df, lambda_y, shift_y


@app.cell
def _(
    axs,
    celltype_ct_organ,
    df,
    lambda_y,
    np,
    organ_colors_1,
    shift_y,
    sns,
    sr,
):
    _ax = axs['I']
    sr.polar_plot_shifts(angle=np.pi / 2, ax=_ax)
    sns.scatterplot(data=df, x='shift', y='lambda', hue='organ', s=130, palette=organ_colors_1, ax=_ax)
    sr.scatter_with_labels(shift_y, lambda_y, celltype_ct_organ, fontsize=10, adjust=False, ax=_ax)
    _ax.legend_.remove()
    _ax.set_xlabel('')
    _ax.set_ylabel('')
    # fig
    return


@app.cell
def _():
    # angle, radius = sr.beta.cSVD_condition_module(params_ccg_)

    # df = pd.DataFrame(
    #     {
    #         "shift": shift_y,
    #         "lambda": radius,
    #         "context": ct_subset,
    #         "organ": organ_ct_organ,
    #     }
    # )

    # sr.polar_plot_shifts(angle=np.pi / 1.5, title="CSVD based Context plot")
    # # plt.scatter(shift_y, lambda_y_rescaled, s=100)
    # sns.scatterplot(data=df, x="shift", y="lambda", s=400, legend=False)
    # sr.scatter_with_labels(shift_y, radius, ct_subset, fontsize=12, adjust=True)
    # # plt.titl
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # BIO barplots
    """)
    return


@app.cell
def _(des_means_dict, good_ct, nice_set_names, pd):
    des_long_dict = {}
    des_bio_sn = {}
    for _i, st in enumerate(nice_set_names.keys()):
        des_means = des_means_dict[st]
        des_means['context_names'] = clean_context_names(des_means.index)
        des_means_long = des_means.reset_index().melt(id_vars=['ct', 'organ', 'celltype', 'context_names'], value_vars=['Technical_cSTD', 'Bio_cSTD', 'Data_cSTD'], var_name='metric', value_name='value')
        des_means_long['context'] = des_means_long['ct']
        des_means_long = des_means_long[des_means_long['context'].isin(good_ct)].copy()
        des_means_long['metric'] = des_means_long['metric'].map({'Technical_cSTD': 'Technical', 'Bio_cSTD': 'Bio', 'Data_cSTD': 'Data'})  # Melt the first 3 columns (Technical_cSTD, Bio_cSTD, Data_cSTD) to long format
        des_long_dict[st] = des_means_long
        des_bio = des_means_long[des_means_long['metric'] == 'Bio'].copy()
        des_bio['set_type'] = nice_set_names[st]
        des_bio_sn[st] = des_bio
    des_bio_sn = pd.concat(des_bio_sn.values(), axis=0)  # only bio across sets
    return des_bio_sn, des_long_dict


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## comparison
    """)
    return


@app.cell
def _(organ_colors_1):
    organ_colors_allcap = {_key.upper(): value for _key, value in organ_colors_1.items()}
    organ_colors_allcap
    return (organ_colors_allcap,)


@app.cell
def _(des_bio_sn, hist_plot_mosaic, organ_colors_allcap, plt, sns):
    des_bio_sn
    sns.barplot(data=des_bio_sn, x='context_names', y='value', hue='set_type')
    plt.ylabel('Bio cSTD [h]')
    _figg, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    sns.barplot(data=des_bio_sn[des_bio_sn['set_type'] == 'Core Clock genes'], x='context_names', y='value', hue='organ', palette=organ_colors_allcap, ax=ax1)
    ax1.set_title('Clock-Reference')
    sns.barplot(data=des_bio_sn[des_bio_sn['set_type'] == 'Enlarged Set'], x='context_names', y='value', hue='organ', palette=organ_colors_allcap, ax=ax2)
    ax2.set_title('Extended-Set')  # palette=organ_colors,
    sns.barplot(data=des_bio_sn[des_bio_sn['set_type'] == 'No-training'], x='context_names', y='value', hue='organ', palette=organ_colors_allcap, ax=ax3)  # showfliers=False,
    ax3.set_title('No-training')
    _figg, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': 'polar'})
    hist_plot_mosaic(ax=ax1, ct='SKIN_Lyve+_Macrophage', set_type='Clock-Reference', title_fontisize=12, xtick_fontsize=15, title='add_info', show_legend=True, n_phase_ticks=6)
    hist_plot_mosaic(ax=ax2, ct='SKIN_Lyve+_Macrophage', set_type='Extended-Set', title_fontisize=12, xtick_fontsize=15, n_phase_ticks=0, title='add_info')
    # ax1.set_title("clock-reference", fontsize=12)
    # ax2.set_title("extended-set", fontsize=12)
    # ax3.set_title("no-training", fontsize=12)
    hist_plot_mosaic(ax=ax3, ct='SKIN_Lyve+_Macrophage', set_type='No-training', title_fontisize=12, xtick_fontsize=15, n_phase_ticks=0, title='add_info')
    return


@app.cell
def _(df_concat_):
    df_concat_.head()
    return


@app.cell
def _():
    # sns.boxplot(
    #     data=df_concat[df_concat.context.isin(good_ct)],
    #     x="context_names",
    #     y="post_std_c",
    #     hue="set_type",
    #     showfliers=False,
    # )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## propostion 1: barplot ccg , no LIVER
    """)
    return


@app.cell
def _():
    # des_ = des_bio_sn[des_bio_sn["set_type"] == "Core Clock genes"]
    # # remove LIVER_Hepatocyte context
    # des_ = des_[des_["context"] != "LIVER_Hepatocyte"].copy()

    # sns.barplot(
    #     data=des_,
    #     x="context_names",
    #     y="value",
    #     hue="organ",
    #     palette=organ_colors_allcap,
    #     # showfliers=False,
    # )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## boxplots
    """)
    return


@app.cell
def _():
    # df_desync_ccg_1 = df_desync_ccg.reset_index(drop=True)
    # df_1 = df_desync_ccg_1[df_desync_ccg_1.context.isin(good_ct)]
    # sns.boxplot(data=df_1, x='context_names', y='Bio_cSTD', showfliers=False, hue='organ', palette=organ_colors_allcap)
    # plt.title('Core Clock genes')
    # plt.show()
    # df_desync_big_1 = df_desync_big.reset_index(drop=True)
    # df_1 = df_desync_big_1[df_desync_big_1.context.isin(good_ct)]
    # sns.boxplot(data=df_1, x='context_names', y='Bio_cSTD', showfliers=False, hue='organ', palette=organ_colors_allcap)
    # plt.title('Enlarged Set')
    # plt.show()
    # df_desync_zero_1 = df_desync_zero.reset_index(drop=True)
    # df_1 = df_desync_zero_1[df_desync_zero_1.context.isin(good_ct)]
    # sns.boxplot(data=df_1, x='context_names', y='Bio_cSTD', showfliers=False, hue='organ', palette=organ_colors_allcap)
    # plt.title('No-training')
    # plt.show()
    return


@app.cell
def _(df_desync):
    df_desync
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## figure plot
    """)
    return


@app.cell
def _(des_long_dict, set_type):
    print(set_type)
    des_bio_final = des_long_dict[set_type]
    return (des_bio_final,)


@app.cell
def _(des_means_dict):
    des_means_dict.keys()
    return


@app.cell
def _(
    axs,
    celltype_fontsize,
    des_means_dict,
    fig,
    good_ct,
    organ_colors_1,
    sns,
    sr,
    y_axis_fontsize,
    y_ticks_fontsize,
):
    df_2 = des_means_dict['big']
    df_2['context_names'] = clean_context_names(df_2.index)
    df_2['celltype'] = clean_context_names(df_2.celltype)
    df_2 = df_2[df_2.index.isin(good_ct)].copy()
    df_2['celltype'] = [' '.join(x.split('_')) for x in df_2['celltype']]
    df_2['celltype'][df_2['celltype'] == 'Lyve+ Macrophage'] = 'Lyve+ Mac'
    df_2['organ'] = df_2['organ'].str.capitalize()
    _ax = axs['J']
    _ax.clear()
    sns.barplot(data=df_2, x='context_names', y='Bio_cSTD', hue='organ', palette=organ_colors_1, edgecolor='black', ax=_ax)
    for _i, bar in enumerate(_ax.patches):
        if _i < len(df_2):
            _ax.errorbar(bar.get_x() + bar.get_width() / 2, bar.get_height(), yerr=df_2['Bio_cSTD_SE'].iloc[_i], fmt='none', c='black', capsize=3)
    sr.update_xtick_labels(ax=_ax, data=df_2, x_col='context_names', label_col='celltype', rotation=0, xticks_fontsize=celltype_fontsize)
    _ax.set_xlabel('')
    _ax.set_ylabel('$\\sigma_{\\text{bio}}$ [h]', fontsize=y_axis_fontsize)
    _ax.tick_params(axis='y', labelsize=y_ticks_fontsize)
    _ax.legend_.remove()
    _ax.grid(axis='y', linestyle='--', alpha=1.0)
    fig
    return (df_2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ratio of sigma and MAE
    """)
    return


@app.cell
def _(
    celltype_fontsize,
    df_2,
    organ_colors_1,
    plt,
    sns,
    sr,
    y_axis_fontsize,
    y_ticks_fontsize,
):
    scale_factor = 0.67
    _figg, _ax = plt.subplots(figsize=(10, 6))
    df_scaled = df_2.copy()
    df_scaled['Data_cSTD'] = df_scaled['Data_cSTD'] * scale_factor
    df_scaled['Bio_cSTD'] = df_scaled['Bio_cSTD'] * scale_factor
    sns.barplot(data=df_scaled, x='context_names', y='Bio_cSTD', hue='organ', palette=organ_colors_1, edgecolor='black', ax=_ax)
    sr.update_xtick_labels(ax=_ax, data=df_scaled, x_col='context_names', label_col='celltype', rotation=0, xticks_fontsize=celltype_fontsize)
    _ax.set_xlabel('')
    _ax.set_ylabel('$\\sigma_{\\text{bio}}$ [h]', fontsize=y_axis_fontsize)
    _ax.tick_params(axis='y', labelsize=y_ticks_fontsize)
    _ax.legend_.remove()
    _ax.grid(axis='y', linestyle='--', alpha=1.0)
    return


@app.cell
def _(df_2, df_res):
    # take median of MAE grouping by organ_celltype
    df_res_grouped = df_res.groupby('context')['MAE'].median()  # .reset_index()
    # print(df_res_grouped)
    df_sigmas = df_2
    print('MAE / Data_cSTD')
    # print(df_sigmas.Data_cSTD)
    print(df_res_grouped / df_sigmas.Data_cSTD)
    print('')
    print('MAE / Bio_cSTD')
    print(df_res_grouped / df_sigmas.Bio_cSTD)
    return


@app.cell
def _():
    # # concatenate the df_res_grouped and df_sigmas.Bio_cSTD adding an extra column with the metric name
    # # the 2 metric need to be on the same dimension ,
    # # Build by index alignment (the soft run may infer fewer contexts than df_scaled
    # # has rows, so positional .values arrays differ in length). Pandas aligns Series
    # # on their shared index; keep only contexts present in both.
    # df_comparison = pd.DataFrame(
    #     {
    #         "MAE": df_res_grouped,
    #         "Data_cSTD_scaled": df_scaled["Data_cSTD"],
    #         "Bio_cSTD_scaled": df_scaled["Bio_cSTD"],
    #     }
    # )
    # df_comparison.index.name = "context"
    # df_comparison = df_comparison.dropna(subset=["MAE"]).reset_index()

    # # melt the df_comparison to long format
    # df_comparison_long = df_comparison.melt(
    #     id_vars=["context"],
    #     value_vars=["MAE", "Data_cSTD_scaled", "Bio_cSTD_scaled"],
    #     var_name="metric",
    #     value_name="value",
    # )

    # df_comparison_long

    # sns.barplot(
    #     data=df_comparison_long,
    #     x="context",
    #     y="value",
    #     hue="metric",
    #     # palette={"MAE": "skyblue", "Data_cSTD_scaled": "lightgray", "Bio_cSTD_scaled": "salmon"},
    # )
    return


@app.cell
def _():
    # ax = axs["J"]
    # ax.clear()
    # des_bio_final = des_bio_final.query("metric == 'Bio'")
    # des_bio_final["celltype"] = [" ".join(x.split("_")) for x in des_bio_final["celltype"]]
    # des_bio_final["celltype"][des_bio_final["celltype"] == "Lyve+ Macrophage"] = "Lyve+ Mac"
    # des_bio_final["organ"] = des_bio_final["organ"].str.capitalize()

    # sns.barplot(
    #     data=des_bio_final,
    #     x="context_names",
    #     y="value",
    #     hue="organ",
    #     palette=organ_colors,
    #     edgecolor="black",
    #     ax=ax,
    # )

    # # Add error bars from the pre-computed SE
    # for i, bar in enumerate(ax.patches):
    #     if i < len(df):
    #         ax.errorbar(
    #             bar.get_x() + bar.get_width() / 2,
    #             bar.get_height(),
    #             yerr=df["Bio_cSTD_SE"].iloc[i],
    #             fmt="none",
    #             c="black",
    #             capsize=3,
    #         )


    # sr.update_xtick_labels(
    #     ax=ax,
    #     data=des_bio_final,
    #     x_col="context_names",
    #     label_col="celltype",
    #     rotation=0,
    #     xticks_fontsize=celltype_fontsize,
    # )


    # ax.set_xlabel("")
    # ax.set_ylabel(r"$\sigma_{\text{bio}}$ [h]", fontsize=y_axis_fontsize)
    # ax.tick_params(axis="y", labelsize=y_ticks_fontsize)

    # # ax.legend(title="Organ", bbox_to_anchor=(1.05, 1), loc="upper left")
    # ax.legend_.remove()
    # ax.grid(axis="y", linestyle="--", alpha=1.0)
    # fig
    return


@app.cell
def _(des_bio_final):
    des_bio_final_series = des_bio_final.value
    des_bio_final_series.index = des_bio_final.ct
    des_bio_final_series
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
    _df_list = []
    for _f in file_list:
        if _f == 'comparison_times.csv' or _f == 'failed_celltypes.csv':
            continue
        df_3 = pd.read_csv(result_path_big + _f, index_col=0)
        df_3['organ'] = df_3['context'].str.split('_').str[0]
        df_3['celltype'] = df_3['context'].str.split('_').str[1]
        _df_list.append(df_3)
    df_tempo_big = pd.concat(_df_list)
    df_tempo_big['context_name'] = clean_context_names(df_tempo_big['context'])
    file_list_ccg = os.listdir(result_path_ccg)
    df_list_ccg = []
    for _f in file_list_ccg:
        if _f == 'comparison_times.csv' or _f == 'failed_celltypes.csv':
            continue
        df_3 = pd.read_csv(result_path_ccg + _f, index_col=0)
        df_3['organ'] = df_3['context'].str.split('_').str[0]
        df_3['celltype'] = df_3['context'].str.split('_').str[1]
        df_list_ccg.append(df_3)
    df_tempo_ccg = pd.concat(df_list_ccg)
    df_tempo_ccg['context_name'] = clean_context_names(df_tempo_ccg['context'])
    method_name_map = {'TEMPO': 'Tempo', 'RITMO': 'scRitmo'}
    df_tempo_big['method'] = df_tempo_big['method'].map(method_name_map)
    df_tempo_ccg['method'] = df_tempo_ccg['method'].map(method_name_map)
    return df_tempo_big, df_tempo_ccg


@app.cell
def _(df_tempo_big, good_ct):
    df_tempo_big_1 = df_tempo_big[df_tempo_big.context.isin(good_ct)].copy()
    return (df_tempo_big_1,)


@app.cell
def _(df_tempo_big_1, df_tempo_ccg, np):
    ordered_names = np.unique(df_tempo_big_1.context_name.unique())
    ordered_names_ccg = np.unique(df_tempo_ccg.context_name.unique())
    ordered_names
    return


@app.cell
def _(
    axs,
    celltype_fontsize,
    df_tempo_big_1,
    organ_colors_1,
    sr,
    y_axis_fontsize,
    y_ticks_fontsize,
):
    df_tempo_big_1['organ'] = df_tempo_big_1['organ'].str.capitalize()
    _ax = axs['K']
    _ax.clear()
    sr.plot_dual_layer(data=df_tempo_big_1, x='context_name', y='MAE', hue='method', color_col='organ', palette=organ_colors_1, kind='box', ax=_ax, hue_order=['scRitmo', 'Tempo'], showfliers=False, xticks_col='celltype', rotation=0, show_color_legend=False, xticks_fontsize=celltype_fontsize)
    _legend = _ax.get_legend()
    if _legend is not None:
        for _text in _legend.get_texts():
            _text.set_fontsize(16)
    _ax.set_title('')
    _ax.set_xlabel('')
    _ax.set_ylabel('AE [h]', fontsize=y_axis_fontsize)
    _ax.tick_params(axis='y', labelsize=y_ticks_fontsize)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # maxine plot
    """)
    return


@app.cell
def _(adata):
    adata.layers["s_norm1"] = (
        adata.layers["spliced"] / adata.obs["n_counts"].values[:, None]
    ).tocsr()
    return


@app.cell
def _():
    # adata.layers["s_log"] = adata.layers["s_norm1"].copy()
    # eps = 1e-4
    # adata.layers["s_log"] = np.log(adata.layers["s_norm1"].toarray() + eps)
    return


@app.cell
def _():
    # NOTE: this was an exploratory glm_gene_fit on a 's_log' layer (created by the
    # commented-out cell above). Its result `par_ct` was never used downstream — the
    # gene-fit panels below read params_big[ct] and the 's_norm1' layer. Figures are
    # pure readers (no compute), so this dead cell is disabled to avoid the KeyError.
    return


@app.cell
def _(adata, df_res_big, params_big, sr):
    # def plot_gene_fit_for_celltype(
    #     ct,
    #     g,
    #     ax,
    #     alpha=0.7,
    #     legend=False,
    #     exp=True,
    #     layer="s_norm1",
    #     par=None,
    #     yticks_fontsize=11,
    # ):
    #     organ = ct.split("_")[0].capitalize()
    #     celltype = " ".join(ct.split("_")[1:])
    #     ad = adata[adata.obs["organ_ncelltype"] == ct, :]
    #     ph = df_res_big[df_res_big.context == ct]["pred_phase"]
    #     if par is None:
    #         par = params_big[ct]
    #     ax = sr.plot_circadian_data_and_fit(
    #         adata=ad,
    #         phis=ph.values,
    #         g=g,
    #         params_g=par,
    #         layer=layer,
    #         ax=ax,
    #         alpha=alpha,
    #         exp=exp,
    #     )
    #     ax.set_title(f"{organ} {celltype} - {g}")
    #     ax.set_ylabel("")
    #     if not legend:
    #         ax.legend_.remove()
    #     ax.set_xlabel("")
    #     ax.set_yticks([])
    #     ax.set_yticklabels([])
    #     ax.yaxis.set_tick_params(length=0)
    import matplotlib.ticker as mticker

    def plot_gene_fit_for_celltype(ct, g, ax, alpha=0.7, legend=False, exp=True, layer='s_norm1', par=None, yticks_fontsize=12, title_fontsize=12):
        organ = ct.split('_')[0].capitalize()
        celltype = ' '.join(ct.split('_')[1:])
        ad = adata[adata.obs['organ_ncelltype'] == ct, :]
        ph = df_res_big[df_res_big.context == ct]['pred_phase']
        if par is None:
            par = params_big[ct]
        # use the `ax`/`legend` params, NOT `_ax`/`_legend` (marimo mangles underscore names in functions)
        ax = sr.plot_circadian_data_and_fit(adata=ad, phis=ph.values, g=g, params_g=par, layer=layer, ax=ax, alpha=alpha, exp=exp)
        ax.set_title(f'{organ} {celltype} - $\\it{{{g}}}$', fontsize=title_fontsize)
        ax.set_ylabel('')
        if not legend:
            ax.legend_.remove()
            ax.set_xlabel('')
        else:
            ax.set_xlabel('Inferred phase [h]', fontsize=title_fontsize)
        ax.yaxis.set_major_formatter(mticker.ScalarFormatter(useMathText=True))
        ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
        ax.yaxis.get_offset_text().set_fontsize(yticks_fontsize)
        ax.tick_params(axis='y', labelsize=yticks_fontsize)
        ax.tick_params(axis='x', labelsize=yticks_fontsize)  # Use scientific notation for y-axis tick labels  # set xticks as well yticks_fontsize

    return (plot_gene_fit_for_celltype,)


@app.cell
def _(axs, plot_gene_fit_for_celltype):
    g = 'Dbp'
    ct_1 = 'AORTA_Smc'
    ct_2 = 'SKIN_Fibroblast'
    alpha = 0.1
    _ax = axs['L1']
    _ax.clear()
    plot_gene_fit_for_celltype(ct_1, g, _ax, alpha=alpha, legend=True)
    _ax = axs['L4']
    _ax.clear()
    plot_gene_fit_for_celltype(ct_2, g, _ax, alpha=alpha)
    g = 'Bmal1'
    _ax = axs['L2']
    _ax.clear()
    plot_gene_fit_for_celltype(ct_1, g, _ax, alpha=alpha)
    _ax = axs['L5']
    _ax.clear()
    plot_gene_fit_for_celltype(ct_2, g, _ax, alpha=alpha)
    g = 'Nr1d1'
    _ax = axs['L3']
    _ax.clear()
    plot_gene_fit_for_celltype(ct_1, g, _ax, alpha=alpha)
    _ax = axs['L6']
    _ax.clear()
    plot_gene_fit_for_celltype(ct_2, g, _ax, alpha=alpha)
    # fig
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
        if 'L' not in _key:  # You can customize the letter list if keys aren't 'A', 'B', 'C'
            _label = _key
            _ax.text(-0.05, 1.05, _label, transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')  # Or string.ascii_uppercase[i]
        elif _key == 'L1':
            _ax.text(-0.05, 1.05, 'L', transform=_ax.transAxes, fontsize=20, fontweight='bold', va='bottom', ha='right')
    return


@app.cell
def _(axs, fig, os):
    import sys as _sys
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    path_felix = _main_path + 'plot/felix_presentation/MAMMAL/'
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
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    from scritmo.plot.panels_plot_helpers import update_paper_figure, save_files
    figurename = 'FIGURE_MAMMAL'
    save_files(fig, figurename, path=_main_path + 'plot/FIGURES/')
    filename = figurename + '.pdf'
    # update_paper_figure(fig, filename)
    fig
    return


if __name__ == "__main__":
    app.run()
