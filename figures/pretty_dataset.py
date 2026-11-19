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

    return (sc,)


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
    return (data_path,)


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
    adata.obs

    # remove n_counts , celltype, celltype_organ, immune_celltype, new_celltype2
    adata.obs = adata.obs.drop(columns=["n_counts", "celltype", "celltype_organ", "immune_celltype", "new_celltype2"])
    adata.obs = adata.obs.drop(columns=["organ_celltype"])
    # done

    # rename: new_celltype -> celltype , organ_ncelltype -> organ_celltype
    adata.obs = adata.obs.rename(columns={"new_celltype": "celltype", "organ_ncelltype": "organ_celltype"})

    # adata.obs["organ_celltype"].unique()
    return


@app.cell
def _(adata):
    # add the study columns which maps "LIVER" to "Droin_2021" , "SKIN" to "Duan_2024" , "AORTA" to "Auerbach_2022"
    adata.obs["study"] = adata.obs["organ"].map({"LIVER": "Droin_2021", "SKIN": "Duan_2024", "AORTA": "Auerbach_2022"})
    return


@app.cell
def _(adata):
    adata.obs
    return


@app.cell
def _(data_path):
    data_path
    return


@app.cell
def _(adata, data_path):
    # save the pretty dataset into h5ad format. make sure to compress. name it mammalian_datasets.h5ad
    adata.write_h5ad(data_path + "mammalian_datasets.h5ad", compression="gzip")

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # droso
    """)
    return


@app.cell
def _(data_path, sc):
    droso  = sc.read_h5ad(data_path + "DROSOPHILA/MA_2021_DRO/021225_MA_2021.h5ad")
    return (droso,)


@app.cell
def _(droso):
    # droso.obs remove leiden_scVI and leiden_scVI2 from adata.obs columns , than change "cell_name" to "celltype"
    droso.obs = droso.obs.drop(columns=["leiden_scVI", "leiden_scVI_2"])
    droso.obs = droso.obs.rename(columns={"cell_name": "celltype"})

    # change condition to light_condition
    droso.obs = droso.obs.rename(columns={"condition": "light_condition"})

    # single source study -> its own label (mirrors the mammalian `study` column)
    droso.obs["study"] = "Ma_2021"

    # match the mammalian file's layer convention: the layer actually modelled is
    # `counts`, so expose it as the canonical `spliced` layer; keep the genuine
    # unspliced UMIs as `unspliced`; drop the intermediate/processed layers.
    droso.layers["spliced"] = droso.layers["counts"].copy()
    droso.layers["unspliced"] = droso.layers["real_unspliced"].copy()
    for _L in list(droso.layers):
        if _L not in ("spliced", "unspliced"):
            del droso.layers[_L]
    return


@app.cell
def _(droso):
    droso
    return


@app.cell
def _(data_path, droso):
    # compress and save as drosophila_dataset.h5ad
    droso.write_h5ad(data_path + "drosophila_dataset.h5ad", compression="gzip")
    return


if __name__ == "__main__":
    app.run()
