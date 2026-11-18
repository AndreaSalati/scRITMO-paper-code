import marimo

__generated_with = "0.23.8"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import os

    return np, os, pd


@app.cell
def _():
    import os as _os, sys as _sys

    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path

    result_path = _main_path + "results/separate/"
    droso_result_path = _main_path + "results/droso/separate/"
    table_path = _main_path + "plot/TABLES/"
    # ===== result-variant switches (which inference run to load) =====
    # SOFT=True  -> soft Von-Mises phi_g prior (k_beta=2);  False -> hard-fixed run
    # KILL_AMPS=False (standard) keeps template amplitudes;  True -> old kill_amps run
    SOFT = True
    KILL_AMPS = False
    RUN_SUFFIX = ("_soft" if SOFT else "") + ("" if KILL_AMPS else "_nokillamps")
    return RUN_SUFFIX, droso_result_path, result_path, table_path


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Per-ZT sigma tables (Reviewer 2, minor point 1)

    One row per **sample** (the granularity the inference actually produces): liver and skin
    have 2-3 replicate samples per ZT, aorta and Drosophila have exactly one. The three
    sigmas come straight out of the `*_desync_run.csv` files written by
    `experiments/{mammal_separate,droso_separate}.py`, already converted to hours by
    `desync_results`.

    Cell-type selections mirror the published figures exactly (`good_ct` in
    `FIGURE_MAMMAL.py` and `FIGURE_DROSO.py`).

    **Caveat worth keeping in mind:** the per-sample `Bio_cSTD` is the clipped quadrature
    difference $\sqrt{\max(\sigma_\text{data}^2 - \sigma_\text{tech}^2,\,0)}$ computed
    per sample. It is noisier than, and biased upward relative to, the aggregated value the
    figures show, because the clipping at zero happens before averaging rather than after.
    The figure bars come from `desync_means`, which averages the variances (weighted by
    `group_size`) and clips once at the end.
    """)
    return


@app.cell
def _(np):
    # Cell types shown in the mammal figure (FIGURE_MAMMAL.py good_ct)
    good_ct_mammal = np.array(
        [
            "AORTA_Fibroblast",
            "AORTA_Smc",
            "LIVER_Hepatocyte",
            "SKIN_Fibroblast",
            "SKIN_Lyve+_Macrophage",
        ]
    )

    # Clock neuron groups shown in the Drosophila figure (FIGURE_DROSO.py good_ct).
    # In the droso results `context` is "<celltype>_<CT|ZT>"; CT is constant darkness (DD),
    # ZT is the light-dark entrained condition (LD).
    good_ct_droso = np.array(
        [
            "DN1p_CNMa_AstC",
            "DN1p_Rh7",
            "LNd_NPF",
            "s-LNv",
        ]
    )
    condition_map = {"CT": "DD", "ZT": "LD"}
    return condition_map, good_ct_droso, good_ct_mammal


@app.cell
def _(RUN_SUFFIX, droso_result_path, pd, result_path):
    # Raw per-(context, sample_name) desync frames. NOT passed through desync_means,
    # which is what collapses ZT away in the figures.
    df_desync_ccg = pd.read_csv(
        result_path + f"ccg{RUN_SUFFIX}_desync_run.csv", index_col=0
    )
    df_desync_big = pd.read_csv(
        result_path + f"big{RUN_SUFFIX}_desync_run.csv", index_col=0
    )
    df_desync_dry = pd.read_csv(
        droso_result_path + f"dry{RUN_SUFFIX}_desync_run.csv", index_col=0
    )
    return df_desync_big, df_desync_ccg, df_desync_dry


@app.cell
def _(df_desync_big, df_desync_ccg, good_ct_mammal, pd):
    _frames = []
    for _set_name, _df in [("Clock-Reference", df_desync_ccg), ("Extended-Set", df_desync_big)]:
        _sub = _df[_df["context"].isin(good_ct_mammal)].copy()
        _sub["gene_set"] = _set_name
        _frames.append(_sub)

    tab_mammal = pd.concat(_frames, ignore_index=True)
    tab_mammal["celltype_name"] = (
        tab_mammal["celltype"].str.replace("_", " ", regex=False)
        .str.replace("Lyve+", "Lyve1+", regex=False)
    )
    tab_mammal["organ_name"] = tab_mammal["organ"].str.capitalize()
    tab_mammal = tab_mammal.sort_values(
        ["organ", "celltype", "gene_set", "ext_time_hours", "sample_name"]
    )
    tab_mammal
    return (tab_mammal,)


@app.cell
def _(condition_map, df_desync_dry, good_ct_droso):
    tab_droso = df_desync_dry.copy()
    tab_droso["celltype"] = tab_droso["context"].apply(
        lambda s: "_".join(s.split("_")[:-1])
    )
    tab_droso["condition"] = tab_droso["context"].apply(lambda s: s.split("_")[-1])
    tab_droso["condition_name"] = tab_droso["condition"].map(condition_map)
    tab_droso = tab_droso[tab_droso["celltype"].isin(good_ct_droso)].copy()
    tab_droso["celltype_name"] = tab_droso["celltype"].str.replace(
        "_", " ", regex=False
    )
    tab_droso = tab_droso.sort_values(
        ["celltype", "condition_name", "ext_time_hours"]
    )
    tab_droso
    return (tab_droso,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## LaTeX
    """)
    return


@app.function
def sigma_latex_table(df, caption, label, extra_cols=None, sample_col=False):
    """
    Render one per-sample sigma table as LaTeX (booktabs).

    df must carry ext_time_hours, group_size, Data_cSTD, Technical_cSTD, Bio_cSTD.
    `extra_cols` is a list of (column, header) pairs inserted before ZT, used for the
    gene-set column (mammal) and the condition column (Drosophila).
    `sample_col` adds the sample identifier, needed wherever a ZT has replicate samples
    (liver and skin); Drosophila has one sample per ZT so it is left off there.

    A non-finite Bio_cSTD means the estimated technical floor came out at or above the
    observed spread, so the quadrature difference is negative and sigma_bio is not
    resolvable for that sample. Those cells render as 0* rather than NaN.
    """
    extra_cols = extra_cols or []
    out = df.copy()

    cols, headers = [], []
    for col, header in extra_cols:
        cols.append(col)
        headers.append(header)

    if sample_col:
        cols.append("sample_name")
        headers.append("Sample")

    out["_zt"] = out["ext_time_hours"].astype(int)
    cols += ["_zt", "group_size"]
    headers += ["ZT [h]", "$n$ cells"]

    for _col, _head in [
        ("Data_cSTD", r"$\sigma_{\text{data}}$ [h]"),
        ("Technical_cSTD", r"$\sigma_{\text{tech}}$ [h]"),
        ("Bio_cSTD", r"$\sigma_{\text{bio}}$ [h]"),
    ]:
        # v != v is the NaN test; avoids referencing pandas from this top-level function
        out[_col] = out[_col].map(
            lambda v: r"$0^{*}$" if v != v else f"{v:.2f}"
        )
        cols.append(_col)
        headers.append(_head)

    out = out[cols]
    out.columns = headers

    body = out.to_latex(
        index=False,
        column_format="l" * (len(extra_cols) + int(sample_col)) + "rr" + "rrr",
        escape=False,
        caption=caption,
        label=label,
        position="H",
    )
    return body


@app.cell
def _(tab_mammal):
    tex_mammal = ""
    for _ct in tab_mammal["context"].unique():
        _sub = tab_mammal[tab_mammal["context"] == _ct]
        _organ = _sub["organ_name"].iloc[0]
        _name = _sub["celltype_name"].iloc[0]
        tex_mammal += sigma_latex_table(
            _sub,
            caption=(
                f"Per-sample phase dispersion for {_organ} {_name}. "
                "One row per sequenced sample; ZT gives the sampling time of that sample. "
                "Entries marked $0^{*}$ are samples where the estimated technical floor "
                "reaches the observed spread, leaving no resolvable biological component."
            ),
            label=f"tab:sigma_{_ct}",
            extra_cols=[("gene_set", "Gene set")],
            sample_col=True,
        )
        tex_mammal += "\n"
    print(tex_mammal)
    return (tex_mammal,)


@app.cell
def _(tab_droso):
    tex_droso = ""
    for _ct in tab_droso["celltype"].unique():
        _sub = tab_droso[tab_droso["celltype"] == _ct]
        _name = _sub["celltype_name"].iloc[0]
        tex_droso += sigma_latex_table(
            _sub,
            caption=(
                f"Per-sample phase dispersion for {_name} clock neurons "
                "in light-dark (LD) and constant darkness (DD). One sample per ZT. "
                "Entries marked $0^{*}$ are samples where the estimated technical floor "
                "reaches the observed spread, leaving no resolvable biological component."
            ),
            label=f"tab:sigma_droso_{_ct}",
            extra_cols=[("condition_name", "Condition")],
        )
        tex_droso += "\n"
    print(tex_droso)
    return (tex_droso,)


@app.cell
def _(os, table_path, tex_droso, tex_mammal):
    os.makedirs(table_path, exist_ok=True)

    _header = (
        "% Auto-generated by nb/_FIGURES_marimo/TABLE_sigmas.py -- do not edit by hand.\n"
        "% Requires \\usepackage{booktabs} and \\usepackage{float} in the preamble.\n\n"
    )
    _body = (
        _header
        + "% ===== Mammalian datasets =====\n\n"
        + tex_mammal
        + "\n% ===== Drosophila clock neurons =====\n\n"
        + tex_droso
    )

    _out_tex = table_path + "sigma_per_zt.tex"
    with open(_out_tex, "w") as _f:
        _f.write(_body)
    print("wrote", _out_tex)
    return


@app.cell
def _(pd, tab_droso, tab_mammal, table_path):
    # Flat CSV of the same numbers, for the record / Zenodo deposit.
    _keep = [
        "dataset",
        "context",
        "sample_name",
        "ext_time_hours",
        "group_size",
        "Data_cSTD",
        "Technical_cSTD",
        "Bio_cSTD",
    ]

    _m = tab_mammal.copy()
    _m["dataset"] = _m["organ_name"] + " " + _m["celltype_name"] + " (" + _m["gene_set"] + ")"

    _d = tab_droso.copy()
    _d["dataset"] = "Drosophila " + _d["celltype_name"] + " (" + _d["condition_name"] + ")"

    _csv = pd.concat([_m[_keep], _d[_keep]], ignore_index=True)
    _out_csv = table_path + "sigma_per_zt.csv"
    _csv.to_csv(_out_csv, index=False)
    print("wrote", _out_csv)
    _csv
    return


if __name__ == "__main__":
    app.run()
