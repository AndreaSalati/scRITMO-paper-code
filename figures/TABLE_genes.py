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

    return cr, np, pickle, sr


@app.cell
def _():
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path
    data_path = _main_path + 'data/'
    plot_path = _main_path + 'plot/separate/'
    result_path = _main_path + 'results/separate/'
    # ===== result-variant switches (which inference run to load) =====
    # SOFT=True  -> soft Von-Mises phi_g prior (k_beta=2);  False -> hard-fixed run
    # KILL_AMPS=False (standard) keeps template amplitudes;  True -> old kill_amps run
    SOFT = True
    KILL_AMPS = False
    RUN_SUFFIX = ("_soft" if SOFT else "") + ("" if KILL_AMPS else "_nokillamps")
    return RUN_SUFFIX, result_path


@app.cell
def _(RUN_SUFFIX, pickle, result_path):
    with open(result_path + f"params_big{RUN_SUFFIX}.pkl", "rb") as f:
        params_big_scritmo = pickle.load(f)

    keys = list(params_big_scritmo.keys())
    return (keys,)


@app.cell
def _(cr, keys):
    _key = keys[0]
    print(_key)
    _organ, _celltype = _key.split('_')
    _par = cr.get_params_g(_organ, _celltype, fname_list='gene_set_BIG_withImmune.json')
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
def _(cr, good_ct):
    for _oct in good_ct:
        _organ = _oct.split('_')[0]
        _celltype = '_'.join(_oct.split('_')[1:])
        _celltype_name = ' '.join(_celltype.split('_'))
        print(_organ, _celltype)
        _par = cr.get_params_g(_organ, _celltype, fname_list='gene_set_BIG_withImmune.json')
    return


@app.cell
def _(cr, good_ct):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
    import json
    _wb = Workbook()
    # Initialize workbook
    _wb.remove(_wb.active)
    for _oct in good_ct:  # Remove default sheet
        _organ = _oct.split('_')[0]
    # Iterate through good_ct values
        _celltype = '_'.join(_oct.split('_')[1:])
        _celltype_name = ' '.join(_celltype.split('_'))
        params = cr.get_params_g(_organ, _celltype, fname_list='gene_set_BIG_withImmune.json')
        sheet_name = _oct[:31]
        _sheet = _wb.create_sheet(title=sheet_name)
        _sheet['A1'] = 'Organ'  # Get parameters from your cr object
        _sheet['B1'] = _organ
        _sheet['A2'] = 'Cell Type'
        _sheet['B2'] = _celltype_name  # Create a new sheet with the oct value as the sheet name
        for _cell in ['A1', 'A2']:  # Excel sheet names have a 31-character limit
            _sheet[_cell].font = Font(bold=True)
            _sheet[_cell].fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')
        _gene_cell = _sheet.cell(row=4, column=1)
        _gene_cell.value = 'Gene'
        _gene_cell.font = Font(bold=True)
        _gene_cell.fill = PatternFill(start_color='E0E0E0', end_color='E0E0E0', fill_type='solid')
        for _col_idx, _col_name in enumerate(params.columns, 2):
            _cell = _sheet.cell(row=4, column=_col_idx)  # Add header information
            _cell.value = _col_name
            _cell.font = Font(bold=True)
            _cell.fill = PatternFill(start_color='E0E0E0', end_color='E0E0E0', fill_type='solid')
        for _row_idx, (_gene_name, _row_data) in enumerate(params.iterrows(), 5):
            _sheet.cell(row=_row_idx, column=1).value = _gene_name
            for _col_idx, _value in enumerate(_row_data, 2):
                _sheet.cell(row=_row_idx, column=_col_idx).value = _value  # Format headers
        _sheet.column_dimensions['A'].width = 25
        _sheet.column_dimensions['B'].width = 40
    _output_path = 'good_ct_parameters.xlsx'
    _wb.save(_output_path)
    # Save the workbook
    print(f'Excel file created: {_output_path}')  # Write DataFrame starting at row 4  # Write column headers  # Write DataFrame rows  # Adjust column widths
    return Font, PatternFill, Workbook


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # latex table
    """)
    return


@app.function
def create_latex_table(par, organ, celltype, sort_by=None):
    """
    Create a LaTeX table from parameters dataframe with selected columns and pretty names.

    Parameters:
    par : pd.DataFrame
        Parameters dataframe containing gene information
    organ : str
        Organ name for caption    celltype : str
        Cell type name for caption
    Returns:
    str : LaTeX formatted table
    """
    selected_cols = ['log10_mean', 'log2fc', 'phase', 'r2', 'pvalue_correctedBH']  # Select relevant columns
    df_subset = par[selected_cols].copy()
    df_subset = df_subset.sort_values(by=sort_by, ascending=False) if sort_by else df_subset
    n_genes = df_subset.shape[0]
    pretty_names = {'log10_mean': 'Mean (log10)', 'log2fc': 'Log2 FC', 'phase': 'Phase', 'r2': 'R²', 'pvalue_correctedBH': 'p-value (BH)'}
    df_subset.rename(columns=pretty_names, inplace=True)
    latex_table = df_subset.to_latex(index=True, caption=f'Parameters for {organ} - {celltype} (n={n_genes})', label=f'tab:{organ}_{celltype}')
    return latex_table  # Create pretty column names  # Generate LaTeX table, add the organ and cell type as a caption


@app.cell
def _(cr, good_ct):
    _key = good_ct[4]
    _organ = _key.split('_')[0]
    _celltype = '_'.join(_key.split('_')[1:])
    _celltype_name = ' '.join(_key.split('_')[1:])
    _par = cr.get_params_g(_organ, _celltype, fname_list='gene_set_BIG_withImmune.json')
    latex_output = create_latex_table(_par, organ=_organ, celltype=_celltype_name, sort_by='log2fc')
    # Generate the table
    print(latex_output)
    return


@app.cell
def _(cr, good_ct):
    str_total = ''
    for _oct in good_ct:
        _organ = _oct.split('_')[0]
        _celltype = '_'.join(_oct.split('_')[1:])
        _celltype_name = ' '.join(_celltype.split('_'))
        print(_organ, _celltype)
        _par = cr.get_params_g(_organ, _celltype, fname_list='gene_set_BIG_withImmune.json')
        table = create_latex_table(_par, organ=_organ, celltype=_celltype_name, sort_by='log2fc')
        table += '\n\n \\clearpage'
        str_total += table  # add to the string a couple of break lines
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # droso
    """)
    return


@app.cell
def _(sr):
    import os as _os, sys as _sys
    _HERE = _os.path.dirname(_os.path.abspath(__file__))
    if _HERE not in _sys.path:
        _sys.path.insert(0, _HERE)
    from paths import REPO as _main_path
    path_params = _main_path + 'data/params_g/DROSOPHILA/'
    params_g_droso = sr.Beta(path_params + 'dry_best.csv')
    return (params_g_droso,)


@app.cell
def _(Font, PatternFill, Workbook, params_g_droso):
    _wb = Workbook()
    _sheet = _wb.active
    _sheet.title = 'Drosophila_brain'
    _gene_cell = _sheet.cell(row=1, column=1)
    _gene_cell.value = 'Gene'
    _gene_cell.font = Font(bold=True)
    _gene_cell.fill = PatternFill(start_color='E0E0E0', end_color='E0E0E0', fill_type='solid')
    for _col_idx, _col_name in enumerate(params_g_droso.columns, 2):
    # Write column headers
        _cell = _sheet.cell(row=1, column=_col_idx)
        _cell.value = _col_name
        _cell.font = Font(bold=True)
        _cell.fill = PatternFill(start_color='E0E0E0', end_color='E0E0E0', fill_type='solid')
    for _row_idx, (_gene_name, _row_data) in enumerate(params_g_droso.iterrows(), 2):
        _sheet.cell(row=_row_idx, column=1).value = _gene_name
        for _col_idx, _value in enumerate(_row_data, 2):
    # Write DataFrame rows
            _sheet.cell(row=_row_idx, column=_col_idx).value = _value
    for _col_idx, _col_name in enumerate(params_g_droso.columns, 2):
        _sheet.column_dimensions[_sheet.cell(row=1, column=_col_idx).column_letter].width = 20
    _sheet.column_dimensions['A'].width = 20
    _output_path = 'Drosophila_brain.xlsx'
    # Adjust column widths
    # Save the workbook
    _wb.save(_output_path)
    return


if __name__ == "__main__":
    app.run()
