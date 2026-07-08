"""
Machine-independent path resolution for the nb/_FIGURES_marimo/ figure notebooks.

Same idea as review/scripts/paths.py, but simpler: every path these figure
notebooks touch lives INSIDE context_repo, so the repo root is resolved from
THIS file's own location -- it works on beast, mac, or any fresh clone with no
registry to maintain (cross-repo / Obsidian paths are not needed here).

Use from a marimo notebook cell (underscore-prefixed locals keep marimo's
cell-unique-name rule happy and avoid clashing with the `os` from the imports
cell):

    @app.cell
    def _():
        import os as _os, sys as _sys
        _HERE = _os.path.dirname(_os.path.abspath(__file__))
        if _HERE not in _sys.path:
            _sys.path.insert(0, _HERE)
        from paths import REPO as main_path
        data_path = main_path + "data/"
        result_path = main_path + "results/separate/"
        return data_path, main_path, result_path

REPO / DATA / RESULTS / PLOT all end with a trailing os.sep, so the existing
`main_path + "data/"` / `data_path + "foo.h5ad"` string concatenation keeps
working unchanged.
"""

import os

# this file lives at <context_repo>/nb/_FIGURES_marimo/paths.py
# -> the repo root is two directories up.
REPO = (
    os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    )
    + os.sep
)

DATA = os.path.join(REPO, "data") + os.sep
RESULTS = os.path.join(REPO, "results") + os.sep
PLOT = os.path.join(REPO, "plot") + os.sep
