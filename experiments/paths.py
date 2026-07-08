"""
Machine-independent path resolution for the experiments/ run scripts.

Same idea as nb/_FIGURES_marimo/paths.py: every path the figure-generating
experiments touch lives INSIDE context_repo, so the repo root is resolved from
THIS file's own location -- it works on beast, mac, or any fresh clone with no
hardcoded /home/... or /Users/... path and no registry to maintain.

Use from an experiment script:

    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from paths import REPO, DATA, RESULTS
    # REPO/DATA/RESULTS all end with a trailing os.sep, so existing
    # `main_path + "data/"` / `data_path + "foo.h5ad"` concatenation keeps working.
    main_path = REPO

REPO / DATA / RESULTS all end with a trailing os.sep.
"""

import os

# this file lives at <context_repo>/experiments/paths.py
# -> the repo root is one directory up.
REPO = (
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    + os.sep
)

DATA = os.path.join(REPO, "data") + os.sep
RESULTS = os.path.join(REPO, "results") + os.sep
PLOT = os.path.join(REPO, "plot") + os.sep
