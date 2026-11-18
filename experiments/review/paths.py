"""
Repo-relative paths for the scripts in experiments/review/ (and the helpers that
experiments/sim_replicates_4tp/ imports from here).

These scripts were written during peer review against a machine registry; this
module exposes the same names, resolved from this file's location, so nothing
depends on an absolute path. Everything lives under the repo root:

    CONTEXT_REPO   repo root (no trailing separator)
    DATA_DIR       <repo>/data
    RESULTS_DIR    <repo>/results/review      outputs of the scripts in this folder
    SEPARATE_DIR   <repo>/results/separate    mammal per-cell runs (experiments/mammal_separate.py)
    CCG_PATH       <repo>/data/params_g/ccg_zhang_context.csv   Clock-Reference template
    CCG_REPO_PATH  same file
    FLASH_DATA     <repo>/data/tmp_3t3/circadian_yfp.h5ad        3T3 FLASH-seq
    PARAMS_ORG     <repo>/data/params_g/params_org.pkl           per-organ Zhang fits; only used by
                   run_disease_disentangle.organ_template, which no paper figure calls
"""

import os

CONTEXT_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DATA_DIR = os.path.join(CONTEXT_REPO, "data")
RESULTS_DIR = os.path.join(CONTEXT_REPO, "results", "review")
SEPARATE_DIR = os.path.join(CONTEXT_REPO, "results", "separate")
CCG_PATH = os.path.join(DATA_DIR, "params_g", "ccg_zhang_context.csv")
CCG_REPO_PATH = CCG_PATH
FLASH_DATA = os.path.join(DATA_DIR, "tmp_3t3", "circadian_yfp.h5ad")
PARAMS_ORG = os.path.join(DATA_DIR, "params_g", "params_org.pkl")

os.makedirs(RESULTS_DIR, exist_ok=True)
