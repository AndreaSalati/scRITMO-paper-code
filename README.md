# scRITMO-paper-code — paper reproducibility

Analysis code to reproduce the figures of the scRITMO paper, which infers
**circadian phase and rhythmicity from single-cell / single-molecule
transcriptomic data**. This repository is the clean, publication-facing companion
to the method package: it contains only the reproducible experiment scripts and
the figure-building notebooks, plus a map from each paper figure to the exact
run that produced its data.

- **Preprint:** https://www.biorxiv.org/content/10.64898/2026.03.30.715278v1.full
- **Method (`scRITMO` package):** https://github.com/AndreaSalati/scRITMO
- **Preprocessed data & inference outputs (Zenodo):** https://zenodo.org/records/21240566

## What's here

```
scRITMO-paper-code/
├── experiments/            # one self-contained .py per experiment: fit / simulate -> results/
│   ├── paths.py            #   machine-independent repo-root resolution (no hardcoded paths)
│   ├── mammal_separate.py  #   mammal atlas (liver / aorta / skin)
│   ├── liver_sets.py       #   liver gene-set analysis
│   ├── droso_separate.py   #   Drosophila clock neurons
│   ├── immune.py           #   immune cells (skin)
│   ├── smfish.py           #   smFISH
│   ├── smfish_v2.py        #   smFISH desync rerun + twin seeds (Fig 2G / S2 error bars)
│   ├── flash_3t3.py        #   3T3 FLASH-seq
│   ├── tempo_comparison.py #   scRITMO vs. TEMPO
│   ├── sim_*.py            #   simulation studies (attractor / depth / σ_bio / amplitude recovery)
│   ├── run_realdata_nokillamps.sh  # convenience driver for the real-data runs
│   └── extra/              #   auxiliary / diagnostic scripts
└── nb/_FIGURES_marimo/     # marimo notebooks that assemble the paper figures (read results only)
    ├── paths.py
    ├── FIGURE_*.py         #   one notebook per figure / supplement
    ├── TABLE_genes.py      #   gene-parameter table
    ├── TABLE_sigmas.py     #   σ decomposition table (mammal + Drosophila)
    └── run_all_figures.sh  #   headless batch regen of every figure
```

The two layers are decoupled: **`experiments/` produces** the CSV/PKL outputs
under `results/`; the **`nb/_FIGURES_marimo/` notebooks only read** those outputs
and render the panels. No figure notebook runs inference.

## Setup

The experiment scripts and figure notebooks import the **`scRITMO`** package
(install from https://github.com/AndreaSalati/scRITMO), plus the usual scientific
Python stack (`numpy`, `pandas`, `scanpy`/`anndata`, `torch`, `matplotlib`) and
[`marimo`](https://marimo.io) for the figure notebooks.

```bash
pip install marimo
pip install -e /path/to/scRITMO      # the method package
```

## Data

The raw and preprocessed AnnData objects, gene-parameter pickles, and the
inference outputs are **archived on Zenodo**:
https://zenodo.org/records/21240566

Both `experiments/paths.py` and `nb/_FIGURES_marimo/paths.py` resolve the repo
root from their own location and expect the data laid out under the repo root as:

```
scRITMO-paper-code/
├── data/        # inputs (.h5ad, gene-parameter pickles, gene sets)  -> from Zenodo
├── results/     # inference outputs (.csv, .pkl)  -> from Zenodo, or regenerated
└── plot/        # figures written here by the notebooks
```

Download the Zenodo archive and unpack `data/` (and, to skip recomputation,
`results/`) into the repo root. These directories are git-ignored.

## Reproducing the results

1. **Regenerate inference outputs** (optional — the Zenodo archive already
   contains them). Run the relevant script(s) in `experiments/`, e.g.

   ```bash
   python experiments/mammal_separate.py --k_beta 2
   # or drive the whole real-data set:
   bash experiments/run_realdata_nokillamps.sh
   ```

   The standard production inference regime uses a soft Von-Mises prior on the
   gene acrophases (`fix_phase=False`, `k_beta=2`); the imaging datasets keep
   their published prior strength (smFISH `k_beta=5`, 3T3 `k_beta=10`).

2. **Build the figures.** Each notebook can be opened interactively

   ```bash
   marimo edit nb/_FIGURES_marimo/FIGURE_MAMMAL.py
   ```

   or the whole set regenerated headlessly:

   ```bash
   bash nb/_FIGURES_marimo/run_all_figures.sh
   ```

   Panels are written to `plot/FIGURES/` as paired `.svg` + `.pdf`.

## Figure → experiment map

| Paper figure | Figure notebook | Producing experiment |
|---|---|---|
| Fig 1 / S1 | `FIGURE_1_v2.py`, `FIGURE_1_S_v2.py` | `sim_attractor_depth_v2.py`, `sim_populations_v2_parallel.py`, `sim_amp_recovery_sigmabio.py` |
| Fig 2 / S2 | `FIGURE_CELLS_FISH.py`, `FIGURE_CELLS_S.py` | `flash_3t3.py` (3T3), `smfish.py` + `smfish_v2.py` (smFISH; Fig 2G reads the `_v2` desync) |
| Fig 3 / S3 | `FIGURE_MAMMAL.py`, `FIGURE_MAMMAL_S.py`, `TABLE_genes.py`, `TABLE_sigmas.py` | `mammal_separate.py`, `liver_sets.py`, `tempo_comparison.py` |
| Fig S4 | `FIGURE_IMMUNE.py` | `immune.py` |
| Fig 4 / S5 | `FIGURE_DROSO.py`, `FIGURE_DROSO_S.py` | `droso_separate.py` |

## Citation

If you use this code, please cite the preprint (link above) and the `scRITMO`
package.
