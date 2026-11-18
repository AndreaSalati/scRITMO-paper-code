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
│   ├── sim_replicates_4tp/ #   few vs many biological replicates (Fig S1F)      -> results/simulations/replicates_4tp/
│   ├── sim_sigma_bio_ramp/ #   σ_bio changing over time, smFISH and scRNA-seq (Figs S8, S9) -> results/sigma_bio_ramp/
│   ├── review/             #   FLASH-seq φ_g nulls (Fig S6), per-cell uncertainty (Fig S7) -> results/review/
│   │                       #   + shared helpers (paths.py, _sim_common.py, run_disease_disentangle.py)
│   └── extra/              #   auxiliary / diagnostic scripts
└── nb/_FIGURES_marimo/     # marimo notebooks that assemble the paper figures (read results only)
    ├── paths.py
    ├── FIGURE_*.py         #   one notebook per figure / supplement
    ├── TABLE_genes.py      #   gene-parameter table
    ├── TABLE_sigmas.py     #   σ decomposition table (mammal + Drosophila)
    └── run_all_figures.sh  #   headless batch regen of every figure
```

The three subfolders `sim_replicates_4tp/`, `sim_sigma_bio_ramp/` and `review/`
were added during peer review. Each resolves its paths from its own location
(`experiments/review/paths.py` for the helpers), so nothing depends on an
absolute path.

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

   The simulations and analyses added during peer review (GPU recommended for
   the simulations):

   ```bash
   bash experiments/sim_replicates_4tp/launch_reps.sh          # Fig S1F
   bash experiments/sim_sigma_bio_ramp/launch_ramp_fish.sh     # Fig S8 (needs results/smFISH/smFISH_cmodel_nokillamps.pkl from smfish.py)
   bash experiments/sim_sigma_bio_ramp/launch_ramp_rnaseq.sh   # Fig S9
   python experiments/review/run_flash_phig_nulls.py           # Fig S6
   python experiments/review/run_sc_diagnostics.py             # Fig S7 (reads results/separate/ from mammal_separate.py)
   ```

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

Each notebook writes `plot/FIGURES/<name>.pdf`, where `<name>` is the file name
used in the manuscript.

| Paper figure | Output name | Figure notebook | Producing experiment |
|---|---|---|---|
| Fig 1 | `FIGURE_1` | `FIGURE_1.py` | `sim_attractor_depth_v2.py`, `sim_populations_v2_parallel.py`, `sim_amp_recovery_sigmabio.py` |
| Fig S1 | `S_FIGURE_1` | `FIGURE_1_S.py` | same as Fig 1; panel F: `sim_replicates_4tp/` |
| Fig 2 | `FIGURE_CELLS_FISH` | `FIGURE_CELLS_FISH.py`, `FIGURE_CELLS_panelE_goterm.py` | `flash_3t3.py`, `flash_3t3_rgenes.py` (3T3), `smfish.py` + `smfish_v2.py` (smFISH; Fig 2G reads the `_v2` desync) |
| Fig S2 | `S_FIGURE_CELLS` | `FIGURE_CELLS_S.py` | `flash_3t3.py`, `smfish.py`, `smfish_v2.py` |
| Fig 3 | `FIGURE_MAMMAL` | `FIGURE_MAMMAL.py` | `mammal_separate.py`, `liver_sets.py`, `tempo_comparison.py` |
| Fig S3 | `S_FIGURE_MAMMAL` | `FIGURE_MAMMAL_S.py` | `mammal_separate.py`, `tempo_comparison.py` |
| Fig S4 | `S_FIGURE_IMMUNE` | `FIGURE_IMMUNE.py` | `immune.py` |
| Fig 4 | `FIGURE_DROSO` | `FIGURE_DROSO.py` | `droso_separate.py` |
| Fig S5 | `S_FIGURE_DROSO` | `FIGURE_DROSO_S.py` | `droso_separate.py` |
| Fig S6 | `S_FIGURE_FLASH_CIRC` | `FIGURE_FLASH_CIRC_S.py` | `review/run_flash_phig_nulls.py` |
| Fig S7 | `S_FIGURE_UNCERTAINTY` | `FIGURE_UNCERTAINTY_S.py` | `review/run_sc_diagnostics.py` (on the `mammal_separate.py` runs) |
| Fig S8 | `S_FIGURE_SIGMA_BIO_FISH` | `FIGURE_SIGMA_BIO_FISH_S.py` | `sim_sigma_bio_ramp/run_sim_ramp_fish_parallel.py` |
| Fig S9 | `S_FIGURE_SIGMA_BIO_RNASEQ` | `FIGURE_SIGMA_BIO_RNASEQ_S.py` | `sim_sigma_bio_ramp/run_sim_ramp_rnaseq_parallel.py` |
| Supplementary tables | xlsx | `TABLE_genes.py` (gene parameters), `TABLE_sigmas.py` (σ decomposition) | `mammal_separate.py`, `droso_separate.py` |

The four main figures received final layout touches in Inkscape, so the notebook
PDFs match the published panels in content but not pixel for pixel.

## Citation

If you use this code, please cite the preprint (link above) and the `scRITMO`
package.
