#!/usr/bin/env bash
#
# Regenerate every paper figure by executing each marimo notebook headlessly.
# `marimo export html` RUNS all cells (so the fig.savefig / save_files side effects
# fire); each figure is written to plot/FIGURES/<NAME>.{pdf,svg}. The exported HTML
# is a throwaway (kept in _html_exports/ for inspection).
#
# Notebooks load whichever inference run their top-of-file switch selects
# (default SOFT=True, KILL_AMPS=False -> the '_soft_nokillamps' / '_nokillamps'
# results). Run experiments/run_realdata_nokillamps.sh FIRST so those result files
# exist, otherwise the real-data notebooks fail with FileNotFoundError (the script
# continues and reports them at the end).
#
# Run from anywhere with the `torch` conda env, e.g.:
#   conda run -n torch bash nb/_FIGURES_marimo/run_all_figures.sh
# (or `conda activate torch` first, then bash nb/_FIGURES_marimo/run_all_figures.sh).

cd "$(dirname "$0")"            # nb/_FIGURES_marimo
export MPLBACKEND=Agg          # headless plotting

OUT_DIR="_html_exports"
mkdir -p "$OUT_DIR"

# Notebooks to run (the TABLE_* notebooks write tables, not figures, but are included
# so a single command regenerates every artifact in this folder).
NOTEBOOKS=(
    FIGURE_1.py
    FIGURE_1_S.py
    FIGURE_CELLS_FISH.py
    FIGURE_CELLS_S.py
    FIGURE_MAMMAL.py
    FIGURE_MAMMAL_S.py
    FIGURE_IMMUNE.py
    FIGURE_DROSO.py
    FIGURE_DROSO_S.py
    FIGURE_FLASH_CIRC_S.py
    FIGURE_UNCERTAINTY_S.py
    FIGURE_SIGMA_BIO_FISH_S.py
    FIGURE_SIGMA_BIO_RNASEQ_S.py
    TABLE_genes.py
    TABLE_sigmas.py
)

ok=()
failed=()
for nb in "${NOTEBOOKS[@]}"; do
    echo ""
    echo "=== Running ${nb} ==="
    if marimo export html "${nb}" -o "${OUT_DIR}/${nb%.py}.html" -f; then
        echo "--- OK: ${nb}"
        ok+=("${nb}")
    else
        echo "--- FAILED: ${nb} (see error above)"
        failed+=("${nb}")
    fi
done

echo ""
echo "=================================================="
echo "DONE. ${#ok[@]} ok, ${#failed[@]} failed."
if [ "${#failed[@]}" -gt 0 ]; then
    echo "Failed notebooks:"
    for nb in "${failed[@]}"; do echo "  - ${nb}"; done
    exit 1
fi
