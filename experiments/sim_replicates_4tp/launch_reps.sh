#!/usr/bin/env bash
# Supplementary Figure S1F. Results go to results/simulations/replicates_4tp/.
# R2.4: few vs many biological replicates at 4 timepoints (0/6/12/18 h).
# 4, 8, 12 samples in total = 1, 2, 3 samples per timepoint, 500 cells per sample.
# sigma_bio low (~1 h) and high (~2.4 h), depths 3k/10k/30k, 10 Monte Carlo repeats.
# Estimators: twin (Eq. 14) and deconv_vector, plus the oracle floor.
# Usage: bash launch_reps.sh [max_workers]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RES="$(cd "$HERE/../.." && pwd)/results/simulations/replicates_4tp"
W="${1:-4}"
cd "$HERE"
# the GPU is shared: a shard can die of CUDA OOM, so retry each set (only missing shards rerun)
for S in 1 2 3; do
  for TRY in 1 2 3; do
    if python run_sim_deconv_parallel.py \
      --n-settings 6 --replicates 10 --max-workers "$W" --skip-existing \
      --out "$RES/sim_deconv_reps_spt$S" \
      --n-pop 4 --samples-per-tp "$S" --n-cells $((500 * 4 * S)) \
      --desync-levels low,high --seq-depths 3000,10000,30000 \
      --models twin,deconv_vector,oracle; then
      break
    fi
    echo "[launch_reps] spt$S attempt $TRY had failed shards, retrying"
  done
done
