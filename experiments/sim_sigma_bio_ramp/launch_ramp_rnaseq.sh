#!/bin/bash
# Supplementary Figure S9: scRNA-seq ramp / constant sigma_bio sweep, 5 replicates per setting.
# Resumable (--skip-existing). posterior-cell-chunk 5000 keeps 4 workers inside 24 GB.
# Output: results/sigma_bio_ramp/sim_ramp_rnaseq_{shell1,shell2,trend,frame,grid}.csv
cd "$(dirname "$0")"
OUT="$(cd ../.. && pwd)/results/sigma_bio_ramp/sim_ramp_rnaseq"
mkdir -p "$(dirname "$OUT")"
python run_sim_ramp_rnaseq_parallel.py \
    --replicates 5 --max-workers 4 --skip-existing --posterior-cell-chunk 5000 \
    --out "$OUT" 2>&1 | tee -a "${OUT}_parallel.log"
