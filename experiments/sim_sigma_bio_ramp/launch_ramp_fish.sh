#!/bin/bash
# Supplementary Figure S8: SABER-FISH digital twin with a ramp / constant sigma_bio,
# 10 replicates per profile. Needs results/smFISH/smFISH_cmodel_nokillamps.pkl (experiments/smfish.py).
# Output: results/sigma_bio_ramp/sim_ramp_fish_{shell1,shell2,trend,frame,grid}.csv
cd "$(dirname "$0")"
OUT="$(cd ../.. && pwd)/results/sigma_bio_ramp/sim_ramp_fish"
mkdir -p "$(dirname "$OUT")"
python run_sim_ramp_fish_parallel.py \
    --replicates 10 --max-workers 3 --skip-existing \
    --out "$OUT" 2>&1 | tee -a "${OUT}_parallel.log"
