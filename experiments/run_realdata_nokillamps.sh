#!/usr/bin/env bash
#
# Re-run all real-data figure experiments under the standard production regime:
#   fix_phase=False, k_beta=2, kill_amps=False
#
# Outputs land with a '_nokillamps' suffix (smfish/flash) or '_soft_nokillamps'
# (mammal/droso/liver/immune) so they do NOT clobber the older kill_amps=True
# results. Simulations are excluded here (already re-run via run_nokillamps.sh).
#
# Run from the repo root with the `torch` conda env, e.g.:
#   conda run -n torch bash experiments/run_realdata_nokillamps.sh
# (or `conda activate torch` first, then `bash experiments/run_realdata_nokillamps.sh`).

set -euo pipefail

cd "$(dirname "$0")/.."   # repo root

echo "=== [1/6] mammal_separate.py (big, ccg) ==="
for st in big ccg; do
    echo "--- mammal set_type=${st} ---"
    python experiments/mammal_separate.py --set_type "${st}" --k-beta 2 --no-kill-amps
done

echo "=== [2/6] droso_separate.py (dry) ==="
for st in dry; do
    echo "--- droso set_type=${st} ---"
    python experiments/droso_separate.py --set_type "${st}" --k-beta 2 --no-kill-amps
done

echo "=== [3/6] liver_sets.py (dry) ==="
python experiments/liver_sets.py --set_type dry --k-beta 2 --no-kill-amps

echo "=== [4/6] immune.py ==="
python experiments/immune.py --k-beta 2 --no-kill-amps

echo "=== [5/6] smfish.py (k_beta=2, kill_amps=False baked in) ==="
python experiments/smfish.py

echo "=== [6/6] flash_3t3.py (k_beta=2, kill_amps=False baked in) ==="
python experiments/flash_3t3.py
# genome-wide rhythmic-gene table (Fig 2 panel E); reads the cmodel just written
python experiments/flash_3t3_rgenes.py

echo "=== DONE: real-data nokillamps re-run complete ==="
