#!/usr/bin/env bash
# Reproduce all Stage I results on the public dataset.
#   bash scripts/get_public_dataset.sh      # once
#   bash scripts/run_stage1.sh              # STRIDE=1 for full resolution (slow), default 3
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${DATA:-Dataset/Data}"
STRIDE="${STRIDE:-3}"          # use every k-th second of the TRAINING rows (neighbouring seconds are near-duplicates)
export PYTHONPATH=src

if [ "${SKIP_TUNE:-0}" != "1" ]; then
  python scripts/tune_models.py --data-dir "$DATA" --horizons 0 5 --stride 8 --n-iter 6
fi
python scripts/ablate_features.py --data-dir "$DATA"
# main comparison: standard split (seed 42), both targets, T+0 and T+5, trip- and vehicle-wise
python scripts/compare_models.py --data-dir "$DATA" --stride "$STRIDE"
# robustness: several random grouped splits for the 5-second forecast
python scripts/compare_models.py --data-dir "$DATA" --stride $((STRIDE * 2)) --horizons 5 --seeds 0 1 2 \
  --out results/public_dataset_robustness.csv
# final models (Extension Stacking with group-aware folds), saved under Models/
for target in co2 fuel; do
  for split in trip vehicle; do
    python -m fuelco2.train --data-dir "$DATA" --target "$target" --horizon 5 --split "$split" \
      --model ext_grouped_stacking --params results/tuned_params.json --stride "$STRIDE" \
      --results-json "results/final_${target}_${split}_h5.json"
  done
done
python scripts/build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 Co2_Notebook.ipynb Fuel_Notebook.ipynb
