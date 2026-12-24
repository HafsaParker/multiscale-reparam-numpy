#!/usr/bin/env bash
# Reproduce every table and figure in the paper, from gradient checks to pruning.
#
# Trains plain, fixed-mix and RSF for each seed, then runs results, shape trace,
# pruning (layer + global + uniform), post-pruning fine-tuning and the compute card.
# Resumable: rerun after a disconnect and training continues from the last checkpoint.
#
# Override any default from the environment, e.g.:
#   SEEDS="0 1 2 3 4" EPOCHS=10 bash run_all.sh
set -euo pipefail

SEEDS="${SEEDS:-0 1 2}"          # >=3 for mean +- SD; 5 is better if time allows
WIDTH="${WIDTH:-half}"
EPOCHS="${EPOCHS:-10}"
DATA="${DATA:-data}"
RUNS="${RUNS:-runs}"
OUT="${OUT:-results}"
PRUNE_SEED="${PRUNE_SEED:-0}"    # seed used for the pruning figures/compute card
mkdir -p "$OUT"

echo "== gradient checks =="
python gradcheck.py | tee "$OUT/gradcheck.txt"

echo "== train/test disjointness =="
python data_check.py --data "$DATA" | tee "$OUT/data_check.txt"

echo "== tensor-shape trace =="
python shapes.py --width "$WIDTH" --out "$OUT"

echo "== training (seeds: $SEEDS) =="
for s in $SEEDS; do
  for k in plain fixed rsf; do
    python train.py --kind "$k" --seed "$s" --epochs "$EPOCHS" --width "$WIDTH" --out "$RUNS" --data "$DATA"
  done
done

echo "== results table + curves (mean +- SD across seeds) =="
python results.py --runs "$RUNS" --out "$OUT"

echo "== pruning (layer + global + uniform) =="
PRUNE_DIRS=""
for k in plain fixed rsf; do PRUNE_DIRS="$PRUNE_DIRS $RUNS/${k}_${WIDTH}_s${PRUNE_SEED}"; done
python prune_sensitivity.py --runs $PRUNE_DIRS --data "$DATA" --out "$OUT/prune"

echo "== post-pruning fine-tuning (50% global) =="
python finetune.py --runs $PRUNE_DIRS --data "$DATA" --out "$OUT/finetune" --sparsity 0.5 --epochs 2

echo "== compute card (single machine) =="
python compute_card.py --runs "$RUNS" --width "$WIDTH" --out "$OUT"

echo "DONE. Everything is under $OUT/"
