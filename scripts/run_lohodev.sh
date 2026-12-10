#!/usr/bin/env bash
# Leave-one-hospital-out SegResNet (development data only; official test never read).
# Same recipe as SegResNet-100 (s1_train_segresnet.py defaults + 100 epochs), one model per held-out hospital.
# Two queues, one per GPU:   bash scripts/run_lohodev.sh 0 DUKE ISPY2     bash scripts/run_lohodev.sh 1 ISPY1 NACT
# Resumable: s1 continues from <out>/last.pt by itself; finished hospitals are skipped.
set -euo pipefail
GPU=$1; shift
cd ~/CIDS
for H in "$@"; do
  OUT=~/CIDS/outputs/lohodev/seg_${H}
  if [ -f "$OUT/heldout_summary.json" ]; then echo "== $H done, skipping"; continue; fi
  mkdir -p "$OUT"
  echo "== $(date) GPU $GPU: held-out hospital $H"
  CUDA_VISIBLE_DEVICES=$GPU python -u scripts/s1_train_segresnet.py --cache_root ~/data \
      --splits configs/splits_lohodev.csv --split_col lohodev_${H} --eval_split heldout \
      --epochs 100 --save_prob --time_budget_h 30 --seed 42 --out "$OUT" 2>&1 | tee -a "$OUT/train.log"
done
echo "== $(date) queue on GPU $GPU finished"
