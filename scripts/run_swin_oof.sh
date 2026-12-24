#!/usr/bin/env bash
# B3: SwinUNETR out-of-fold on the 1,080 training patients, same 3 folds (fold3_*) and recipe as SegResNet-100.
# One queue per GPU, e.g.   bash scripts/run_swin_oof.sh 0 0 2     bash scripts/run_swin_oof.sh 1 1
# Resumable: s1 continues from <out>/last.pt; finished folds are skipped.
set -euo pipefail
GPU=$1; shift
cd ~/CIDS
for F in "$@"; do
  OUT=~/CIDS/outputs/swin_oof/fold${F}
  if [ -f "$OUT/heldout_summary.json" ]; then echo "== fold $F done, skipping"; continue; fi
  mkdir -p "$OUT"
  echo "== $(date) GPU $GPU: SwinUNETR fold $F"
  CUDA_VISIBLE_DEVICES=$GPU python -u scripts/s1_train_segresnet.py --arch swinunetr --cache_root ~/data \
      --splits configs/splits.csv --split_col fold3_${F} --eval_split heldout \
      --epochs 100 --save_prob --time_budget_h 40 --seed 42 --out "$OUT" 2>&1 | tee -a "$OUT/train.log"
done
echo "== $(date) queue on GPU $GPU finished"
