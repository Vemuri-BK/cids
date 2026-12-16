#!/bin/bash
# E3b step 2: train the out-of-fold nnU-Net folds 1..5 (250 epochs each, plain nnU-Net plans) with validation
# softmax saved (--npz). Fold k+1 holds out S3k outer fold k (see scripts/make_nnunet_oof_splits.py).
# One fold takes about 4.7 h on an A5000 (250 epochs x ~67 s). Run one tmux session per GPU, e.g.
#   tmux new -s oof0  ->  bash scripts/run_nnunet_oof.sh train 0 1 2 3
#   tmux new -s oof1  ->  bash scripts/run_nnunet_oof.sh train 1 4 5
#   bash scripts/run_nnunet_oof.sh status
set -u
STEP="${1:-}"
source ~/nnunet/env.sh
source ~/venvs/nnunet/bin/activate
export nnUNet_compile=f nnUNet_n_proc_DA=4 BLOSC_NTHREADS=1 PYTHONUNBUFFERED=1
DS=501
DSNAME=Dataset501_MAMAMIA3ch
TR=nnUNetTrainer_250epochs
BASE="$nnUNet_results/$DSNAME/${TR}__nnUNetPlans__3d_fullres"

case "$STEP" in
  train)
    GPU="${2:?usage: train <gpu> <fold...>}"; shift 2
    export CUDA_VISIBLE_DEVICES=$GPU
    python - <<'PY'
import json, os
s = json.load(open(os.path.join(os.environ["nnUNet_preprocessed"], "Dataset501_MAMAMIA3ch", "splits_final.json")))
if len(s) < 6:
    raise SystemExit("splits_final.json has no out-of-fold splits: run scripts/make_nnunet_oof_splits.py --write")
PY
    [ $? -eq 0 ] || exit 1
    for F in "$@"; do
      OUT="$BASE/fold_$F"; LOG=~/nnunet/oof_fold$F.log
      for try in $(seq 1 20); do
        if [ -f "$OUT/checkpoint_final.pth" ] && [ -n "$(ls $OUT/validation/*.npz 2>/dev/null)" ]; then
          echo "fold $F finished" | tee -a "$LOG"; break; fi
        RESUME=""; { [ -f "$OUT/checkpoint_latest.pth" ] || [ -f "$OUT/checkpoint_best.pth" ]; } && RESUME="--c"
        echo "=== fold $F attempt $try $(date) gpu $GPU resume=[$RESUME] ===" | tee -a "$LOG"
        nnUNetv2_train $DS 3d_fullres $F -tr $TR --npz $RESUME 2>&1 | tee -a "$LOG"
        if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "fold $F exited normally" | tee -a "$LOG"; break; fi
        echo "crashed, retrying in 60 s" | tee -a "$LOG"; sleep 60
      done
    done
    ;;
  status)
    for F in 1 2 3 4 5; do
      OUT="$BASE/fold_$F"
      E=$(grep -ohE "Epoch [0-9]+" "$OUT"/training_log_*.txt 2>/dev/null | tail -1)
      N=$(ls "$OUT"/validation/*.npz 2>/dev/null | wc -l)
      echo "fold $F: ${E:-not started} | validation npz $N | final $( [ -f $OUT/checkpoint_final.pth ] && echo yes || echo no )"
    done
    ;;
  *)
    echo "usage: bash scripts/run_nnunet_oof.sh {train <gpu> <fold...>|status}"; exit 1 ;;
esac
