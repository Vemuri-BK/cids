#!/bin/bash
# U-Mamba (UMambaBot, state-space family) out-of-fold folds 1..5, 250 epochs each, validation softmax saved (--npz);
# same splits as the E3b nnU-Net / B1 ResEnc folds (fold k+1 holds out S3k outer fold k). Plain nnU-Net plans.
# U-Mamba ships its own (older) nnU-Net v2, whose preprocessed format differs from the newer nnU-Net used for ResEnc,
# so it gets its OWN preprocessed and results folders; the existing nnU-Net / ResEnc folders are never written.
#   ~/nnunet/umamba/preprocessed   ~/nnunet/umamba/results   logs ~/nnunet/umamba_*.log
# Steps (server, inside tmux):
#   bash scripts/run_umamba_oof.sh preprocess        # plan + preprocess Dataset501 (CPU), copy splits_final.json
#   bash scripts/run_umamba_oof.sh smoke 0           # 2 epochs, fold 1, separate trainer folder (GPU 0)
#   bash scripts/run_umamba_oof.sh train 0 1 2 3 4 5 # main run on GPU 0, auto-resume after crashes
#   bash scripts/run_umamba_oof.sh all 0             # preprocess -> smoke -> train 1..5; stops if a step fails
#   bash scripts/run_umamba_oof.sh status
set -u
STEP="${1:-}"
source ~/nnunet/env.sh                                    # nnUNet_raw (shared, read only)
MAIN_PRE="$nnUNet_preprocessed"
export nnUNet_preprocessed=~/nnunet/umamba/preprocessed nnUNet_results=~/nnunet/umamba/results
mkdir -p "$nnUNet_preprocessed" "$nnUNet_results"
source ~/venvs/umamba/bin/activate
export nnUNet_compile=f nnUNet_n_proc_DA=4 PYTHONUNBUFFERED=1
DS=501
DSNAME=Dataset501_MAMAMIA3ch
TR=nnUNetTrainerUMambaBot_250epochs
TRS=nnUNetTrainerUMambaBot_2epochs
TRDIR=~/U-Mamba/umamba/nnunetv2/training/nnUNetTrainer
BASE="$nnUNet_results/$DSNAME/${TR}__nnUNetPlans__3d_fullres"

make_trainers() {                                         # 250-epoch and 2-epoch versions of the U-Mamba trainer
  for N in 250 2; do
    cat > "$TRDIR/nnUNetTrainerUMambaBot_${N}epochs.py" <<PY
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerUMambaBot import nnUNetTrainerUMambaBot


class nnUNetTrainerUMambaBot_${N}epochs(nnUNetTrainerUMambaBot):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_epochs = ${N}
PY
  done
}

preprocess() {
  if [ -f "$nnUNet_preprocessed/$DSNAME/nnUNetPlans.json" ] && [ -d "$nnUNet_preprocessed/$DSNAME/nnUNetPlans_3d_fullres" ]; then
    echo "preprocessed data exists, skipping plan + preprocess"
  else
    nnUNetv2_plan_and_preprocess -d $DS -c 3d_fullres -np 8 2>&1 | tee ~/nnunet/umamba_preprocess.log
    [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "PREPROCESS FAILED"; return 1; }
  fi
  cp "$MAIN_PRE/$DSNAME/splits_final.json" "$nnUNet_preprocessed/$DSNAME/splits_final.json"
  python - <<'PY'
import json, os
s = json.load(open(os.path.join(os.environ["nnUNet_preprocessed"], "Dataset501_MAMAMIA3ch", "splits_final.json")))
print("splits_final.json:", len(s), "splits | fold 1 train", len(s[1]["train"]), "val", len(s[1]["val"]))
if len(s) < 6:
    raise SystemExit("splits_final.json has no out-of-fold splits")
PY
}

smoke() {
  export CUDA_VISIBLE_DEVICES="$1"
  make_trainers
  LOG=~/nnunet/umamba_smoke.log
  echo "=== smoke $(date) gpu $1 ===" | tee -a "$LOG"
  nnUNetv2_train $DS 3d_fullres 1 -tr $TRS 2>&1 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "SMOKE FAILED"; return 1; }
  grep -E "epoch_time|Epoch time|train_loss|Pseudo dice" "$LOG" | tail -6
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
  echo "SMOKE OK $(date)"
}

train() {
  GPU="$1"; shift
  export CUDA_VISIBLE_DEVICES=$GPU
  make_trainers
  for F in "$@"; do
    OUT="$BASE/fold_$F"; LOG=~/nnunet/umamba_oof_fold$F.log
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
}

case "$STEP" in
  preprocess) preprocess ;;
  smoke) smoke "${2:?usage: smoke <gpu>}" ;;
  train) GPU="${2:?usage: train <gpu> <fold...>}"; shift 2; train "$GPU" "$@" ;;
  all) GPU="${2:?usage: all <gpu>}"; preprocess && smoke "$GPU" && train "$GPU" 1 2 3 4 5 ;;
  status)
    for F in 1 2 3 4 5; do
      OUT="$BASE/fold_$F"
      E=$(grep -ohE "Epoch [0-9]+" "$OUT"/training_log_*.txt 2>/dev/null | tail -1)
      N=$(ls "$OUT"/validation/*.npz 2>/dev/null | wc -l)
      echo "fold $F: ${E:-not started} | validation npz $N | final $( [ -f $OUT/checkpoint_final.pth ] && echo yes || echo no )"
    done
    ;;
  *) echo "usage: bash scripts/run_umamba_oof.sh {preprocess|smoke <gpu>|train <gpu> <fold...>|all <gpu>|status}"; exit 1 ;;
esac
