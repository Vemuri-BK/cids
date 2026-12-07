#!/bin/bash
# ResEnc-M nnU-Net baseline on our split (Dataset501_MAMAMIA3ch, fold 0 = 1080 train / 120 val).
# Usage (run inside tmux on the server):
#   bash scripts/run_resenc.sh check        # split, disk, GPU
#   bash scripts/run_resenc.sh preprocess   # plan + preprocess for ResEnc-M (CPU, ~30-90 min)
#   bash scripts/run_resenc.sh train        # 1000 epochs on GPU 0, auto-resume after crashes
#   bash scripts/run_resenc.sh status       # last log lines + current epoch
#   bash scripts/run_resenc.sh stop         # stop the run cleanly (kills the retry loop and nnU-Net)
set -u
STEP="${1:-}"
source ~/nnunet/env.sh
source ~/venvs/nnunet/bin/activate
export CUDA_VISIBLE_DEVICES=0 nnUNet_compile=f nnUNet_n_proc_DA=4 BLOSC_NTHREADS=1 PYTHONUNBUFFERED=1
DS=501
DSNAME=Dataset501_MAMAMIA3ch
PLANS=nnUNetResEncUNetMPlans
OUT="$nnUNet_results/$DSNAME/nnUNetTrainer__${PLANS}__3d_fullres/fold_0"
LOG=~/nnunet/resenc_train.log

case "$STEP" in
  check)
    python - <<'PY'
import json, os, torch
p = os.path.join(os.environ["nnUNet_preprocessed"], "Dataset501_MAMAMIA3ch", "splits_final.json")
s = json.load(open(p)); f0 = s[0]
print("split fold 0: train", len(f0["train"]), "| val", len(f0["val"]), "(expected 1080 / 120)")
x = torch.randn(4096, 4096, device="cuda:0"); (x @ x).sum().item()
free, total = torch.cuda.mem_get_info(0)
print("GPU 0:", torch.cuda.get_device_name(0), f"free {free/1e9:.1f} / {total/1e9:.1f} GB")
PY
    df -h "$nnUNet_preprocessed" | tail -1
    ;;
  preprocess)
    nnUNetv2_plan_and_preprocess -d $DS -pl nnUNetPlannerResEncM -c 3d_fullres -np 8 2>&1 | tee ~/nnunet/resenc_preprocess.log
    ;;
  train)
    for try in $(seq 1 20); do
      if [ -f "$OUT/checkpoint_final.pth" ]; then echo "training finished" | tee -a "$LOG"; break; fi
      # resume from checkpoint_latest (every 50 epochs) or, before the first one, checkpoint_best (saved whenever the
      # smoothed Dice improves; holds weights + optimizer + epoch). nnU-Net's --c tries final > latest > best.
      RESUME=""; { [ -f "$OUT/checkpoint_latest.pth" ] || [ -f "$OUT/checkpoint_best.pth" ]; } && RESUME="--c"
      echo "=== attempt $try $(date) resume=[$RESUME] ===" | tee -a "$LOG"
      nnUNetv2_train $DS 3d_fullres 0 -p $PLANS --npz $RESUME 2>&1 | tee -a "$LOG"
      if [ "${PIPESTATUS[0]}" -eq 0 ]; then echo "training exited normally" | tee -a "$LOG"; break; fi
      echo "crashed, retrying in 60 s" | tee -a "$LOG"; sleep 60
    done
    ;;
  status)
    tail -n 8 "$LOG"
    grep -ohE "Epoch [0-9]+" "$OUT"/training_log_*.txt 2>/dev/null | tail -1
    ls -la "$OUT" 2>/dev/null | grep -E "checkpoint|validation" || true
    ;;
  stop)
    tmux kill-session -t resenc 2>/dev/null || true
    pkill -f "nnUNetv2_train $DS" || true
    sleep 3
    if pgrep -f "nnUNetv2_train $DS" >/dev/null; then echo "still running: try again"; else echo "stopped"; fi
    ls -la "$OUT" 2>/dev/null | grep checkpoint || echo "no checkpoint yet"
    ;;
  *)
    echo "usage: bash scripts/run_resenc.sh {check|preprocess|train|status|stop}"; exit 1 ;;
esac
