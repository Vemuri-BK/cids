#!/bin/bash
# Install U-Mamba (Ma et al. 2024, nnU-Net v2 based) in its OWN environment; nothing else is touched.
# Only installs and checks; it does NOT train. Log: ~/nnunet/umamba_setup.log
# Usage (server, inside tmux):  bash scripts/setup_umamba.sh
set -u
LOG=~/nnunet/umamba_setup.log
mkdir -p ~/nnunet
exec > >(tee -a "$LOG") 2>&1
echo "=== U-Mamba setup $(date) ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
which python3.10 && PY=python3.10 || PY=python3
echo "python: $($PY --version)  | nvcc: $(nvcc --version 2>/dev/null | tail -1 || echo 'not found')"

if [ ! -d ~/venvs/umamba ]; then $PY -m venv ~/venvs/umamba; fi
source ~/venvs/umamba/bin/activate
pip install -U pip wheel setuptools packaging ninja
# torch 2.0.1 (U-Mamba README) has no wheel for this Python; torch 2.4.1 + CUDA 11.8 has prebuilt
# causal-conv1d 1.4.0 / mamba-ssm 2.2.2 wheels (downloaded, not compiled)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118 || { echo "STEP FAILED: torch"; exit 1; }
# no nvcc on this server -> install the prebuilt wheels directly (built for torch 2.4, CUDA 11.8, Python 3.12)
CC1D=https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.4.0/causal_conv1d-1.4.0+cu118torch2.4cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
MSSM=https://github.com/state-spaces/mamba/releases/download/v2.2.2/mamba_ssm-2.2.2+cu118torch2.4cxx11abiFALSE-cp312-cp312-linux_x86_64.whl
pip install "$CC1D" || { echo "STEP FAILED: causal-conv1d"; exit 1; }
pip install "$MSSM" || { echo "STEP FAILED: mamba-ssm"; exit 1; }
[ -d ~/U-Mamba ] || git clone https://github.com/bowang-lab/U-Mamba ~/U-Mamba || { echo "STEP FAILED: git clone"; exit 1; }
pip install -e ~/U-Mamba/umamba || { echo "STEP FAILED: umamba package"; exit 1; }
# newest transformers needs torch >= 2.6 and drops names mamba-ssm 2.2.2 imports
pip install "transformers==4.43.4" || { echo "STEP FAILED: transformers pin"; exit 1; }

echo "--- import + GPU check (GPU 0) ---"
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
import torch
from mamba_ssm import Mamba
x = torch.randn(2, 64, 16, device="cuda")
y = Mamba(d_model=16).cuda()(x)
print("mamba forward OK", tuple(y.shape), "| torch", torch.__version__, "| cuda", torch.version.cuda)
import nnunetv2, os
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerUMambaBot import nnUNetTrainerUMambaBot  # noqa: F401
print("U-Mamba trainer import OK | nnunetv2 at", os.path.dirname(nnunetv2.__file__))
PY
rc=$?
[ "$rc" -eq 0 ] && echo "SETUP OK $(date)" || echo "STEP FAILED: check (exit $rc)"
