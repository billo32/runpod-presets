#!/bin/bash
# Runs inside the pod. Persistent: /workspace/ideogram (global volume) — weights + outputs only.
set -uo pipefail
W=/workspace/ideogram
MODEL_DIR="$W/model"
mkdir -p "$W/outputs" "$MODEL_DIR"
exec > >(tee -a "$W/boot.log") 2>&1
echo "== boot $(date -u +%FT%TZ) pod=${RUNPOD_POD_ID:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

hold() { echo "!! $1 — pod stays up for inspection until idle stop / stopAt"; sleep infinity; }

[ -n "${UI_PASSWORD:-}" ] || hold "UI_PASSWORD is empty"

# SSH (key from PUBLIC_KEY env)
if [ -n "${PUBLIC_KEY:-}" ]; then
  mkdir -p ~/.ssh /run/sshd && chmod 700 ~/.ssh
  echo "$PUBLIC_KEY" > ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1
  /usr/sbin/sshd && echo "== sshd up" || echo "WARN: sshd not started"
fi

touch /tmp/ig-boot
nohup bash ${PRESET_DIR:-/opt/preset}/idle.sh >> "$W/idle.log" 2>&1 &

# leftovers from the first version (venv on volume)
rm -rf "$W/venv" "$W/hf"

# 1) Python deps into the container's system python (container disk, every boot ~2-4 min)
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
echo "== installing deps"
python3 -m pip install -q "git+https://github.com/huggingface/diffusers" "transformers>=5.18.0" \
  accelerate opencv-python-headless gradio huggingface_hub || hold "pip install failed"
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok', torch.cuda.is_available())"

# 2) Weights (~38 GB bf16) — once, as plain files (no symlinks) on the volume
MARK="$MODEL_DIR/.complete"
if [ ! -f "$MARK" ]; then
  echo "== downloading $IDEOGRAM_REPO -> $MODEL_DIR (first run, ~10-30 min)"
  HF_XET_CHUNK_CACHE_SIZE_BYTES=0 python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ['IDEOGRAM_REPO'], local_dir='$MODEL_DIR', max_workers=8)
" || hold "download failed (license accepted? HF_TOKEN valid?)"
  touch "$MARK"
fi
du -sh "$MODEL_DIR" 2>/dev/null

# 3) UI
cp ${PRESET_DIR:-/opt/preset}/app.py "$W/app.py"
export IDEOGRAM_ROOT="$W" IDEOGRAM_REPO="$MODEL_DIR" IDEOGRAM_ACTIVITY=/tmp/ideogram-activity \
  HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
touch /tmp/ig-ready
echo "== starting UI"
python3 "$W/app.py" || hold "UI crashed"
