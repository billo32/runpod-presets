#!/bin/bash
# SDXL preset (Juggernaut XL, RealVisXL, ...). Runs inside the pod.
# Persistent: /workspace/sdxl (same volume as Ideogram) — checkpoints, loras, outputs.
set -uo pipefail
W=/workspace/sdxl
mkdir -p "$W/outputs" "$W/models" "$W/loras"
exec > >(tee -a "$W/boot.log") 2>&1
echo "== boot $(date -u +%FT%TZ) pod=${RUNPOD_POD_ID:-?} preset=sdxl"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

hold() { echo "!! $1 — pod stays up for inspection until idle stop / stopAt"; sleep infinity; }
[ -n "${UI_PASSWORD:-}" ] || hold "UI_PASSWORD is empty"

if [ -n "${PUBLIC_KEY:-}" ]; then
  mkdir -p ~/.ssh /run/sshd && chmod 700 ~/.ssh
  echo "$PUBLIC_KEY" > ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1
  /usr/sbin/sshd && echo "== sshd up" || echo "WARN: sshd not started"
fi

touch /tmp/ig-boot
nohup bash ${PRESET_DIR:-/opt/preset}/idle.sh >> "$W/idle.log" 2>&1 &

export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore PIP_DISABLE_PIP_VERSION_CHECK=1
echo "== installing deps"
python3 -m pip install -q "diffusers${SDXL_DIFFUSERS_VERSION:+==$SDXL_DIFFUSERS_VERSION}" transformers accelerate peft \
  gradio huggingface_hub safetensors || hold "pip install failed"
python3 -c "import torch, diffusers; print('torch', torch.__version__, 'diffusers', diffusers.__version__, 'gpu ok', torch.cuda.is_available())"

# Checkpoints: SDXL_MODELS="name=repo:file.safetensors,name2=repo2:file2.safetensors"
# Downloaded once to the volume: the single-file checkpoint + small config/tokenizer files of the same repo.
echo "== models: $SDXL_MODELS"
python3 - <<'PY' || hold "model download failed"
import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
root = Path("/workspace/sdxl/models")
for item in filter(None, (s.strip() for s in os.environ["SDXL_MODELS"].split(","))):
    name, spec = item.split("=", 1)
    repo, fname = spec.split(":", 1)
    d = root / name
    mark = d / ".complete"
    if mark.exists() and mark.read_text().strip() == spec:
        print(f"   {name}: on volume"); continue
    print(f"   {name}: downloading {repo}/{fname}", flush=True)
    d.mkdir(parents=True, exist_ok=True)
    hf_hub_download(repo, fname, local_dir=d)
    snapshot_download(repo, local_dir=d / "config",
                      allow_patterns=["model_index.json", "*/config.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*"])
    mark.write_text(spec)
PY
du -sh "$W/models"/* 2>/dev/null

cp ${PRESET_DIR:-/opt/preset}/app.py "$W/app.py"
export SDXL_ROOT="$W" IDEOGRAM_ACTIVITY=/tmp/ideogram-activity HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
touch /tmp/ig-ready
echo "== starting UI"
python3 "$W/app.py" || hold "UI crashed"
