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
# Pinned versions (set in config.env: DIFFUSERS_REF / TRANSFORMERS_VERSION); empty = latest
DIFFUSERS_SPEC="git+https://github.com/huggingface/diffusers@${DIFFUSERS_REF:-main}"
TRANSFORMERS_SPEC="transformers${TRANSFORMERS_VERSION:+==$TRANSFORMERS_VERSION}"
[ -n "${TRANSFORMERS_VERSION:-}" ] || TRANSFORMERS_SPEC="transformers>=5.18.0"
python3 -m pip install -q "$DIFFUSERS_SPEC" "$TRANSFORMERS_SPEC" \
  accelerate opencv-python-headless gradio huggingface_hub || hold "pip install failed"
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok', torch.cuda.is_available())"

# 2) Weights (~38 GB bf16) — once, as plain files (no symlinks) on the volume
# Weights are pinned by IDEOGRAM_REVISION (commit sha). The marker stores the revision that is on the volume:
# same revision -> no download; different revision -> download only the changed files.
MARK="$MODEL_DIR/.complete"
have_rev() {  # commit sha recorded by snapshot_download in the local_dir metadata
  for f in "$MODEL_DIR"/.cache/huggingface/download/*.metadata; do [ -f "$f" ] && head -1 "$f" && return; done
}
WANT="${IDEOGRAM_REVISION:-}"
HAVE="$(cat "$MARK" 2>/dev/null)"; [ -n "$HAVE" ] || HAVE="$(have_rev)"
echo "== weights on volume: ${HAVE:-none}; wanted: ${WANT:-latest main}"
if [ ! -f "$MARK" ] || { [ -n "$WANT" ] && [ "$WANT" != "$HAVE" ]; }; then
  echo "== downloading $IDEOGRAM_REPO@${WANT:-main} -> $MODEL_DIR (~10-30 min on first run)"
  HF_XET_CHUNK_CACHE_SIZE_BYTES=0 python3 -c "
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ['IDEOGRAM_REPO'], revision=os.environ.get('IDEOGRAM_REVISION') or None,
                  local_dir='$MODEL_DIR', max_workers=8)
" || hold "download failed (license accepted? HF_TOKEN valid? revision exists?)"
  have_rev > "$MARK"
fi
[ -s "$MARK" ] || have_rev > "$MARK"   # old empty marker -> record the revision already on the volume
# Record exact versions on the volume so they can be pinned in config.env
{ echo "IDEOGRAM_REVISION=$(cat "$MARK")"
  python3 -c "import diffusers,transformers; print('TRANSFORMERS_VERSION='+transformers.__version__); print('# diffusers', diffusers.__version__)"
  python3 - <<'PY'
import json,importlib.metadata as m
try:
    d=json.loads(m.distribution('diffusers').read_text('direct_url.json'))
    print('DIFFUSERS_REF='+d.get('vcs_info',{}).get('commit_id',''))
except Exception as e: print('# diffusers ref unknown', e)
PY
} > "$W/versions.txt" 2>/dev/null
echo "== pinned candidates:"; grep -E '^(IDEOGRAM_REVISION|TRANSFORMERS_VERSION|DIFFUSERS_REF)=' "$W/versions.txt"
du -sh "$MODEL_DIR" 2>/dev/null

# 3) UI
cp ${PRESET_DIR:-/opt/preset}/app.py "$W/app.py"
export IDEOGRAM_ROOT="$W" IDEOGRAM_REPO="$MODEL_DIR" IDEOGRAM_ACTIVITY=/tmp/ideogram-activity \
  HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
touch /tmp/ig-ready
echo "== starting UI"
python3 "$W/app.py" || hold "UI crashed"
