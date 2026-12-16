#!/bin/bash
# TRELLIS.2 image -> 3D preset. Runs inside the pod.
# Persistent on the volume (/workspace/trellis): miniforge + conda env with compiled CUDA extensions,
# the TRELLIS.2 repo, HF weights cache, outputs. First boot builds everything (~30-60 min), later boots ~3-5 min.
set -uo pipefail
W=/workspace/trellis
mkdir -p "$W/outputs" "$W/hf"
exec > >(tee -a "$W/boot.log") 2>&1
echo "== boot $(date -u +%FT%TZ) pod=${RUNPOD_POD_ID:-?} preset=trellis"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true
HERE="${PRESET_DIR:-/opt/ig}"

hold() { echo "!! $1 — pod stays up for inspection until idle stop / stopAt"; sleep infinity; }
[ -n "${UI_PASSWORD:-}" ] || hold "UI_PASSWORD is empty"

if [ -n "${PUBLIC_KEY:-}" ]; then
  mkdir -p ~/.ssh /run/sshd && chmod 700 ~/.ssh
  echo "$PUBLIC_KEY" > ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1
  /usr/sbin/sshd && echo "== sshd up" || echo "WARN: sshd not started"
fi

touch /tmp/ig-boot
nohup bash "$HERE/idle.sh" >> "$W/idle.log" 2>&1 &

# Blackwell (sm_120) is not supported by the torch 2.6/cu124 build TRELLIS.2 uses
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
case "$CC" in 1[0-9].*) hold "GPU compute capability $CC (Blackwell) is not supported by this TRELLIS.2 build; use Ampere/Ada/Hopper";; esac

# setup.sh calls sudo; the container runs as root without it
command -v sudo >/dev/null || { printf '#!/bin/sh\nexec "$@"\n' > /usr/local/bin/sudo; chmod +x /usr/local/bin/sudo; }
dpkg -s libjpeg-dev >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq libjpeg-dev >/dev/null; }

# 1) Miniforge on the volume (once)
CONDA="$W/miniforge"
if [ ! -x "$CONDA/bin/conda" ]; then
  echo "== installing miniforge"
  curl -fsSL -o /tmp/mf.sh "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh" \
    && bash /tmp/mf.sh -b -p "$CONDA" || hold "miniforge install failed"
fi
source "$CONDA/etc/profile.d/conda.sh"

# 2) TRELLIS.2 repo + env with compiled extensions (once per TRELLIS_REF)
REF="${TRELLIS_REF:-main}"
REPO="$W/TRELLIS.2"
MARK="$W/.env-complete"
if [ ! -f "$MARK" ] || [ "$(cat "$MARK")" != "$REF" ]; then
  echo "== building TRELLIS.2 @ $REF (first run, ~30-60 min)"
  rm -rf "$REPO"
  git clone -q --recursive https://github.com/microsoft/TRELLIS.2.git "$REPO" || hold "git clone failed"
  git -C "$REPO" checkout -q "$REF" && git -C "$REPO" submodule update -q --init --recursive || hold "checkout $REF failed"
  # build extensions for every GPU arch we may get (A100 8.0, A40/A6000 8.6, L40S/4090/6000 Ada 8.9, H100 9.0)
  export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" MAX_JOBS="${MAX_JOBS:-8}"
  export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  conda env remove -y -n trellis2 >/dev/null 2>&1 || true
  ( cd "$REPO" && . ./setup.sh --new-env --basic --flash-attn --nvdiffrast --nvdiffrec --cumesh --o-voxel --flexgemm ) \
    || hold "setup.sh failed (see above)"
  conda activate trellis2 && pip install -q gradio huggingface_hub || hold "gradio install failed"
  python -c "import trellis2, o_voxel, flash_attn; print('trellis env ok')" || hold "trellis env check failed"
  echo "$REF" > "$MARK"
fi
conda activate trellis2 || hold "conda env trellis2 missing"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok', torch.cuda.is_available())"

# 3) UI (weights download into $W/hf on first start: TRELLIS.2-4B + gated DINOv3 / RMBG-2.0)
cp "$HERE/app.py" "$W/app.py"
export TRELLIS_ROOT="$W" TRELLIS_REPO="$REPO" HF_HOME="$W/hf" IDEOGRAM_ACTIVITY=/tmp/ideogram-activity \
  OPENCV_IO_ENABLE_OPENEXR=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
touch /tmp/ig-ready
echo "== starting UI"
cd "$REPO" && python "$W/app.py" || hold "UI crashed (gated HF models accepted? see above)"
