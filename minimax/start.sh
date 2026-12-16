#!/bin/bash
# Wrapper around the HearmemanAI MiniMax H3 image: adds the idle auto-stop, then runs the image's own start.
# Image: ENTRYPOINT /opt/nvidia/nvidia_entrypoint.sh, CMD /start_script.sh (ComfyUI :8188, LoRA downloader :8190, Jupyter :8888).
HERE="${PRESET_DIR:-/opt/preset}"
LOG=/workspace/minimax-boot.log
mkdir -p /workspace 2>/dev/null
echo "== boot $(date -u +%FT%TZ) pod=${RUNPOD_POD_ID:-?} preset=minimax" | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | tee -a "$LOG"

# The image is built for CUDA 13: the host driver must support it
DRV_CUDA=$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: *\([0-9]*\)\..*/\1/p' | head -1)
if [ -n "$DRV_CUDA" ] && [ "$DRV_CUDA" -lt 13 ]; then
  echo "!! host driver supports CUDA $DRV_CUDA, the image needs 13+. Stop this pod and start again (another host)." | tee -a "$LOG"
fi

# idle auto-stop: ready = ComfyUI answers; activity = queue not empty or GPU busy (idle.sh)
touch /tmp/ig-boot
nohup bash "$HERE/idle.sh" >> /workspace/minimax-idle.log 2>&1 &
(
  until curl -fs -o /dev/null http://127.0.0.1:8188/system_stats 2>/dev/null; do sleep 10; done
  echo "== ComfyUI is up $(date -u +%FT%TZ)" >> "$LOG"
  touch /tmp/ideogram-activity /tmp/ig-ready
  while sleep 30; do
    q=$(curl -fsS http://127.0.0.1:8188/queue 2>/dev/null) || continue
    case "$q" in *'"queue_running": []'*'"queue_pending": []'*|*'"queue_running":[]'*'"queue_pending":[]'*) ;; *) touch /tmp/ideogram-activity ;; esac
  done
) &

# Run the image's own start. If it exits (e.g. a failed download), do NOT let the container exit:
# RunPod would restart it and the whole download would loop. Keep the pod up 15 min for inspection, then remove it.
/opt/nvidia/nvidia_entrypoint.sh /start_script.sh
rc=$?
echo "!! /start_script.sh exited with code $rc at $(date -u +%FT%TZ); pod will be removed in 15 min (inspect logs now)" | tee -a "$LOG"
sleep 900
curl -fsS -X DELETE "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" >/dev/null 2>&1 \
  || runpodctl remove pod "$RUNPOD_POD_ID" 2>/dev/null
sleep infinity
