#!/bin/bash
# Terminates the pod after IDLE_MINUTES without generations.
# Setup (pip + 38 GB download) gets SETUP_MAX_MINUTES instead.
# The hard cap is stopAt set at pod creation — it works even if this script can't terminate the pod.
IDLE=${IDLE_MINUTES:-20}
SETUP_MAX=${SETUP_MAX_MINUTES:-90}
ACT=/tmp/ideogram-activity
touch "$ACT"
[ "$IDLE" -le 0 ] && exit 0

terminate() {
  echo "$(date -u +%FT%TZ) $1 -> terminating pod $RUNPOD_POD_ID"
  if [ -n "${RUNPOD_API_KEY:-}" ] && curl -fsS -X DELETE \
      "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID" -H "Authorization: Bearer $RUNPOD_API_KEY"; then
    exit 0
  fi
  if command -v runpodctl >/dev/null; then
    runpodctl remove pod "$RUNPOD_POD_ID" && exit 0
    runpodctl stop pod "$RUNPOD_POD_ID" && exit 0
  fi
  echo "WARN: self-terminate failed; relying on stopAt"
}

while sleep 60; do
  now=$(date +%s)
  if [ ! -f /tmp/ig-ready ]; then
    boot=$(stat -c %Y /tmp/ig-boot 2>/dev/null || echo "$now")
    [ $(((now - boot) / 60)) -ge "$SETUP_MAX" ] && terminate "setup not finished in $SETUP_MAX min"
    continue
  fi
  # interactive SSH session open -> keep alive
  pgrep -f 'sshd: .*@pts' >/dev/null && continue
  # GPU busy (e.g. CLI run) -> keep alive
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  [ "${util:-0}" -gt 5 ] && { touch "$ACT"; continue; }
  last=$(stat -c %Y "$ACT")
  [ $(((now - last) / 60)) -ge "$IDLE" ] && terminate "idle $IDLE min"
done
