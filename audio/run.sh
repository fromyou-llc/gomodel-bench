#!/usr/bin/env bash
# Usage: audio/run.sh <config-key> [--quick]   Runs one config offline (weights already prefetched by setup.sh), scores STT WER.
set -euo pipefail
KEY="$1"; shift || true
GMB="$(cd "$(dirname "$0")" && pwd)"
VENVNAME=$(python3 -c "import json; c=json.load(open('$GMB/configs.json'))['$KEY']; print(c.get('venv', '$KEY'))")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
cd "$GMB"
OUT=$(/opt/gmb/venvs/$VENVNAME/bin/python gmb_audio.py --model "$KEY" "$@" | tee /dev/stderr | awk '/^RESULT_DIR/{print $2}')
if [ "$(python3 -c "import json; print(json.load(open('$GMB/configs.json'))['$KEY']['workload_kind'])")" = stt ]; then
  /opt/gmb/venvs/tools/bin/python score_wer.py "$OUT"
fi