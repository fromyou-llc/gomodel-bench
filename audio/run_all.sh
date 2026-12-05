#!/usr/bin/env bash
# Usage: audio/run_all.sh [config ...]   Timed run of every config (or the ones given), one after another on one GPU.
set -uo pipefail
GMB="$(cd "$(dirname "$0")" && pwd)"
CONFIGS=("$@")
if [ ${#CONFIGS[@]} -eq 0 ]; then
  CONFIGS=(gigaam-v4 gigaam-multilingual-v2 rumble-2-flash qwen3-asr-1.7b vibevoice-asr-bitnet whistle
           libra-tts phonon-31m-en vieneu-tts-v3-turbo kitten-tts-2 zonos3-mini higgs-tts-3-4b drama-3-int4
           voice-isolator haru-4b acestep-v15-xl-turbo yue2-3b minimax-music3)
fi
for k in "${CONFIGS[@]}"; do
  echo "=== $k $(date -u +%FT%TZ)"
  bash "$GMB/run.sh" "$k" > "/tmp/gmb-run-$k.log" 2>&1; rc=$?
  tail -n 25 "/tmp/gmb-run-$k.log"
  echo "=== $k exit $rc"
done