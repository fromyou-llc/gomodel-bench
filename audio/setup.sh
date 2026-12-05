#!/usr/bin/env bash
# Usage: audio/setup.sh <config-key>   Creates /opt/gmb/venvs/<venv> (Python 3.12, uv) and runs the config's pinned install + weight prefetch lines.
set -euo pipefail
KEY="$1"
export GMB="$(cd "$(dirname "$0")" && pwd)"
export PATH=/root/.local/bin:$PATH UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600} UV_HTTP_RETRIES=${UV_HTTP_RETRIES:-10}
export SRC=/opt/gmb/src HF_HUB_CACHE=${HF_HUB_CACHE:-/root/.cache/huggingface/hub}
mkdir -p "$SRC"
VENVNAME=$(python3 -c "import json,sys; c=json.load(open('$GMB/configs.json'))['$KEY']; print(c.get('venv', '$KEY'))")
export VENV=/opt/gmb/venvs/$VENVNAME PY=/opt/gmb/venvs/$VENVNAME/bin/python TOOLS=/opt/gmb/venvs/tools/bin
"$TOOLS/python" -c "import huggingface_hub, jiwer, whisper_normalizer" 2>/dev/null || { uv venv -q --allow-existing -p 3.12 /opt/gmb/venvs/tools && uv pip install -q --python $TOOLS/python "huggingface_hub[hf_xet]==1.2.3" whisper-normalizer==1.0.1 jiwer==4.0.0 soundfile numpy; }
[ -x "$PY" ] || uv venv -q -p 3.12 "$VENV"
python3 -c "import json,os; [print(l) for l in json.load(open('$GMB/configs.json'))['$KEY']['setup'] if os.environ.get('GMB_PRIME_ONLY') != '1' or 'prefetch.py' in l]" | while IFS= read -r line; do
  echo "+ $line"; bash -c "set -euo pipefail; $line" < /dev/null
done
# Prime: one online smoke run so the engine fetches what it loads by itself (codecs, kernels, tokenizers);
# then re-pin refs/main of the prefetched repos. Timed runs (run.sh) are offline and record every cached repo's ref.
if [ "${GMB_NO_PRIME:-0}" != 1 ]; then
  (cd "$GMB" && HF_HUB_OFFLINE=0 "$PY" gmb_audio.py --model "$KEY" --quick --out /opt/gmb/prime) || echo "prime run failed"
  python3 -c "import json; [print(l) for l in json.load(open('$GMB/configs.json'))['$KEY']['setup'] if 'prefetch.py' in l]" | while IFS= read -r line; do bash -c "$line" < /dev/null >/dev/null; done
fi
echo "setup ok: $KEY ($VENV)"