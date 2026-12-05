#!/usr/bin/env bash
# LibriSpeech test-clean (OpenSLR SLR12, CC BY 4.0). Only the first 205 utterances (sorted ids) are used.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d LibriSpeech/test-clean ]; then
  for u in https://www.openslr.org/resources/12/test-clean.tar.gz https://openslr.magicdatatech.com/resources/12/test-clean.tar.gz https://openslr.elda.org/resources/12/test-clean.tar.gz; do
    # mirrors differ a lot in speed; give up on one that is too slow
    curl -L --retry 3 --speed-limit 2000000 --speed-time 20 -o test-clean.tar.gz "$u" && break || rm -f test-clean.tar.gz
  done
  echo "32fa31d27d2e1cad72775fee3f4849a9  test-clean.tar.gz" | md5sum -c -
  tar xzf test-clean.tar.gz && rm test-clean.tar.gz
fi
echo "librispeech ok"