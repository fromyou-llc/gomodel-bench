# Speech and music runners (TTS, STT, music, voice isolation, full-duplex speech)

`gmb_audio.py` times one model on one GPU with one public engine, both pinned, and writes every raw sample to
`audio/results/<config>/<utc-stamp>-<host>/result.json`, next to the outputs it produced (wav/flac, transcripts),
`nvidia-smi -q`, `lscpu`, `pip freeze` and, for server engines, the server log.

Every config (engine, engine revision, weights repo and commit, install lines) is in [`configs.json`](configs.json).
`setup.sh <config>` makes the config's own Python 3.12 virtualenv with `uv`, installs the pinned engine and
downloads the weights at the pinned commit (`prefetch.py` also points the cache's `refs/main` at that commit, so engines
that load "main" internally get exactly that revision). It then does one short online smoke run so the engine can fetch
what it loads by itself (codecs, kernels, tokenizers) and re-pins the refs. `run.sh <config>` runs the timed workload
with the Hugging Face Hub offline and records every cached repo and the commit its refs point at (`hf_cache` in
`result.json`).

## Workloads

| id | what is timed | reported speed |
|---|---|---|
| `tts-en-harvard20-b1` | 20 Harvard sentences (lists 1-2, [`data/harvard_en.json`](data/harvard_en.json)), one at a time, the engine's default voice and sampling, seed 0. 2 untimed warm-up sentences, then 3 timed passes. | **RTF**: median over the 60 timed utterances of (wall seconds from the call to the whole waveform in host memory) / (seconds of audio returned). Lower is better. |
| (same) quality | The 20 outputs of the first timed pass. | **Intelligibility WER %**: [`score_tts_wer.py`](score_tts_wer.py) transcribes them with one fixed ASR (Qwen3-ASR-1.7B-hf, greedy, English), Whisper English normaliser, corpus WER with jiwer. Run after the timings. |
| (same) streaming | Engines with a streaming API: one more pass over the 20 sentences through it. | **TTFA**: call -> first non-empty audio chunk in host memory, median, ms. |
| `stt-librispeech-test-clean-first200-b1` | LibriSpeech test-clean (OpenSLR SLR12), the first 200 utterances in sorted utterance-id order (1,818.5 s of audio; one utterance, 121-123859-0002, is just over 30 s), batch 1, waveform already decoded to 16 kHz float32 in memory. 5 untimed warm-up utterances (201-205), then 3 timed passes. | **RTFx**: audio seconds / wall seconds per pass, median pass. Higher is better. |
| (same) quality | Hypotheses of the first timed pass. | **WER %**: [`score_wer.py`](score_wer.py), Whisper English normaliser (`whisper-normalizer` 1.0.1) on both sides, corpus WER with `jiwer` 4.0.0. |
| `music-song-60s-default` | One fixed song prompt ([`data/music_prompt.json`](data/music_prompt.json): style text + two-section lyrics written for this benchmark), 60 s requested where the engine takes a length, otherwise the engine's own length for these lyrics. Publisher default settings. 1 untimed warm-up, then seeds 0, 1, 2. | **s/min audio**: wall seconds per minute of audio returned, median of the 3. Lower is better. |
| `voice-isolation-48k-offline-demo` | The publisher's demo clips (`demo/examples/*.wav` of inworld-ai/voice-isolator at the pinned commit), offline mode, one file at a time. 1 untimed pass, then 3 timed passes. | **RTFx**, median pass. |
| `duplex-s2s-133ms-frames` | Full-duplex speech-to-speech: one session per run, `start()` then 450 `step()` calls of 3,200 samples at 24 kHz (133.3 ms each, 60 s), user audio = LibriSpeech test-clean utterances concatenated and resampled. 1 untimed 60-frame session, then 3 timed sessions. | **RTF**: median wall ms per `step()` / 133.3 ms. Below 1 keeps up with live audio. |

`vibevoice-asr-bitnet` runs the publisher's CPU runtime (VibeASR.cpp has no GPU backend) with 8 threads; its row is a CPU
row (no GPU memory), with the engine process's peak resident set (`VmHWM`) instead. `whistle` (Cactus Whistle) is a CPU
row too: the publisher's `cactus-compute` package runs libcactus inside the benchmark process with 8 threads, so its
`VmHWM` also counts Python and the in-memory test set. The package pins its own engine and weights revisions, and
telemetry is switched off (`CACTUS_TELEMETRY=0`).

On 24 GB cards (RTX 4090 / 3090), `zonos3-mini-24g` is ZONOS3-Mini with `--tts_engine.gpu_memory_fraction 0.45`: the default
share of 0.3 leaves no KV-cache room on 24 GiB. drama-3-int4 (20.8 GB of int4 weights plus a 6 GiB preprocessing
reserve) and minimax-music3 (about 26.4 GiB of GPU memory even with serial offload, per the SGLang-Omni cookbook)
do not fit 24 GB.

Peak memory in every workload is the highest whole-device `memory.used` sampled every 100 ms (`nvidia-smi -lms 100`)
during the timed part, in GiB (2^30 bytes). Server engines (SGLang-Omni) reserve a KV-cache pool up front, so their
figure is what the configuration takes, not the minimum the model needs. `model_load_s` is adapter load with the weights
already on local disk (engine init, weights to the GPU, and any compile the engine does at load): not a cold start.

## Run one config

On a rented single RTX 5090 with the image `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04` (we used Vast.ai), about 300 GB of disk:

```bash
git clone https://github.com/fromyou-llc/gomodel-bench /opt/gmb/bench && cd /opt/gmb/bench && git checkout <commit>
ln -s /opt/gmb/bench/audio /opt/gmb/audio
bash audio/bootstrap.sh && bash audio/data/fetch_librispeech.sh
bash audio/setup.sh libra-tts
bash audio/run.sh libra-tts
```

Record the power limit you ran at (`nvidia-smi --query-gpu=power.limit --format=csv`); it is also in `result.json`.
`run.sh <config> --quick` is a 2-item smoke test, never a result.