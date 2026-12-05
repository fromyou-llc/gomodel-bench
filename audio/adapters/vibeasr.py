"""VibeASR.cpp asr_server (the publisher's CPU runtime; it has no GPU backend). One persistent server process,
greedy decoding, `threads` CPU threads. The server reads WAV/MP3 paths from stdin, so the workload's waveforms are
written once as 16 kHz WAV before timing; each timed call = path in -> full transcript out."""
import os, subprocess, time
from pathlib import Path
import soundfile as sf
from adapters.base import Base


class Adapter(Base):
    def load(self):
        from workloads.stt import load_set
        self.wavdir = Path("/opt/gmb/cache/librispeech-wav"); self.wavdir.mkdir(parents=True, exist_ok=True)
        t, w = load_set(self.cfg.get("utterances", 200))
        for it in t + w:
            p = self.wavdir / f"{it['id']}.wav"
            if not p.exists():
                sf.write(p, it["audio"], 16000, subtype="PCM_16")
        c = self.cfg
        cmd = [c["server_bin"], "--vae-model", c["vae_model"], "--lm-model", c["lm_model"], "-t", str(c["threads"]),
               "--max-tokens", "16384", "--greedy"]
        self.log = open(self.outdir / "server.log", "w")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, bufsize=0)
        line = self.p.stdout.readline().decode().strip()
        if line != "---READY---":
            raise RuntimeError(f"asr_server not ready: {line!r}")
    def transcribe(self, it):
        self.p.stdin.write(f"{self.wavdir / (it['id'] + '.wav')}\n".encode()); self.p.stdin.flush()
        toks = []
        while True:
            l = self.p.stdout.readline().decode("utf-8", "replace")
            if not l or l.strip() == "---END---":
                break
            toks.append(l[:-1] if l.endswith("\n") else l)
        return "".join(toks).strip()
    def peak_rss_mib(self):
        try:
            for l in open(f"/proc/{self.p.pid}/status"):
                if l.startswith("VmHWM:"):
                    return int(l.split()[1]) / 1024
        except Exception:
            return None
    def close(self):
        try:
            self.rss = self.peak_rss_mib()
            self.p.stdin.write(b"EXIT\n"); self.p.stdin.flush(); self.p.wait(30)
        except Exception:
            self.p.kill()