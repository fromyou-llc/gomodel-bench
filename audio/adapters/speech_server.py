"""OpenAI-style /v1/audio/speech servers (SGLang-Omni, ZONOS3 native server). The server is started by load()."""
import io, json, os, subprocess, time, base64, signal
import numpy as np, soundfile as sf, urllib.request
from adapters.base import Base


class Adapter(Base):
    def load(self):
        c = self.cfg
        env = dict(os.environ, **c.get("server_env", {}))
        self.log = open(self.outdir / "server.log", "w")
        self.p = subprocess.Popen(c["server_cmd"], shell=True, stdout=self.log, stderr=subprocess.STDOUT, env=env,
                                  cwd=c.get("server_cwd"), preexec_fn=os.setsid)
        self.base = c["base_url"]
        t0 = time.time()
        while time.time() - t0 < c.get("ready_timeout_s", 1800):
            if self.p.poll() is not None:
                raise RuntimeError("server exited, see server.log")
            try:
                with urllib.request.urlopen(self.base + c.get("health", "/health"), timeout=5) as r:
                    body = r.read().decode()
                    if r.status == 200 and ("healthy" in body or c.get("health_any_200", True)):
                        break
            except Exception:
                pass
            time.sleep(2)
        else:
            raise RuntimeError("server not ready")
        self.body = c.get("request", {})
    def _post(self, body, stream=False):
        req = urllib.request.Request(self.base + self.cfg.get("speech_path", "/v1/audio/speech"),
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=600)
    def synth(self, text):
        body = dict(self.body, input=text, response_format="wav", stream=False)
        with self._post(body) as r:
            data = r.read()
        a, sr = sf.read(io.BytesIO(data), dtype="float32")
        return a, sr
    def stream(self, text):
        body = dict(self.body, input=text, stream=True, **self.cfg.get("stream_extra", {}))
        r = self._post(body, stream=True)
        if "event-stream" in (r.headers.get("Content-Type") or ""):
            for line in r:
                line = line.strip()
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                ev = json.loads(line[6:])
                au = (ev.get("audio") or {}).get("data")
                if au:
                    yield np.frombuffer(base64.b64decode(au), dtype=np.uint8)
                if ev.get("finish_reason") == "stop":
                    break
        else:  # raw chunked pcm
            while True:
                b = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not b:
                    break
                yield np.frombuffer(b, dtype=np.uint8)
        r.close()
    def close(self):
        try:
            os.killpg(self.p.pid, signal.SIGTERM); self.p.wait(30)
        except Exception:
            try: os.killpg(self.p.pid, signal.SIGKILL)
            except Exception: pass