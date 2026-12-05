import sys
import torch
from adapters.base import Base, sync


class Adapter(Base):
    """GigaAM remote code (publisher's Transformers path). Its transcribe() decodes the file with an ffmpeg
    subprocess; to give it the same in-memory 16 kHz waveform every other STT row gets, load_audio is
    replaced by a lookup of the already-decoded waveform (same float32 samples ffmpeg would return for these FLACs)."""
    def load(self):
        from transformers import AutoModel
        kw = dict(revision=self.rev, trust_remote_code=True, device="cuda", fp16_encoder=True)
        if self.cfg.get("language"):
            kw["language"] = self.cfg["language"]
        self.m = AutoModel.from_pretrained(self.cfg["hf_id"], **kw).eval()
        self.wavs = {}
        for obj in (self.m, getattr(self.m, "model", None)):
            mod = sys.modules.get(type(obj).__module__) if obj is not None else None
            if mod is not None and hasattr(mod, "load_audio"):
                mod.load_audio = lambda p, sample_rate=16000: self.wavs[p]
    def transcribe(self, it):
        self.wavs = {it["path"]: torch.from_numpy(it["audio"])}
        kw = {"language": self.cfg["call_language"]} if self.cfg.get("call_language") else {}
        with torch.inference_mode():
            if len(it["audio"]) > 30 * 16000:  # the publisher's API refuses > 30 s in transcribe(); its long-form path (VAD + segments)
                r = self.m.transcribe_longform(it["path"], **kw)
            else:
                r = self.m.transcribe(it["path"], **kw)
        sync()
        h = r[self.cfg.get("head", "e2e")]
        if hasattr(h, "text"):
            return h.text
        return " ".join(s.text for s in getattr(h, "segments", h))