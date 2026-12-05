import numpy as np
from adapters.base import Base, sync, to_np


class Adapter(Base):
    """YuE2Pipeline (publisher's HF package). cot from configs.json ("full" in the publisher's quick start)."""
    def load(self):
        from yue2 import YuE2Pipeline
        self.pipe = YuE2Pipeline.from_pretrained(self.cfg["hf_id"], device="cuda")
    def generate(self, p, seed=0):
        song = self.pipe(style=p["style"], lyrics=p["lyrics"], cot=self.cfg.get("cot", "full"), seed=seed)
        sync()
        import tempfile, soundfile as sf, os
        f = os.path.join(tempfile.mkdtemp(dir=self.outdir), "s.flac"); song.save(f)
        x, sr = sf.read(f, dtype="float32"); return x, sr