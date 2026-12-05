import glob, os
import numpy as np, torch
from adapters.base import Base, sync, to_np


class Adapter(Base):
    def load(self):
        from inworld import voice_isolation
        self.vi = voice_isolation
        self.iso = voice_isolation.VoiceIsolator(self.cfg["hf_id"])  # offline mode (publisher default), CUDA
    def inputs(self):
        return sorted(glob.glob(os.path.join(self.cfg["examples_dir"], "*.wav")))
    def load_clip(self, f):
        wav, sr = self.vi.load_audio(f)
        return wav, sr
    def process(self, wav, sr):
        out = self.iso.isolate(wav, sr)
        sync()
        return to_np(out)