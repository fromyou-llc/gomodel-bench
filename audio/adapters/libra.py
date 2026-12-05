from adapters.base import Base, seed_all, to_np, sync


class Adapter(Base):
    def load(self):
        from libra_tts import LibraTTS
        self.tts = LibraTTS()  # publisher default: CUDA + torch.compile on Linux
        self.voice = self.cfg.get("voice", "nina")
    def synth(self, text):
        seed_all(0)
        a = self.tts.synthesize(text, voice=self.voice)
        sync()
        sr = getattr(a, "sample_rate", None) or getattr(self.tts, "sample_rate", None) or 24000
        return to_np(getattr(a, "samples", a)), sr