from adapters.base import Base, seed_all, to_np, sync


class Adapter(Base):
    def load(self):
        from kittenml import KittenTTS
        self.m = KittenTTS(self.cfg["hf_id"])  # publisher default: packed ternary LM, default decoder
        self.voice = self.cfg.get("voice", "Bella")
    def synth(self, text):
        seed_all(0)
        a = self.m.generate(text, voice=self.voice)
        sync()
        return to_np(a), self.m.sample_rate