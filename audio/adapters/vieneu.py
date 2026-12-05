from adapters.base import Base, seed_all, to_np, sync


class Adapter(Base):
    def load(self):
        from vieneu import Vieneu
        self.tts = Vieneu()  # publisher default: v3 Turbo, GPU -> PyTorch engine, default voice
        self.sr = getattr(self.tts, "sample_rate", 48000)
    def synth(self, text):
        seed_all(0)
        a = self.tts.infer(text)
        sync()
        return to_np(a), self.sr
    def stream(self, text):
        for chunk in self.tts.infer_stream(text):
            yield to_np(chunk).reshape(-1)