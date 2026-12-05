import torch
from adapters.base import Base, sync


class Adapter(Base):
    """Transformers AutoModelForMultimodalLM speech recognisers (Qwen3-ASR-hf, Rumble-2-Flash)."""
    def load(self):
        from transformers import AutoProcessor, AutoModelForMultimodalLM
        mid = self.cfg["hf_id"]
        self.proc = AutoProcessor.from_pretrained(mid, revision=self.rev)
        self.model = AutoModelForMultimodalLM.from_pretrained(mid, revision=self.rev, device_map="cuda", dtype="auto").eval()
    def transcribe(self, it):
        inputs = self.proc.apply_transcription_request(audio=it["audio"], language=self.cfg.get("language", "English"))
        inputs = inputs.to(self.model.device, self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.get("max_new_tokens", 512), do_sample=False)
        sync()
        gen = out[:, inputs["input_ids"].shape[-1]:]
        return self.proc.decode(gen, return_format="transcription_only")[0]