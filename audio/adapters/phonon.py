import torch
from adapters.base import Base, seed_all, to_np, sync


class Adapter(Base):
    def load(self):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoProcessor, GradiumPhononTTSForConditionalGeneration
        mid = self.cfg["hf_id"]
        self.proc = AutoProcessor.from_pretrained(mid, revision=self.rev, device_map="cuda")
        self.model = GradiumPhononTTSForConditionalGeneration.from_pretrained(mid, revision=self.rev, device_map="cuda")
        vp = hf_hub_download("gradium/phonon-voices", "voices/LMDIYE0Oa377Qh6Z.safetensors", revision=self.cfg["voice_revision"])  # Easton
        self.voice = load_file(vp)["speaker_wavs"][0].T.float()
    def synth(self, text):
        seed_all(0)
        conv = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": text}]}]
        inputs = self.proc.apply_chat_template(conv, tokenize=True, return_dict=True, add_generation_prompt=True,
                                               processor_kwargs={"audio_prompt_latents": [self.voice]}).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs)
            audio = self.proc.decode(out.audio_latents, out.audio_latents_mask)
        sync()
        a = audio[0] if isinstance(audio, (list, tuple)) else audio
        a = to_np(a).reshape(-1)
        sr = getattr(self.proc, "sampling_rate", None) or 24000
        return a, sr