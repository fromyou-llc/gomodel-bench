import os, glob, tempfile
import numpy as np, soundfile as sf
from adapters.base import Base, sync


class Adapter(Base):
    """ACE-Step 1.5 Python API at the publisher defaults for the XL turbo DiT: 8 steps, thinking (5Hz LM CoT) on,
    LM from configs.json."""
    def load(self):
        from acestep.handler import AceStepHandler
        from acestep.llm_inference import LLMHandler
        from acestep.inference import GenerationParams, GenerationConfig, generate_music
        self.GP, self.GC, self.gen = GenerationParams, GenerationConfig, generate_music
        root = self.cfg["project_root"]
        self.dit = AceStepHandler(); self.llm = LLMHandler()
        self.dit.initialize_service(project_root=root, config_path=self.cfg["dit_config"], device="cuda")
        self.llm.initialize(checkpoint_dir=os.path.join(root, "checkpoints"), lm_model_path=self.cfg["lm_model"],
                            backend=self.cfg.get("lm_backend", "vllm"), device="cuda")
    def generate(self, p, seed=0):
        params = self.GP(caption=p["style"], lyrics=p["lyrics"], duration=p["duration_s"], seed=seed)
        conf = self.GC(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        d = tempfile.mkdtemp(dir=self.outdir)
        r = self.gen(self.dit, self.llm, params, conf, save_dir=d)
        sync()
        if not r.success:
            raise RuntimeError(r.error)
        a, sr = sf.read(r.audios[0]["path"], dtype="float32")
        return a, sr