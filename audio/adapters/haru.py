"""Haru-4B is full duplex speech-to-speech, not TTS. Workload duplex-s2s-frame-step: see workloads/duplex.py."""
import numpy as np, torch
from adapters.base import Base, sync, seed_all


class Adapter(Base):
    def load(self):
        from haru import DuplexSession, HaruModel
        from haru.audio import load_audio, prepare_reference
        self.DuplexSession = DuplexSession
        self.model = HaruModel.from_pretrained(self.cfg["hf_id"], revision=self.rev) if "revision" in HaruModel.from_pretrained.__code__.co_varnames else HaruModel.from_pretrained(self.cfg["hf_id"])
        self.ref = prepare_reference(load_audio(self.cfg["reference_wav"]))
        from haru.prompt import card_templates, render_card
        # the README's example card, verbatim
        self.card = render_card({
            "persona": "Haru is a 29-year-old nurse in Denver. She is warm, chatty and laughs easily.",
            "name": "Haru", "gender": "female", "other_name": "Sam",
            "relationship": "Old friends from high school.",
            "situation": "A phone call to catch up after a long time.",
        }, card_templates()["templates"]["en"])
    def session(self):
        seed_all(0)
        kw = {"reference": self.ref}
        if self.card is not None:
            kw["system_prompt"] = self.card
        s = self.DuplexSession(self.model, **kw)
        return s