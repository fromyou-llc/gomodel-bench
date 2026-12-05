"""Music over the SGLang-Omni shared speech API (MiniMax-Music3): input = lyrics, instructions = style."""
import io, json, urllib.request
import soundfile as sf
from adapters.speech_server import Adapter as S


class Adapter(S):
    def generate(self, p, seed=0):
        body = dict(self.body, input=p["lyrics"], instructions=p["style"], response_format="wav", seed=seed)
        with self._post(body) as r:
            data = r.read()
        a, sr = sf.read(io.BytesIO(data), dtype="float32")
        return a, sr