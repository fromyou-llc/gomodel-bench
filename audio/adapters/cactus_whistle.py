"""Cactus Whistle through the publisher's cactus-compute package (in-process libcactus, CPU). The package pins the
engine (Cactus-Compute/cactus at ENGINE_REVISION) and the weights (Cactus-Compute/whistle at MODEL_REVISIONS) itself;
both are fetched once by setup.sh and the timed run is offline. Each timed call = 16 kHz float32 waveform in memory ->
full transcript, language fixed to English. Telemetry is switched off (CACTUS_TELEMETRY=0)."""
import os, resource
os.environ.setdefault("CACTUS_TELEMETRY", "0")
from adapters.base import Base


class Adapter(Base):
    def load(self):
        import cactus
        from cactus.agent import fetch
        from cactus.agent.whistle import Whistle
        assert fetch.MODEL_REVISIONS[fetch.WHISTLE] == self.rev, (fetch.MODEL_REVISIONS[fetch.WHISTLE], self.rev)
        cactus.set_threads(int(self.cfg["threads"]))
        self.w = Whistle()
        self.w._bind()  # load engine + weights now so the load time is not charged to the first warm-up call
        self.engine_revision = fetch.ENGINE_REVISION
    def transcribe(self, it):
        return self.w.transcribe(it["audio"], language="en")["text"].strip()
    def peak_rss_mib(self):
        # the engine runs inside this process, so this is the benchmark process's VmHWM (incl. Python and the in-memory test set)
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
