import gc
import logging
import threading
from . import config as cfg

log = logging.getLogger("rukzara")
inference_lock = threading.Lock()


class ModelFailure(RuntimeError):
    pass


def weights_present(name):
    for file, meta in cfg.MANIFEST[name]["files"].items():
        path = cfg.MODELS / name / file
        if not path.is_file() or path.stat().st_size != meta["size"]:
            return False
    return True


class LocalModel:
    def __init__(self, name, factory, prefer_gpu=lambda: False):
        self.name = name
        self.factory = factory
        self.prefer_gpu = prefer_gpu
        self.model = None
        self.device = None
        self.state = "idle"
        self.note = ""
        self.force_cpu = False

    def status(self):
        return {"state": self.state if self.state != "idle" or weights_present(self.name) else "missing",
                "device": self.device, "note": self.note}

    def _run(self, device, fn):
        if self.model is None:
            self.state = "loading"
            self.model = self.factory(cfg.MODELS / self.name, device)
            self.device = device
        self.state = "loaded"
        return fn(self.model)

    def call(self, fn):
        if self.model is None and not weights_present(self.name):
            raise ModelFailure(f"{self.name} weights missing or incomplete. Run setup.bat.")
        device = self.device or ("cuda" if not self.force_cpu and self.prefer_gpu() else "cpu")
        try:
            return self._run(device, fn)
        except Exception as exc:
            log.warning("model_failure model=%s device=%s type=%s", self.name, device, type(exc).__name__)
            if device == "cpu":
                self.state = "error"
                raise ModelFailure(f"{self.name} CPU inference failed ({type(exc).__name__}). See README troubleshooting.") from None
        self.model = self.device = None
        gc.collect()
        self.force_cpu = True
        self.note = "CUDA failed. Using CPU for this process."
        try:
            return self._run("cpu", fn)
        except Exception as exc:
            self.state = "error"
            raise ModelFailure(f"{self.name} fallback failed ({type(exc).__name__}).") from None

