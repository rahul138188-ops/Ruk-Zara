import ctypes
import os
from . import config as cfg
from .models import LocalModel


def gpu_available():
    if cfg.DEVICE == "cpu" or cfg.LAYERS != 0:
        return False
    try:
        import ctranslate2
        if not ctranslate2.get_cuda_device_count():
            return False
        if os.name == "nt":
            for library in ("cublas64_12.dll", "cudnn64_9.dll"):
                ctypes.WinDLL(library)
        return "int8_float16" in ctranslate2.get_supported_compute_types("cuda")
    except (ValueError, RuntimeError, OSError, ImportError):
        return False


def load(path, device):
    from faster_whisper import WhisperModel
    return WhisperModel(str(path), device=device, cpu_threads=cfg.THREADS, num_workers=1,
                        compute_type="int8_float16" if device == "cuda" else "int8",
                        local_files_only=True)


speech = LocalModel("whisper", load, gpu_available)


def transcribe(samples, offset, language=cfg.LANGUAGE):
    # The digital-silence path skips model loading and language detection.
    if not samples.any():
        return [], None

    def run(model):
        segments, info = model.transcribe(samples, vad_filter=True, beam_size=5,
                                         language=None if language == "auto" else language,
                                         condition_on_previous_text=True,
                                         vad_parameters={"min_silence_duration_ms": 350})
        rows = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                rows.append({"start":round(offset + seg.start, 2),
                             "end":round(offset + min(seg.end, len(samples)/cfg.RATE), 2), "text":text})
        return rows, info.language if rows else None
    return speech.call(run)

