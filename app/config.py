import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
MODELS = Path(os.getenv("RZ_MODELS", str(ROOT / "models"))).resolve()
MANIFEST = json.loads((ROOT / "models/manifest.json").read_text())
RATE = 16000
CHUNK = int(os.getenv("RZ_CHUNK_SECONDS", "8"))
THRESHOLD = int(os.getenv("RZ_WARN_SCORE", "70"))
CONTEXT = int(os.getenv("RZ_CONTEXT", "3072"))
LAYERS = int(os.getenv("RZ_GPU_LAYERS", "0"))
THREADS = int(os.getenv("RZ_THREADS", str(min(4, os.cpu_count() or 1))))
DEVICE = os.getenv("RZ_WHISPER_DEVICE", "auto").lower()
LANGUAGE = os.getenv("RZ_LANGUAGE", "auto").lower()
MAX_SECONDS = 600
MAX_BYTES = 32 * 1024 * 1024
if not (3 <= CHUNK <= 12 and 1 <= THRESHOLD <= 100 and 2048 <= CONTEXT <= 8192
        and -1 <= LAYERS <= 64 and 1 <= THREADS <= 64 and DEVICE in {"cpu","cuda","auto"} and LANGUAGE in {"auto","hi","en"}):
    raise ValueError("Invalid .env option. Check the ranges in .env.example.")

