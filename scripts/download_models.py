"""Fetch only the pinned runtime files, verify each file, then install atomically."""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from huggingface_hub import hf_hub_download
from filelock import FileLock
from app.config import MODELS, MANIFEST


def valid(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    reference = meta["digest"]
    digest = hashlib.sha256() if len(reference) == 64 else hashlib.sha1()
    if len(reference) == 40:
        digest.update(f"blob {meta['size']}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == reference


def main(check_only=False):
    MODELS.mkdir(parents=True, exist_ok=True)
    with FileLock(str(MODELS / ".download.lock")):
        install(check_only)


def install(check_only):
    pending = [(name, model, file, meta) for name, model in MANIFEST.items()
               for file, meta in model["files"].items() if not valid(MODELS/name/file, meta)]
    if pending and check_only:
        raise SystemExit("Missing or invalid: " + ", ".join(f"{n}/{f}" for n, _, f, _ in pending))
    needed = sum(meta["size"] for _, _, _, meta in pending)
    if shutil.disk_usage(MODELS).free < needed + 256 * 1024**2:
        raise SystemExit(f"Need {needed / 1024**3:.2f} GiB plus working space for pending files.")
    for name, spec, file, meta in pending:
        dest = MODELS / name
        stage = dest / ".staging"
        dest.mkdir(exist_ok=True)
        print(f"Downloading {name}/{file}", flush=True)
        path = Path(hf_hub_download(repo_id=spec["repo"], filename=file, revision=spec["revision"],
                                    local_dir=stage))
        if not valid(path, meta):
            path.unlink(missing_ok=True)
            raise SystemExit(f"Integrity check failed for {file}. Run setup again.")
        os.replace(path, dest / file)
        shutil.rmtree(stage)
    print("All three checkpoints verified against their pinned publisher revisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    main(parser.parse_args().verify)

