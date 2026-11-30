import platform
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def report():
    print(f"Platform {platform.system()} {platform.release()}, Python {sys.version.split()[0]}, {struct.calcsize('P')*8}-bit")
    print(f"Free disk on project volume: {shutil.disk_usage(Path.cwd()).free / 1024**3:.1f} GiB")
    try:
        result = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version",
                                 "--format=csv"],capture_output=True,text=True,timeout=8,check=True)
        print(result.stdout.strip())
    except (OSError,subprocess.SubprocessError):
        print("NVIDIA VRAM information unavailable. CPU mode is supported.")


if __name__ == "__main__":
    report()

