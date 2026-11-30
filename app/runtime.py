import os
import shutil
import subprocess
import threading
import time

_lock = threading.Lock()
_last_time = time.monotonic()
_last_cpu = time.process_time()
_last_read = {}
_nvidia = shutil.which("nvidia-smi")


def usage():
    global _last_time, _last_cpu, _last_read
    with _lock:
        now = time.monotonic()
        if _last_read and now - _last_time < 5:
            return _last_read
        cpu = time.process_time()
        elapsed = now - _last_time
        percent = min(100,100*(cpu-_last_cpu)/max(elapsed,0.001)/(os.cpu_count() or 1))
        data = {"process_cpu_percent":round(percent,1),"gpu":None}
        if _nvidia:
            try:
                result = subprocess.run([_nvidia,"--query-gpu=name,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=2,check=True,
                    creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                name,load,used,total = result.stdout.splitlines()[0].rsplit(",",3)
                data["gpu"]={"name":name.strip(),"utilization":int(load),"used_mib":int(used),"total_mib":int(total)}
            except (ValueError,IndexError,OSError,subprocess.SubprocessError):
                pass
        _last_read,_last_time,_last_cpu = data,now,cpu
        return data

