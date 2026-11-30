import threading
import time
import urllib.request
import webbrowser
import uvicorn

def open_when_ready():
    for _ in range(80):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8765/health",timeout=1) as reply:
                if b"Ruk Zara" in reply.read():
                    webbrowser.open("http://127.0.0.1:8765")
                    return
        except OSError:
            time.sleep(0.25)

if __name__ == "__main__":
    threading.Thread(target=open_when_ready,daemon=True).start()
    uvicorn.run("app.main:app",host="127.0.0.1",port=8765,access_log=False,ws_max_size=400000)

