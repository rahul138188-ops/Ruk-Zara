"""Send one audio file to the running local server."""
import argparse
import json
from pathlib import Path
import httpx

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("file",type=Path)
    parser.add_argument("--progressive",action="store_true")
    args=parser.parse_args()
    url="http://127.0.0.1:8765/predict/"+("progressive" if args.progressive else "audio")
    with args.file.open("rb") as f, httpx.stream("POST",url,content=f,timeout=None,
            headers={"Content-Type":"application/octet-stream"},trust_env=False) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                event=json.loads(line)
                print(json.dumps(event,ensure_ascii=False,indent=2))
                if event.get("type")=="error":
                    raise SystemExit(1)

