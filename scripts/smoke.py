"""Offline integration check through the production HTTP route, in process."""
from fastapi.testclient import TestClient
from app.config import ROOT
from app.main import app


def main():
    with TestClient(app,base_url="http://localhost") as client:
        r = client.post("/predict/audio?language=en",content=(ROOT/"sample_data/station.wav").read_bytes(),
                        headers={"Content-Type":"audio/wav"})
        r.raise_for_status()
        data = r.json()
        for name,info in data["model_status"].items():
            if info["state"] != "loaded":
                raise SystemExit(f"{name} did not load: {info}")
        if not data["emotional_cues"] or not data["transcript"]:
            raise SystemExit("Speech or emotion output missing for bundled test clip.")
        print("Real audio smoke test passed.")
        print("Transcript:",data["transcript"])
        print("Assessment:",data["risk_level"],"| emotion label:",data["emotional_cues"]["label"],
              "| end-to-end:",data["inference_time_ms"],"ms")


if __name__ == "__main__":
    main()

