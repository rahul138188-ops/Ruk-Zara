import json
import os
import unittest
from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
from app import config as cfg
from app.audio_processor import decode
from app.main import app


@unittest.skipUnless(os.getenv("RZ_TEST_MODELS")=="1","Enable real weights with RZ_TEST_MODELS=1")
class RealPathTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app,base_url="http://localhost")
        self.addCleanup(self.client.close)

    def test_progressive_noise(self):
        data=(cfg.ROOT/"sample_data/station-noisy.wav").read_bytes()
        r=self.client.post("/predict/progressive?chunk_seconds=3",content=data)
        events=[json.loads(line) for line in r.text.splitlines()]
        self.assertEqual(events[-1]["type"],"done")
        results=[e["result"] for e in events[:-1]]
        self.assertEqual(len(results),2)
        self.assertTrue(any(x["transcript"] for x in results))
        self.assertTrue(any(x["emotional_cues"] and "label" in x["emotional_cues"] for x in results))

    def test_live_silence_then_speech(self):
        data=decode((cfg.ROOT/"sample_data/station.wav").read_bytes())
        pcm=(np.clip(data,-1,0.9999)*32768).astype("<i2").tobytes()
        with self.client.websocket_connect("ws://localhost/ws/live") as ws:
            ws.send_json({"type":"start","consent":True,"chunk_seconds":4})
            self.assertEqual(ws.receive_json()["type"],"ready")
            ws.send_bytes(bytes(4*32000))
            self.assertEqual(ws.receive_json()["type"],"transcript")
            self.assertEqual(ws.receive_json()["result"]["risk_level"],"UNCERTAIN")
            ws.send_bytes(pcm)
            self.assertTrue(ws.receive_json()["segments"])
            result=ws.receive_json()["result"]
            self.assertTrue(result["transcript"])
            self.assertTrue(result["emotional_cues"]["label"])
            self.assertTrue(all(x["state"]=="loaded" for x in result["model_status"].values()))
            ws.send_json({"type":"stop"})
            self.assertEqual(ws.receive_json()["type"],"done")

