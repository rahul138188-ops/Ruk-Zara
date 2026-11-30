import io
import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from app import config as cfg
from app.audio_processor import decode, chunks, InvalidAudio
from app.conversation_buffer import Conversation
from app.decision_engine import text_result
from app.main import app
from app.models import LocalModel, ModelFailure
from app.schemas import Reading, Finding
from scripts.benchmark import metrics
from scripts.download_models import valid


def wav(rate=8000,seconds=1):
    buf=io.BytesIO()
    with wave.open(buf,"wb") as f:
        f.setparams((2,2,rate,0,"NONE","not compressed"))
        f.writeframes(bytes(rate*seconds*4))
    return buf.getvalue()


class EngineeringTests(unittest.TestCase):
    def setUp(self):
        self.http=TestClient(app,base_url="http://localhost")
        self.addCleanup(self.http.close)

    def test_routes(self):
        self.assertEqual(self.http.get("/health").json()["service"],"Ruk Zara")
        self.assertEqual(set(self.http.get("/model-status").json()),{"emotion","qwen","whisper"})
        self.assertIn("Conversation monitor",self.http.get("/").text)

    def test_reject_empty_text(self):
        self.assertEqual(self.http.post("/predict/text",json={"text":"  "}).status_code,422)

    def test_reject_unreadable_audio(self):
        self.assertEqual(self.http.post("/predict/audio",content=b"broken").status_code,422)
        with self.assertRaises(InvalidAudio):decode(b"")

    def test_resample_downmix(self):
        data=decode(wav())
        self.assertEqual((data.shape,data.dtype),((16000,),np.float32))
        self.assertTrue(np.isfinite(data).all())

    def test_final_partial_chunk(self):
        data=decode(wav(seconds=5))
        blocks=list(chunks(data,4))
        self.assertEqual([(len(x),t) for x,t in blocks],[(64000,0),(16000,4)])

    def test_missing_model_explicit(self):
        with tempfile.TemporaryDirectory() as d,patch.object(cfg,"MODELS",Path(d)):
            with patch("app.scam_detector.qwen.model",None):
                r=self.http.post("/predict/text",json={"text":"A conversation."})
                self.assertEqual(r.status_code,503)
                self.assertIn("missing",r.json()["detail"])

    def test_origin_filter(self):
        self.assertEqual(self.http.post("/predict/text",json={"text":"Hi"},headers={"Origin":"https://example.org"}).status_code,403)

    def test_ws_consent_and_bounds(self):
        with self.http.websocket_connect("ws://localhost/ws/live") as ws:
            ws.send_json({"type":"start","consent":False})
            self.assertEqual(ws.receive_json()["type"],"error")
        with self.http.websocket_connect("ws://localhost/ws/live") as ws:
            ws.send_json({"type":"start","consent":True})
            self.assertEqual(ws.receive_json()["sample_rate"],16000)
            ws.send_bytes(b"x")
            self.assertEqual(ws.receive_json()["type"],"error")

    def test_ws_stop(self):
        with self.http.websocket_connect("ws://localhost/ws/live") as ws:
            ws.send_json({"type":"start","consent":True})
            ws.receive_json()
            ws.send_json({"type":"stop"})
            self.assertEqual(ws.receive_json(),{"type":"done"})

    def test_speech_language_and_long_chunk(self):
        with patch("app.live_monitor.prepare_audio", return_value=([],None,None)) as prepare:
            with self.http.websocket_connect("ws://localhost/ws/live") as ws:
                ws.send_json({"type":"start","consent":True,"language":"hi","chunk_seconds":12})
                self.assertEqual(ws.receive_json()["type"],"ready")
                ws.send_bytes(bytes(12*32000))
                self.assertEqual(ws.receive_json()["type"],"transcript")
                self.assertEqual(ws.receive_json()["result"]["risk_score"],0)
                ws.send_json({"type":"stop"})
                self.assertEqual(ws.receive_json()["type"],"done")
            self.assertEqual(prepare.call_args.args[0].shape,(12*16000,))
            self.assertEqual(prepare.call_args.args[2],"hi")
        self.assertEqual(self.http.post("/predict/audio?language=bad",content=wav()).status_code,422)

    def test_quote_grounding(self):
        reading=Reading(level="HIGH",language="English",summary="Test",apparent_request="Test",
                        context_quote="never spoken",findings=[Finding(category="OTP disclosure",quote="invented quote")])
        with patch("app.scam_detector.analyse",side_effect=lambda h:(reading,h.context())):
            out=text_result(Conversation(),"We spoke yesterday.")
        self.assertEqual(out.risk_score,40)
        self.assertFalse(out.alert)
        self.assertEqual(out.warning_signs,[])

    def test_transcript_survives_unavailable_fraud_model(self):
        import time
        from app.decision_engine import finish_audio
        history=Conversation()
        rows=[{"text":"बैंक से बात करनी है।","start":0,"end":2}]
        with patch("app.scam_detector.analyse",side_effect=ModelFailure("offline")):
            result=finish_audio(history,rows,"hi",None,time.perf_counter(),1)
            self.assertEqual((result.risk_level,result.risk_score,result.alert),("UNCERTAIN",40,False))
            self.assertEqual(result.transcript,rows[0]["text"])
            silence=finish_audio(history,[],None,None,time.perf_counter(),1)
            self.assertEqual(silence.risk_score,40)
            self.assertFalse(silence.alert)

    def test_repeated_and_rearmed_alert(self):
        h=Conversation()
        self.assertEqual([h.warning(score,70) for score in [15,82,87,None,82,15,82]],
                         [False,True,False,False,False,False,True])

    def test_history_bounded_and_anchored(self):
        h=Conversation()
        h.append([{"text":"cited"}])
        h.anchor=h.rows[0]
        h.append([{"text":str(i)} for i in range(100)])
        self.assertEqual(len(h.rows),64)
        self.assertEqual(h.context()[0]["text"],"cited")

    def test_gpu_retry(self):
        def factory(path,device):
            if device=="cuda":raise RuntimeError("out of memory")
            return object()
        with patch("app.models.weights_present",return_value=True):
            m=LocalModel("qwen",factory,lambda:True)
            self.assertEqual(m.call(lambda model:1),1)
            self.assertEqual(m.status()["device"],"cpu")

    def test_integrity(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"test";f.write_bytes(b"abc")
            for digest in (hashlib.sha256(b"abc"),hashlib.sha1(b"blob 3\0abc")):
                self.assertTrue(valid(f,{"size":3,"digest":digest.hexdigest()}))
            self.assertFalse(valid(f,{"size":3,"digest":"a"*64}))

    def test_metrics_abstention(self):
        r=[{"label":a,"predicted":b,"ms":1} for a,b in
           [("fraud","fraud"),("fraud","ambiguous"),("safe","fraud"),("safe","safe")]]
        m=metrics(r)
        self.assertEqual(m["binary_coverage"],0.75)
        self.assertEqual(m["all_fraud_high_risk_recall"],0.5)
        self.assertEqual(m["decided_only"]["false_positive_rate"],0.5)


if __name__=="__main__":
    unittest.main()

