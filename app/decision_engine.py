import time
import threading
from . import config as cfg
from . import scam_detector, speech_recognition, emotion_analysis
from .models import inference_lock, ModelFailure
from .schemas import Assessment

ACTIONS = {
    "LOW":"Continue normally. Verify independently if the request changes.",
    "MEDIUM":"Pause before acting. Verify the request through a contact method you already trust.",
    "HIGH":"Pause the requested action. Keep credentials private and verify independently through the official app or a known contact.",
    "UNCERTAIN":"Wait for more context before acting on a sensitive request."
}


def status():
    return {m.name:m.status() for m in (speech_recognition.speech, scam_detector.qwen, emotion_analysis.emotion)}


def locate(rows, quote):
    quote = quote.strip()
    if len(quote) < 3:
        return None
    for row in reversed(rows):
        if quote in row["text"]:
            return row
    return None


def assess(history, rows, language, cues, began, threshold, new_segments, tolerate_unavailable=False):
    history.append(rows)
    unavailable = False
    try:
        reading, visible = (scam_detector.analyse(history) if rows else (None, history.context()))
    except ModelFailure:
        if not tolerate_unavailable:
            raise
        reading, visible = None, history.context()
        unavailable = True
    level, score, summary, intent = "UNCERTAIN", 40 if rows else 0, "", ""
    evidence, signs = [], []
    reason = "No intelligible speech in this interval." if not rows else "The available context does not support a grounded assessment."
    if unavailable:
        reason = "Speech was transcribed. The fraud model could not complete the assessment."
    if reading:
        context = locate(visible, reading.context_quote)
        for item in reading.findings[:2]:
            row = locate(visible, item.quote)
            if row and reading.level in ("HIGH","MEDIUM") and item.quote.strip() not in [e["quote"] for e in evidence]:
                evidence.append({"sign":item.category,"quote":item.quote.strip(),"segment_id":row["id"],
                                 "start":row.get("start"),"end":row.get("end")})
                if item.category not in signs:
                    signs.append(item.category)
        if evidence or (context and reading.level in ("LOW","UNCERTAIN")):
            level = reading.level
            summary, intent = reading.summary, reading.apparent_request
            if evidence:
                history.anchor = locate(visible,evidence[0]["quote"])
                score = (82 if level == "HIGH" else 52) + 5 * (len(signs)-1)
                reason = "The assessment cites " + ", ".join(signs).lower() + " in the conversation."
            elif level == "LOW":
                history.anchor = None
                score = 15
                reason = "The cited exchange was interpreted as ordinary or explicitly contextualized."
            if not evidence and context:
                evidence.append({"sign":None,"quote":reading.context_quote,"segment_id":context["id"],
                                 "start":context.get("start"),"end":context.get("end")})
        language = language or reading.language
    if not rows and history.last:
        # Silence adds no new evidence and must not clear an existing warning.
        return history.last.model_copy(update={"segments":[],"transcript":"","emotional_cues":None,
              "alert":False,"model_status":status(),"inference_time_ms":round((time.perf_counter()-began)*1000)})
    result = Assessment(scam_detected={"LOW":False,"MEDIUM":None,"HIGH":True,"UNCERTAIN":None}[level],
        risk_level=level,risk_score=score,detected_language=language,transcript=" ".join(r["text"] for r in rows),
        segments=new_segments,conversation_summary=summary,apparent_intent=intent,emotional_cues=cues,
        warning_signs=signs,supporting_evidence=evidence,reasoning_summary=reason,recommended_action=ACTIONS[level],
        inference_time_ms=round((time.perf_counter()-began)*1000),model_status=status(),
        alert=history.warning({"LOW":0,"UNCERTAIN":None}.get(level,score),threshold),context_trimmed=len(visible)<history.seen)
    history.last = result
    return result


def text_result(history, text, threshold=cfg.THRESHOLD):
    began = time.perf_counter()
    with inference_lock:
        rows = [{"text":text[i:i+450],"start":None,"end":None} for i in range(0,len(text),450)]
        return assess(history, rows, None, None, began, threshold, rows)


audio_lock = threading.Lock()


def prepare_audio(samples, offset, language=cfg.LANGUAGE):
    with audio_lock:
        rows, language = speech_recognition.transcribe(samples, offset, language)
        cues = None
        if rows and len(samples) >= cfg.RATE//4:
            try:
                cues = emotion_analysis.classify(samples)
            except ModelFailure as exc:
                cues = {"unavailable":str(exc)}
        return rows, language, cues


def finish_audio(history, rows, language, cues, began, threshold):
    with inference_lock:
        if cues and "label" in cues:
            cues["previous_label"] = history.previous_emotion
            history.previous_emotion = cues["label"]
        return assess(history,rows,language,cues,began,threshold,rows,tolerate_unavailable=True)


def audio_result(history, samples, offset, threshold=cfg.THRESHOLD, language=cfg.LANGUAGE):
    began = time.perf_counter()
    rows, language, cues = prepare_audio(samples,offset,language)
    return finish_audio(history,rows,language,cues,began,threshold)
