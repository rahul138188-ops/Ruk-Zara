import asyncio
import json
import logging
import time
from typing import Literal
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from . import config as cfg
from .audio_processor import decode, chunks, InvalidAudio
from .conversation_buffer import Conversation
from .decision_engine import text_result, audio_result, status
from .schemas import Assessment, TextInput
from .models import ModelFailure
from .live_monitor import live
from .runtime import usage


class JsonLog(logging.Formatter):
    def format(self, record):
        return json.dumps({"time":self.formatTime(record),"level":record.levelname,"event":record.getMessage()})


log = logging.getLogger("rukzara")
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLog())
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False

app = FastAPI(title="Ruk Zara",version="1.0", docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","[::1]"])


@app.middleware("http")
async def privacy(request, call_next):
    origin = request.headers.get("origin")
    if request.method == "POST" and origin and origin != "http://"+request.headers.get("host",""):
        return JSONResponse({"detail":"Use the locally hosted dashboard."},status_code=403)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(ModelFailure)
async def model_error(request, exc):
    return JSONResponse({"detail":str(exc),"model_status":status()},status_code=503)


@app.get("/health")
def health():
    return {"service":"Ruk Zara","status":"online","language":cfg.LANGUAGE,"chunk_seconds":cfg.CHUNK,"threshold":cfg.THRESHOLD}


@app.get("/model-status")
def model_status():
    return status()


@app.post("/predict/text",response_model=Assessment)
def predict_text(body:TextInput,threshold:int=Query(cfg.THRESHOLD,ge=1,le=100)):
    return text_result(Conversation(),body.text,threshold)


async def read_audio(request):
    body = bytearray()
    async for part in request.stream():
        if len(body)+len(part)>cfg.MAX_BYTES:
            raise HTTPException(413,"Maximum upload size is 32 MiB.")
        body.extend(part)
    try:
        return await asyncio.to_thread(decode,body)
    except InvalidAudio as exc:
        raise HTTPException(422,str(exc)) from None


@app.post("/predict/audio",response_model=Assessment)
async def predict_audio(request:Request,chunk_seconds:int=Query(cfg.CHUNK,ge=3,le=12),
                        threshold:int=Query(cfg.THRESHOLD,ge=1,le=100),
                        language:Literal["auto","hi","en"]=cfg.LANGUAGE):
    began = time.perf_counter()
    data = await read_audio(request)
    history = Conversation()
    segments = []
    latest_cues = None
    triggered = False
    for block, offset in chunks(data,chunk_seconds):
        result = await asyncio.to_thread(audio_result,history,block,offset,threshold,language)
        segments.extend(result.segments)
        latest_cues = result.emotional_cues or latest_cues
        triggered = triggered or result.alert
    return result.model_copy(update={"segments":segments,"emotional_cues":latest_cues,"alert":triggered,"transcript":" ".join(row["text"] for row in segments),
                                     "inference_time_ms":round((time.perf_counter()-began)*1000)})


@app.post("/predict/progressive")
async def progressive(request:Request,chunk_seconds:int=Query(cfg.CHUNK,ge=3,le=12),
                      threshold:int=Query(cfg.THRESHOLD,ge=1,le=100),
                      language:Literal["auto","hi","en"]=cfg.LANGUAGE):
    data = await read_audio(request)
    async def events():
        history = Conversation()
        try:
            for block,offset in chunks(data,chunk_seconds):
                if await request.is_disconnected():
                    return
                result = await asyncio.to_thread(audio_result,history,block,offset,threshold,language)
                yield json.dumps({"type":"assessment","offset":offset,"result":result.model_dump()})+"\n"
            yield '{"type":"done"}\n'
        except ModelFailure as exc:
            yield json.dumps({"type":"error","message":str(exc)})+"\n"
    return StreamingResponse(events(),media_type="application/x-ndjson")


app.get("/runtime")(usage)
app.websocket("/ws/live")(live)
app.mount("/assets", StaticFiles(directory=cfg.ROOT/"frontend"), name="assets")


@app.get("/")
def dashboard():
    return FileResponse(cfg.ROOT/"frontend/index.html")

