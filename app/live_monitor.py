import asyncio
import json
import time
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from . import config as cfg
from .conversation_buffer import Conversation
from .decision_engine import prepare_audio, finish_audio
from .models import ModelFailure


async def monitor(ws, seconds, threshold, language):
    history = Conversation()
    prepared = asyncio.Queue(maxsize=16)
    send_lock = asyncio.Lock()

    async def send(event):
        async with send_lock:
            await ws.send_json(event)

    async def listen():
        offset_samples = 0
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect()
            if message.get("text") is not None:
                if json.loads(message["text"]) != {"type":"stop"}:
                    raise ValueError("Invalid control message.")
                await prepared.put(None)
                return
            raw = message.get("bytes") or b""
            if len(raw)%2 or not 2 <= len(raw) <= seconds*cfg.RATE*2:
                raise ValueError("Expected one 16 kHz mono signed PCM16 chunk.")
            began = time.perf_counter()
            samples = np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768
            rows, detected_language, cues = await asyncio.to_thread(prepare_audio,samples,offset_samples/cfg.RATE,language)
            offset_samples += len(samples)
            await send({"type":"transcript","segments":rows,"detected_language":detected_language})
            await prepared.put((rows,detected_language,cues,began))

    async def judge():
        while True:
            first = await prepared.get()
            if first is None:
                return
            batch = [first]
            stopped = False
            # A slow LLM makes one assessment of all newly transcribed turns.
            # Speech capture continues while that assessment is running.
            while not prepared.empty():
                item = prepared.get_nowait()
                if item is None:
                    stopped = True
                    break
                batch.append(item)
            rows = [r for item in batch for r in item[0]]
            spoken = [item for item in batch if item[0]]
            latest = spoken[-1] if spoken else batch[-1]
            result = await asyncio.to_thread(finish_audio,history,rows,latest[1],latest[2],batch[0][3],threshold)
            await send({"type":"assessment","result":result.model_dump()})
            if stopped:
                return

    tasks = [asyncio.create_task(listen()),asyncio.create_task(judge())]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)


async def live(ws: WebSocket):
    origin = ws.headers.get("origin")
    if origin and origin != "http://" + ws.headers.get("host",""):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        hello = await asyncio.wait_for(ws.receive_json(), 30)
        seconds = int(hello.get("chunk_seconds",cfg.CHUNK))
        threshold = int(hello.get("threshold",cfg.THRESHOLD))
        if hello.get("type") != "start" or hello.get("consent") is not True:
            raise ValueError("Confirm recording consent before starting.")
        language = hello.get("language", cfg.LANGUAGE)
        if language not in ("auto", "hi", "en"):
            raise ValueError("Invalid speech language.")
        if not 3 <= seconds <= 12 or not 1<=threshold<=100:
            raise ValueError("Invalid chunk length or warning threshold.")
        await ws.send_json({"type":"ready","sample_rate":cfg.RATE})
        await monitor(ws,seconds,threshold,language)
        await ws.send_json({"type":"done"})
        await ws.close()
    except WebSocketDisconnect:
        return
    except (ValueError, TypeError, AttributeError, ModelFailure, TimeoutError, RuntimeError) as exc:
        try:
            message = str(exc) if isinstance(exc,(ModelFailure,ValueError)) else "Session interrupted."
            await ws.send_json({"type":"error","message":message})
            await ws.close(code=1011 if isinstance(exc,ModelFailure) else 1008)
        except (WebSocketDisconnect,RuntimeError):
            pass

