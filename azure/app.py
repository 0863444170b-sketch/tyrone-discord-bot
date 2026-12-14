"""Azure Container Apps CPU speech server for Tyrone (k2-fsa/OmniVoice).

Security notes:
- GET / and GET /health are unauthenticated for Azure Startup/Readiness Probes.
- POST /speak strictly enforces Authorization: Bearer <OMNI_API_TOKEN> (fail-closed).
"""

import io
import os
import threading
from contextlib import asynccontextmanager
from typing import Optional

import soundfile as sf
import torch
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse
from omnivoice import OmniVoice
from pydantic import BaseModel, Field

from auth import is_configured, verify_bearer


def _int_env(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(os.getenv(name, str(default)).strip())))
    except ValueError:
        return default


OMNI_THREADS = _int_env("OMNI_THREADS", 4, 1, 16)
OMNI_STEPS = _int_env("OMNI_STEPS", 12, 4, 32)
OMNI_WARMUP_WAIT = _int_env("OMNI_WARMUP_WAIT", 25, 0, 120)
OMNI_INSTRUCT = os.getenv("OMNI_INSTRUCT", "male, middle-aged, low pitch").strip() or "male, middle-aged, low pitch"
OMNI_API_TOKEN = os.getenv("OMNI_API_TOKEN", "").strip()

lock = threading.Lock()
ready_event = threading.Event()
model = None
load_error = ""


def load():
    global model, load_error
    try:
        torch.set_num_threads(OMNI_THREADS)
        loaded = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map="cpu",
            dtype=torch.float32,
            load_asr=False,
        ).eval()
        model = loaded
        ready_event.set()
        print(
            f"Tyrone Azure CPU ready (threads={OMNI_THREADS}, steps={OMNI_STEPS}, auth={is_configured(OMNI_API_TOKEN)})",
            flush=True,
        )
    except Exception as exc:
        load_error = type(exc).__name__
        print("Tyrone Azure model load failed:", load_error, flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=load, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class Speech(BaseModel):
    text: str = Field(min_length=1, max_length=180)
    speed: float = Field(default=0.8, ge=0.5, le=1.5)


@app.get("/")
@app.get("/health")
def health():
    is_ready = model is not None
    payload = {
        "ready": is_ready,
        "engine": "tyrone-azure-cpu",
        "threads": OMNI_THREADS,
        "steps": OMNI_STEPS,
    }
    if load_error and not is_ready:
        payload["error"] = load_error
    return JSONResponse(status_code=200 if is_ready else 503, content=payload)


@app.post("/speak")
def speak(req: Speech, authorization: Optional[str] = Header(default=None)):
    if not is_configured(OMNI_API_TOKEN):
        raise HTTPException(503, "Server auth token not configured")
    if not verify_bearer(authorization, OMNI_API_TOKEN):
        raise HTTPException(401, "Unauthorized")

    if model is None and OMNI_WARMUP_WAIT > 0:
        ready_event.wait(timeout=OMNI_WARMUP_WAIT)
    if model is None or not lock.acquire(blocking=False):
        raise HTTPException(503, "Warming up or busy")

    try:
        text = req.text.strip().replace("ฮ่า ฮ่า ฮ่า", "[laughter]")
        if not text:
            raise HTTPException(400, "Empty")
        lang = "th" if any("ก" <= c <= "๙" for c in text) else "en"
        with torch.inference_mode():
            torch.manual_seed(42)
            audio = model.generate(
                text=text,
                language=lang,
                instruct=OMNI_INSTRUCT,
                num_step=OMNI_STEPS,
                speed=req.speed,
            )[0]
        out = io.BytesIO()
        sf.write(out, audio, 24000, format="WAV", subtype="PCM_16")
        return Response(
            content=out.getvalue(),
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        print("Speech error", type(exc).__name__, flush=True)
        raise HTTPException(503, "Generation failed") from None
    finally:
        lock.release()
