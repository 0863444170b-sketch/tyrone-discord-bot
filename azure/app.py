"""Azure Container Apps fast CPU speech server for Tyrone (k2-fsa/OmniVoice + oneDNN INT8/BF16).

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
OMNI_STEPS = _int_env("OMNI_STEPS", 8, 4, 32)
OMNI_WARMUP_WAIT = _int_env("OMNI_WARMUP_WAIT", 30, 0, 120)
OMNI_DTYPE = os.getenv("OMNI_DTYPE", "int8").strip().lower()
OMNI_INSTRUCT = os.getenv("OMNI_INSTRUCT", "male, middle-aged, low pitch").strip() or "male, middle-aged, low pitch"
OMNI_API_TOKEN = os.getenv("OMNI_API_TOKEN", "").strip()

lock = threading.Lock()
ready_event = threading.Event()
model = None
active_dtype = "fp32"
load_error = ""


def _apply_cpu_accel(loaded, mode: str) -> str:
    """Optionally apply CPU acceleration (int8 dynamic quant on Linear layers or bf16)."""
    if mode == "int8":
        try:
            target = getattr(loaded, "llm", None) or getattr(loaded, "model", None) or loaded
            quantized = torch.ao.quantization.quantize_dynamic(
                target, {torch.nn.Linear}, dtype=torch.qint8
            )
            if hasattr(loaded, "llm") and target is loaded.llm:
                loaded.llm = quantized
            elif hasattr(loaded, "model") and target is loaded.model:
                loaded.model = quantized
            else:
                return "fp32"
            return "int8"
        except Exception as exc:
            print("INT8 quant fallback to fp32:", type(exc).__name__, exc, flush=True)
            return "fp32"
    if mode == "bf16":
        return "bf16"
    return "fp32"


def load():
    global model, active_dtype, load_error
    try:
        torch.set_num_threads(OMNI_THREADS)
        torch.set_num_interop_threads(1)
        load_dtype = torch.bfloat16 if OMNI_DTYPE == "bf16" else torch.float32
        loaded = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map="cpu",
            dtype=load_dtype,
            load_asr=False,
        ).eval()
        active_dtype = _apply_cpu_accel(loaded, OMNI_DTYPE)
        model = loaded
        ready_event.set()
        print(
            f"Tyrone Azure CPU ready (threads={OMNI_THREADS}, steps={OMNI_STEPS}, dtype={active_dtype}, auth={is_configured(OMNI_API_TOKEN)})",
            flush=True,
        )
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"[:200]
        print("Tyrone Azure model load failed:", load_error, flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=load, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class Speech(BaseModel):
    text: str = Field(min_length=1, max_length=180)
    speed: float = Field(default=0.9, ge=0.5, le=1.5)


@app.get("/")
@app.get("/health")
def health():
    is_ready = model is not None
    payload = {
        "ready": is_ready,
        "engine": "tyrone-azure-cpu",
        "threads": OMNI_THREADS,
        "steps": OMNI_STEPS,
        "dtype": active_dtype,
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
