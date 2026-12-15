"""Azure Container Apps fast CPU speech server for Tyrone (omnivoice.cpp / GGML Q8_0).

Security notes:
- GET / and GET /health are unauthenticated for Azure Startup/Readiness Probes.
- POST /speak strictly enforces Authorization: Bearer <OMNI_API_TOKEN> (fail-closed).
"""

import ctypes
import io
import os
import subprocess
import threading
import wave
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from auth import is_configured, verify_bearer


def _int_env(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(os.getenv(name, str(default)).strip())))
    except ValueError:
        return default


OMNI_THREADS = _int_env("OMNI_THREADS", 2, 1, 16)
OMNI_STEPS = _int_env("OMNI_STEPS", 8, 4, 32)
OMNI_WARMUP_WAIT = _int_env("OMNI_WARMUP_WAIT", 25, 0, 120)
OMNI_INSTRUCT = os.getenv("OMNI_INSTRUCT", "male, middle-aged, low pitch").strip() or "male, middle-aged, low pitch"
OMNI_API_TOKEN = os.getenv("OMNI_API_TOKEN", "").strip()
OMNI_MODEL_PATH = os.getenv("OMNI_MODEL_PATH", "/home/user/models/omnivoice-base-Q8_0.gguf").strip()
OMNI_CODEC_PATH = os.getenv("OMNI_CODEC_PATH", "/home/user/models/omnivoice-tokenizer-Q8_0.gguf").strip()
OMNI_LIB_PATH = os.getenv("OMNI_LIB_PATH", "/home/user/app/libtyrone_ov.so").strip()

lock = threading.Lock()
ready_event = threading.Event()
lib = None
ctx = None
load_error = ""


def _bind_lib(path: str):
    so = ctypes.CDLL(path)
    so.tyrone_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    so.tyrone_init.restype = ctypes.c_void_p
    so.tyrone_speak.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int16)),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    so.tyrone_speak.restype = ctypes.c_int
    so.tyrone_free_pcm.argtypes = [ctypes.POINTER(ctypes.c_int16)]
    so.tyrone_free_pcm.restype = None
    so.tyrone_free.argtypes = [ctypes.c_void_p]
    so.tyrone_free.restype = None
    return so


def load():
    global lib, ctx, load_error
    try:
        os.environ["OMNI_THREADS"] = str(OMNI_THREADS)
        os.environ["OMP_NUM_THREADS"] = str(OMNI_THREADS)
        os.environ["OPENBLAS_NUM_THREADS"] = str(OMNI_THREADS)
        so = _bind_lib(OMNI_LIB_PATH)
        err = ctypes.create_string_buffer(512)
        handle = so.tyrone_init(
            OMNI_MODEL_PATH.encode("utf-8"),
            OMNI_CODEC_PATH.encode("utf-8"),
            err,
            len(err),
        )
        if not handle:
            raise RuntimeError(err.value.decode("utf-8", errors="replace") or "ov_init returned NULL")
        lib = so
        ctx = handle
        ready_event.set()
        print(
            f"Tyrone Azure GGML ready (threads={OMNI_THREADS}, steps={OMNI_STEPS}, auth={is_configured(OMNI_API_TOKEN)})",
            flush=True,
        )
    except Exception as exc:
        load_error = f"{type(exc).__name__}: {exc}"[:200]
        print("Tyrone Azure GGML load failed:", load_error, flush=True)


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int, speed: float) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    wav_bytes = buf.getvalue()
    if abs(speed - 1.0) <= 0.02:
        return wav_bytes
    proc = subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            "pipe:0",
            "-af",
            f"atempo={speed:.3f}",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-f",
            "wav",
            "pipe:1",
        ],
        input=wav_bytes,
        capture_output=True,
        check=True,
        timeout=15,
    )
    return proc.stdout


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=load, daemon=True).start()
    yield
    if lib is not None and ctx is not None:
        lib.tyrone_free(ctx)


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


class Speech(BaseModel):
    text: str = Field(min_length=1, max_length=180)
    speed: float = Field(default=0.9, ge=0.5, le=1.5)


@app.get("/")
@app.get("/health")
def health():
    is_ready = ctx is not None
    payload = {
        "ready": is_ready,
        "engine": "tyrone-azure-ggml",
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

    if ctx is None and OMNI_WARMUP_WAIT > 0:
        ready_event.wait(timeout=OMNI_WARMUP_WAIT)
    if ctx is None or lib is None or not lock.acquire(blocking=False):
        raise HTTPException(503, "Warming up or busy")

    pcm_ptr = ctypes.POINTER(ctypes.c_int16)()
    try:
        text = req.text.strip().replace("ฮ่า ฮ่า ฮ่า", "[laughter]")
        if not text:
            raise HTTPException(400, "Empty")
        lang = "th" if any("ก" <= c <= "๙" for c in text) else "en"
        n_samples = ctypes.c_int(0)
        sample_rate = ctypes.c_int(24000)
        err = ctypes.create_string_buffer(512)

        rc = lib.tyrone_speak(
            ctx,
            text.encode("utf-8"),
            lang.encode("utf-8"),
            OMNI_INSTRUCT.encode("utf-8"),
            OMNI_STEPS,
            42,
            ctypes.byref(pcm_ptr),
            ctypes.byref(n_samples),
            ctypes.byref(sample_rate),
            err,
            len(err),
        )
        if rc != 0 or not pcm_ptr or n_samples.value <= 0:
            msg = err.value.decode("utf-8", errors="replace")
            print("GGML speech error", rc, msg, flush=True)
            raise HTTPException(503, "Generation failed")

        pcm_bytes = ctypes.string_at(pcm_ptr, n_samples.value * 2)
        wav_bytes = _pcm_to_wav(pcm_bytes, sample_rate.value, req.speed)
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )
    except HTTPException:
        raise
    except Exception as exc:
        print("Speech error", type(exc).__name__, flush=True)
        raise HTTPException(503, "Generation failed") from None
    finally:
        if pcm_ptr and lib is not None:
            lib.tyrone_free_pcm(pcm_ptr)
        lock.release()
