"""Azure Container Apps fast CPU speech server for Tyrone (k2-fsa/OmniVoice).

Supports:
- OpenVINO W8A8 (dp0-27 SmoothQuant) on Intel AVX-512 VNNI (~2x faster than PyTorch FP32)
- Optional Hybrid Early-CFG (`OMNI_CFG_STEPS`) to run CFG on initial semantic steps
  and single-batch conditional refinement on final acoustic steps
- Automatic fallback to PyTorch FP32 if OpenVINO IR is absent or `OMNI_BACKEND=pytorch`

Security notes:
- GET / and GET /health are unauthenticated for Azure Startup/Readiness Probes.
- POST /speak strictly enforces Authorization: Bearer <OMNI_API_TOKEN> (fail-closed).
"""

import dataclasses
import gc
import io
import math
import os
import threading
import types
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, Header, HTTPException, Response
from fastapi.responses import JSONResponse
from omnivoice import OmniVoice
from omnivoice.models import omnivoice as omod
from pydantic import BaseModel, Field

from auth import is_configured, verify_bearer


def _int_env(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(os.getenv(name, str(default)).strip())))
    except ValueError:
        return default


OMNI_THREADS = _int_env("OMNI_THREADS", 4, 1, 16)
OMNI_STEPS = _int_env("OMNI_STEPS", 10, 4, 32)
OMNI_CFG_STEPS = _int_env("OMNI_CFG_STEPS", 0, 0, 32)  # 0 = full CFG all steps
OMNI_WARMUP_WAIT = _int_env("OMNI_WARMUP_WAIT", 30, 0, 120)
OMNI_BACKEND = os.getenv("OMNI_BACKEND", "openvino").strip().lower()
OMNI_OV_IR = Path(os.getenv("OMNI_OV_IR", "/home/user/openvino_ir/omnivoice-step-int8.xml"))
OMNI_DTYPE = os.getenv("OMNI_DTYPE", "fp32").strip().lower()
OMNI_INSTRUCT = os.getenv("OMNI_INSTRUCT", "male, middle-aged, low pitch").strip() or "male, middle-aged, low pitch"
OMNI_API_TOKEN = os.getenv("OMNI_API_TOKEN", "").strip()

lock = threading.Lock()
ready_event = threading.Event()
model = None
active_backend = "pytorch"
active_dtype = "fp32"
load_error = ""

_ORIG_GENERATE_ITERATIVE = omod.OmniVoice._generate_iterative


def _install_hybrid_cfg(loaded: OmniVoice, cfg_steps: int) -> None:
    """Run B=2 CFG for the first `cfg_steps` steps, then B=1 cond-only for final steps."""
    if cfg_steps <= 0:
        return

    def _generate_iterative_hybrid(self_, task, gen_config):
        if gen_config.guidance_scale == 0 or cfg_steps >= gen_config.num_step:
            return _ORIG_GENERATE_ITERATIVE(self_, task, gen_config)

        b = task.batch_size
        inputs_list = [
            self_._prepare_inference_inputs(
                task.texts[i],
                task.target_lens[i],
                task.ref_texts[i],
                task.ref_audio_tokens[i],
                task.langs[i],
                task.instructs[i],
                gen_config.denoise,
            )
            for i in range(b)
        ]

        c_lens = [inp["input_ids"].size(2) for inp in inputs_list]
        max_c_len = max(c_lens)
        pad_id = self_.config.audio_mask_id

        batch_input_ids = torch.full(
            (2 * b, self_.config.num_audio_codebook, max_c_len),
            pad_id,
            dtype=torch.long,
            device=self_.device,
        )
        batch_audio_mask = torch.zeros(
            (2 * b, max_c_len), dtype=torch.bool, device=self_.device
        )
        batch_attention_mask = torch.zeros(
            (2 * b, 1, max_c_len, max_c_len), dtype=torch.bool, device=self_.device
        )

        for i, inp in enumerate(inputs_list):
            c_len, u_len = c_lens[i], task.target_lens[i]
            batch_input_ids[i, :, :c_len] = inp["input_ids"]
            batch_audio_mask[i, :c_len] = inp["audio_mask"]
            batch_attention_mask[i, :, :c_len, :c_len] = True

            batch_input_ids[b + i, :, :u_len] = inp["input_ids"][..., -u_len:]
            batch_audio_mask[b + i, :u_len] = inp["audio_mask"][..., -u_len:]
            batch_attention_mask[b + i, :, :u_len, :u_len] = True
            if max_c_len > u_len:
                pad_diag = torch.arange(u_len, max_c_len, device=self_.device)
                batch_attention_mask[b + i, :, pad_diag, pad_diag] = True

        tokens = torch.full(
            (b, self_.config.num_audio_codebook, max(task.target_lens)),
            self_.config.audio_mask_id,
            dtype=torch.long,
            device=self_.device,
        )

        timesteps = omod._get_time_steps(
            t_start=0.0,
            t_end=1.0,
            num_step=gen_config.num_step,
            t_shift=gen_config.t_shift,
        ).tolist()
        schedules = []
        for t_len in task.target_lens:
            total_mask = t_len * self_.config.num_audio_codebook
            rem = total_mask
            sched = []
            for step in range(gen_config.num_step):
                num = (
                    rem
                    if step == gen_config.num_step - 1
                    else min(
                        math.ceil(total_mask * (timesteps[step + 1] - timesteps[step])),
                        rem,
                    )
                )
                sched.append(int(num))
                rem -= int(num)
            schedules.append(sched)

        layer_ids = torch.arange(
            self_.config.num_audio_codebook, device=self_.device
        ).view(1, -1, 1)
        no_cfg_config = dataclasses.replace(gen_config, guidance_scale=0.0)

        for step in range(gen_config.num_step):
            use_cfg = step < cfg_steps
            if use_cfg:
                batch_logits = self_(
                    input_ids=batch_input_ids,
                    audio_mask=batch_audio_mask,
                    attention_mask=batch_attention_mask,
                ).logits.to(torch.float32)
            else:
                batch_logits = self_(
                    input_ids=batch_input_ids[:b],
                    audio_mask=batch_audio_mask[:b],
                    attention_mask=batch_attention_mask[:b],
                ).logits.to(torch.float32)

            for i in range(b):
                k = schedules[i][step]
                if k <= 0:
                    continue

                c_len, t_len = c_lens[i], task.target_lens[i]
                c_logits = batch_logits[i : i + 1, :, c_len - t_len : c_len, :]
                if use_cfg:
                    u_logits = batch_logits[b + i : b + i + 1, :, :t_len, :]
                    pred_tokens, scores = self_._predict_tokens_with_scoring(
                        c_logits, u_logits, gen_config
                    )
                else:
                    pred_tokens, scores = self_._predict_tokens_with_scoring(
                        c_logits, c_logits, no_cfg_config
                    )

                scores = scores - (layer_ids * gen_config.layer_penalty_factor)
                if gen_config.position_temperature > 0.0:
                    scores = omod._gumbel_sample(scores, gen_config.position_temperature)

                sample_tokens = tokens[i : i + 1, :, :t_len]
                scores.masked_fill_(
                    sample_tokens != self_.config.audio_mask_id, -float("inf")
                )

                _, topk_idx = torch.topk(scores.flatten(), k)
                flat_tokens = sample_tokens.flatten()
                flat_tokens[topk_idx] = pred_tokens.flatten()[topk_idx]
                sample_tokens.copy_(flat_tokens.view_as(sample_tokens))

                tokens[i : i + 1, :, :t_len] = sample_tokens
                batch_input_ids[i : i + 1, :, c_len - t_len : c_len] = sample_tokens
                if use_cfg:
                    batch_input_ids[b + i : b + i + 1, :, :t_len] = sample_tokens

        return [tokens[i, :, : task.target_lens[i]] for i in range(b)]

    loaded._generate_iterative = types.MethodType(_generate_iterative_hybrid, loaded)


def _install_openvino(loaded: OmniVoice, ir_path: Path, threads: int) -> None:
    import openvino as ov

    core = ov.Core()
    compiled = core.compile_model(
        str(ir_path),
        "CPU",
        {
            "INFERENCE_NUM_THREADS": threads,
            "INFERENCE_PRECISION_HINT": "f32",
            "PERFORMANCE_HINT": "LATENCY",
            "ENABLE_CPU_PINNING": "YES",
        },
    )
    request = compiled.create_infer_request()
    out_port = compiled.outputs[0]
    in_names = {inp.any_name for inp in compiled.inputs}
    needs_pos_ids = "position_ids" in in_names

    def ov_forward(
        self_,
        input_ids,
        audio_mask,
        labels=None,
        attention_mask=None,
        document_ids=None,
        position_ids=None,
    ):
        b, _, s = input_ids.shape
        feeds = {
            "input_ids": input_ids.detach().cpu().contiguous().numpy(),
            "audio_mask": audio_mask.detach().cpu().contiguous().numpy(),
            "attention_mask": attention_mask.detach().cpu().contiguous().numpy(),
        }
        if needs_pos_ids:
            pos = position_ids
            if pos is None:
                pos = torch.arange(s, dtype=torch.long).unsqueeze(0).expand(b, -1)
            feeds["position_ids"] = pos.detach().cpu().contiguous().numpy()
        out = request.infer(feeds)[out_port]
        return omod.OmniVoiceModelOutput(
            loss=None, logits=torch.from_numpy(np.ascontiguousarray(out))
        )

    loaded.forward = types.MethodType(ov_forward, loaded)
    # Free the ~2.4 GB PyTorch LLM weights now that OpenVINO handles forward()
    if hasattr(loaded, "llm"):
        loaded.llm = None
        gc.collect()


def load():
    global model, active_backend, active_dtype, load_error
    try:
        torch.set_num_threads(OMNI_THREADS)
        torch.set_num_interop_threads(1)
        loaded = OmniVoice.from_pretrained(
            "k2-fsa/OmniVoice",
            device_map="cpu",
            dtype=torch.float32,
            load_asr=False,
        ).eval()

        if OMNI_BACKEND == "openvino" and OMNI_OV_IR.exists():
            try:
                _install_openvino(loaded, OMNI_OV_IR, OMNI_THREADS)
                active_backend = "openvino"
                active_dtype = "w8a8-dp0-27"
            except Exception as exc:
                print("OpenVINO init fallback to pytorch:", type(exc).__name__, exc, flush=True)
                active_backend = "pytorch"
                active_dtype = "fp32"
        else:
            active_backend = "pytorch"
            active_dtype = "fp32"

        _install_hybrid_cfg(loaded, OMNI_CFG_STEPS)
        model = loaded
        ready_event.set()
        print(
            f"Tyrone Azure CPU ready (backend={active_backend}, threads={OMNI_THREADS}, "
            f"steps={OMNI_STEPS}, cfg_steps={OMNI_CFG_STEPS}, dtype={active_dtype}, "
            f"auth={is_configured(OMNI_API_TOKEN)})",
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
        "backend": active_backend,
        "threads": OMNI_THREADS,
        "steps": OMNI_STEPS,
        "cfg_steps": OMNI_CFG_STEPS,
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
    if model is None or not lock.acquire(timeout=30):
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
        print("Speech error", type(exc).__name__, exc, flush=True)
        raise HTTPException(503, "Generation failed") from None
    finally:
        lock.release()
