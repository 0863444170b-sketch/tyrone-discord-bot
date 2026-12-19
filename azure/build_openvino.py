"""Build-time exporter: OmniVoice PyTorch -> ONNX -> OpenVINO W8A8 (dp0-27) IR.

Runs once during Docker image build so the container ships with a Thai-calibrated
OpenVINO INT8 SmoothQuant IR (keeping Gather, audio_heads, and all 28 down_proj
MatMuls in FP32 for clean, natural speech on Intel AVX-512 VNNI CPUs).
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile
import time
import types
from pathlib import Path

import nncf
import numpy as np
import onnx
import openvino as ov
import torch
import torch.nn as nn
from omnivoice import OmniVoice, OmniVoiceGenerationConfig

OUT_DIR = Path(os.getenv("OMNI_OV_DIR", "/home/user/openvino_ir"))
OUT_XML = OUT_DIR / "omnivoice-step-int8.xml"
INSTRUCT = "male, middle-aged, low pitch"

# 12 diverse Thai, Thai+English, and English prompts -> 120 diffusion-step samples.
CALIB_CORPUS = [
    ("th_short_1", "ฮัลโหล ทำไรอยู่", "th", INSTRUCT),
    ("th_short_2", "ได้ยินเสียงชัดไหมครับ", "th", INSTRUCT),
    ("th_short_3", "ไปเล่นเกมกันเถอะเพื่อน", "th", INSTRUCT),
    ("th_med_1", "สวัสดีครับ ผมสาธุคุณไทโรน กำลังทดสอบเสียงภาษาไทย หนึ่ง สอง สาม", "th", INSTRUCT),
    ("th_med_2", "วันนี้เหนื่อยมากเลย เดี๋ยวขอพักแป๊บหนึ่งแล้วค่อยกลับมาคุยกันนะครับ", "th", INSTRUCT),
    ("th_med_3", "ใครเข้ามาในห้องเสียงแล้วบ้าง ทักทายกันหน่อยครับ [laughter]", "th", INSTRUCT),
    ("th_long_1", "ขอบคุณทุกคนมากเลยครับที่เข้ามาช่วยทดสอบระบบเสียงใหม่ ถ้าได้ยินชัดแล้วช่วยพิมพ์บอกในห้องแชทด้วยนะครับ", "th", INSTRUCT),
    ("th_mix_1", "สวัสดีครับ Test Discord เล่นเกม Valorant หรือ Overwatch ดีครับ", "th", INSTRUCT),
    ("th_mix_2", "ตอนนี้เซิร์ฟเวอร์ Azure Container Apps ออนไลน์พร้อมใช้งานแล้วครับ", "th", INSTRUCT),
    ("th_num_1", "นัดเจอกันตอนสองทุ่มครึ่ง วันที่ยี่สิบธันวาคมนะครับ ห้ามสายเด็ดขาด", "th", INSTRUCT),
    ("en_short_1", "Hello Discord, testing voice latency one two three.", "en", INSTRUCT),
    ("en_med_1", "Welcome to the voice channel. Everything is running smoothly on CPU.", "en", INSTRUCT),
]


class OmniVoiceStep(nn.Module):
    """Exportable diffusion-LM forward subgraph (embeddings + LLM + audio_heads)."""

    def __init__(self, model: OmniVoice):
        super().__init__()
        self.audio_embeddings = model.audio_embeddings
        self.llm = model.llm
        self.audio_heads = model.audio_heads
        self.register_buffer(
            "codebook_layer_offsets",
            model.codebook_layer_offsets.clone().detach(),
            persistent=False,
        )
        self.num_audio_codebook = model.config.num_audio_codebook
        self.audio_vocab_size = model.config.audio_vocab_size

    def forward(
        self,
        input_ids: torch.Tensor,
        audio_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        text_embeds = self.llm.get_input_embeddings()(input_ids[:, 0, :])
        shifted_ids = (
            input_ids * audio_mask.unsqueeze(1).to(input_ids.dtype)
        ) + self.codebook_layer_offsets.view(1, -1, 1)
        audio_embeds = self.audio_embeddings(shifted_ids).sum(dim=1)
        inputs_embeds = torch.where(
            audio_mask.unsqueeze(-1), audio_embeds, text_embeds
        )
        hidden = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            return_dict=True,
        ).last_hidden_state
        logits_flat = self.audio_heads(hidden)
        b, s = hidden.size(0), hidden.size(1)
        return logits_flat.view(
            b, s, self.num_audio_codebook, self.audio_vocab_size
        ).permute(0, 2, 1, 3)


def make_dummy_inputs(model: OmniVoice, batch_size: int = 2, seq_len: int = 128):
    cfg = model.config
    c = cfg.num_audio_codebook
    v = cfg.audio_vocab_size
    text_vocab = cfg.llm_config.vocab_size
    g = torch.Generator(device="cpu").manual_seed(0)
    text_ids = torch.randint(0, min(1000, text_vocab), (batch_size, 1, seq_len), generator=g, dtype=torch.long)
    audio_ids = torch.randint(0, v, (batch_size, c - 1, seq_len), generator=g, dtype=torch.long)
    input_ids = torch.cat([text_ids, audio_ids], dim=1).contiguous()
    audio_mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    audio_mask[:, seq_len // 2 :] = True
    attention_mask = torch.ones(batch_size, 1, seq_len, seq_len, dtype=torch.bool)
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch_size, -1).contiguous()
    return input_ids, audio_mask, attention_mask, position_ids


def capture_calibration(model: OmniVoice, calib_dir: Path) -> list[Path]:
    calib_dir.mkdir(parents=True, exist_ok=True)
    orig_forward = type(model).forward
    saved: list[Path] = []
    state = {"tag": "", "step": 0}

    def hooked_forward(
        self_,
        input_ids,
        audio_mask,
        labels=None,
        attention_mask=None,
        document_ids=None,
        position_ids=None,
    ):
        b, _, s = input_ids.shape
        pos = position_ids
        if pos is None:
            pos = torch.arange(s, dtype=torch.long).unsqueeze(0).expand(b, -1)
        out_file = calib_dir / f"{state['tag']}_step{state['step']:02d}.npz"
        np.savez(
            out_file,
            input_ids=input_ids.detach().cpu().numpy(),
            audio_mask=audio_mask.detach().cpu().numpy(),
            attention_mask=attention_mask.detach().cpu().numpy(),
            position_ids=pos.detach().cpu().numpy(),
        )
        saved.append(out_file)
        state["step"] += 1
        return orig_forward(
            self_,
            input_ids=input_ids,
            audio_mask=audio_mask,
            labels=labels,
            attention_mask=attention_mask,
            document_ids=document_ids,
            position_ids=position_ids,
        )

    model.forward = types.MethodType(hooked_forward, model)
    t0 = time.time()
    try:
        gen_cfg = OmniVoiceGenerationConfig(num_step=10, guidance_scale=2.0)
        with torch.inference_mode():
            for tag, text, lang, instruct in CALIB_CORPUS:
                state["tag"] = tag
                state["step"] = 0
                torch.manual_seed(42)
                model.generate(
                    text=text,
                    language=lang,
                    instruct=instruct,
                    generation_config=gen_cfg,
                    speed=1.0,
                )
                print(f"[calib] captured {tag}: {state['step']} steps ({time.time() - t0:.1f}s)", flush=True)
    finally:
        model.forward = types.MethodType(orig_forward, model)
    return saved


def export_onnx(model: OmniVoice, onnx_path: Path) -> None:
    wrapper = OmniVoiceStep(model).eval()
    dummy = make_dummy_inputs(model, batch_size=2, seq_len=128)
    with torch.inference_mode():
        out = wrapper(*dummy)
    print(f"[onnx] dry forward ok: shape={tuple(out.shape)} dtype={out.dtype}", flush=True)

    dynamic_axes = {
        "input_ids": {0: "batch", 2: "seq_len"},
        "audio_mask": {0: "batch", 1: "seq_len"},
        "attention_mask": {0: "batch", 2: "seq_len", 3: "seq_len"},
        "position_ids": {0: "batch", 1: "seq_len"},
        "logits": {0: "batch", 2: "seq_len"},
    }
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="ov-onnx-tmp-") as tmpdir:
        tmp_graph = Path(tmpdir) / "graph.onnx"
        torch.onnx.export(
            wrapper,
            dummy,
            str(tmp_graph),
            input_names=["input_ids", "audio_mask", "attention_mask", "position_ids"],
            output_names=["logits"],
            opset_version=17,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            dynamo=False,
            export_params=True,
        )
        print(f"[onnx] torch.onnx.export done in {time.time() - t0:.1f}s", flush=True)
        proto = onnx.load(str(tmp_graph), load_external_data=True)

    onnx.save_model(
        proto,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=onnx_path.name + "_data",
        size_threshold=1024,
        convert_attribute=False,
    )
    del proto
    gc.collect()
    print(f"[onnx] saved {onnx_path} + external data", flush=True)


def quantize_to_openvino(onnx_path: Path, calib_files: list[Path], out_xml: Path) -> None:
    t0 = time.time()
    ov_model = ov.convert_model(str(onnx_path))
    print(f"[ov] converted ONNX -> IR in {time.time() - t0:.1f}s", flush=True)

    # Keep audio_heads and all 28 down_proj MatMuls in FP32 (dp0-27 recipe).
    exclude_names = []
    dp_count = 0
    heads_count = 0
    sample_matmuls = []
    for op in ov_model.get_ordered_ops():
        if op.get_type_name() == "MatMul":
            fname = op.get_friendly_name()
            if len(sample_matmuls) < 5:
                sample_matmuls.append(fname)
            if "down_proj" in fname:
                exclude_names.append(fname)
                dp_count += 1
            elif "audio_heads" in fname:
                exclude_names.append(fname)
                heads_count += 1
    print(f"[ov] dp0-27 exclusions: down_proj={dp_count}, audio_heads={heads_count}, samples={sample_matmuls}", flush=True)
    if dp_count < 20 or heads_count < 1:
        raise RuntimeError(f"Unexpected MatMul exclusion counts: dp={dp_count}, heads={heads_count}")

    def transform_fn(path_obj: Path):
        d = np.load(path_obj)
        return {
            "input_ids": d["input_ids"],
            "audio_mask": d["audio_mask"],
            "attention_mask": d["attention_mask"],
            "position_ids": d["position_ids"],
        }

    dataset = nncf.Dataset(calib_files, transform_fn)
    ignored = nncf.IgnoredScope(types=["Gather"], names=exclude_names)
    t1 = time.time()
    quantized = nncf.quantize(
        ov_model,
        dataset,
        preset=nncf.QuantizationPreset.MIXED,
        model_type=nncf.ModelType.TRANSFORMER,
        ignored_scope=ignored,
        subset_size=len(calib_files),
        fast_bias_correction=True,
    )
    print(f"[ov] NNCF W8A8 dp0-27 quantization done in {time.time() - t1:.1f}s", flush=True)

    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(quantized, str(out_xml), compress_to_fp16=False)
    bin_size_mb = out_xml.with_suffix(".bin").stat().st_size / (1024 * 1024)
    print(f"[ov] saved {out_xml} ({bin_size_mb:.1f} MB weights)", flush=True)

    # Smoke-test compiled IR with both B=2 (CFG) and B=1 (non-CFG) dynamic shapes
    core = ov.Core()
    compiled = core.compile_model(
        str(out_xml),
        "CPU",
        {
            "INFERENCE_NUM_THREADS": min(4, os.cpu_count() or 4),
            "INFERENCE_PRECISION_HINT": "f32",
            "PERFORMANCE_HINT": "LATENCY",
        },
    )
    req = compiled.create_infer_request()
    sample = transform_fn(calib_files[0])
    out_b2 = req.infer(sample)[compiled.outputs[0]]
    sample_b1 = {k: np.ascontiguousarray(v[:1]) for k, v in sample.items()}
    out_b1 = req.infer(sample_b1)[compiled.outputs[0]]
    print(f"[ov] smoke test OK: B=2 {out_b2.shape}, B=1 {out_b1.shape}", flush=True)


def main() -> None:
    threads = min(4, os.cpu_count() or 4)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)

    work_dir = Path("/tmp/ov_build")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[build] loading k2-fsa/OmniVoice (threads={threads})...", flush=True)
    model = OmniVoice.from_pretrained(
        "k2-fsa/OmniVoice",
        device_map="cpu",
        dtype=torch.float32,
        load_asr=False,
        attn_implementation="sdpa",
    ).eval()
    print(f"[build] loaded in {time.time() - t0:.1f}s", flush=True)

    calib_files = capture_calibration(model, work_dir / "calib")
    onnx_path = work_dir / "omnivoice-step.onnx"
    export_onnx(model, onnx_path)

    # Free PyTorch model RAM before OpenVINO conversion + NNCF quantization
    del model
    gc.collect()

    quantize_to_openvino(onnx_path, calib_files, OUT_XML)
    shutil.rmtree(work_dir, ignore_errors=True)
    print(f"[build] complete in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
