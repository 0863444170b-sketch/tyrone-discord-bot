FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    OMNI_THREADS=4 \
    OMNI_STEPS=10 \
    OMNI_CFG_STEPS=0 \
    OMNI_BACKEND=openvino \
    OMNI_OV_IR=/home/user/openvino_ir/omnivoice-step-int8.xml \
    OMNI_DTYPE=fp32 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /home/user/app

RUN pip install --no-cache-dir \
        torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir omnivoice fastapi uvicorn soundfile openvino

RUN mkdir -p /home/user/.cache/huggingface /home/user/openvino_ir \
    && chown -R user:user /home/user

# Bake k2-fsa/OmniVoice weights and build Thai-calibrated OpenVINO W8A8 (dp0-27) IR
# in a single layer, removing temporary ONNX/calibration and build-only deps afterward.
COPY --chown=user:user build_openvino.py ./
RUN pip install --no-cache-dir onnx nncf \
    && su -s /bin/sh user -c "python3 /home/user/app/build_openvino.py" \
    && pip uninstall -y nncf onnx \
    && rm -rf /tmp/ov_build /root/.cache/pip

USER user

ENV HF_HUB_OFFLINE=1

COPY --chown=user:user auth.py app.py ./

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
