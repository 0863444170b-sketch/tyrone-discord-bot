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
    OMNI_STEPS=8 \
    OMNI_DTYPE=int8 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /home/user/app

RUN pip install --no-cache-dir \
        torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir omnivoice fastapi uvicorn soundfile

RUN mkdir -p /home/user/.cache/huggingface \
    && chown -R user:user /home/user

USER user

# Bake k2-fsa/OmniVoice weights into the container image for fast Azure cold starts.
RUN python -c "import torch; from omnivoice import OmniVoice; OmniVoice.from_pretrained('k2-fsa/OmniVoice', device_map='cpu', dtype=torch.float32, load_asr=False)"

ENV HF_HUB_OFFLINE=1

COPY --chown=user:user auth.py app.py ./

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
