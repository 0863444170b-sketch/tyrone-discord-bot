FROM debian:bookworm-slim AS builder

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates libopenblas-dev pkg-config python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
RUN git clone --depth 1 --recurse-submodules --shallow-submodules \
    https://github.com/ServeurpersoCom/omnivoice.cpp.git omnivoice

# Patch backend_cpu_n_threads() to respect OMNI_THREADS inside cgroup-limited containers.
RUN python3 -c '\
from pathlib import Path; \
p = Path("/src/omnivoice/src/backend.h"); \
s = p.read_text(); \
old = "static int backend_cpu_n_threads(void) {\n    int n = (int) std::thread::hardware_concurrency() / 2;"; \
new = "static int backend_cpu_n_threads(void) {\n    const char * env = std::getenv(\"OMNI_THREADS\");\n    if (env && std::atoi(env) > 0) return std::atoi(env);\n    int n = (int) std::thread::hardware_concurrency() / 2;"; \
assert old in s, "backend_cpu_n_threads signature changed"; \
p.write_text(s.replace(old, new, 1))'

WORKDIR /src/omnivoice/build
RUN cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DOMNIVOICE_SHARED=ON \
        -DGGML_BLAS=ON \
        -DGGML_BLAS_VENDOR=OpenBLAS \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DGGML_BACKEND_DL=OFF \
    && cmake --build . --target omnivoice --config Release -j "$(nproc)"

COPY ov_bridge.c /src/ov_bridge.c
RUN mkdir -p /out/lib \
    && find /src/omnivoice/build -maxdepth 4 -name '*.so*' -exec cp -a {} /out/lib/ \; \
    && gcc -O3 -shared -fPIC -std=c99 -Wall -Werror \
        -I/src/omnivoice/src \
        /src/ov_bridge.c \
        -L/out/lib -lomnivoice -lm \
        -Wl,-rpath,'$ORIGIN' \
        -o /out/lib/libtyrone_ov.so

FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libopenblas0 libgomp1 ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user

ENV HOME=/home/user \
    LD_LIBRARY_PATH=/home/user/app \
    OMNI_THREADS=2 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    OMNI_STEPS=8 \
    OMNI_MODEL_PATH=/home/user/models/omnivoice-base-Q8_0.gguf \
    OMNI_CODEC_PATH=/home/user/models/omnivoice-tokenizer-Q8_0.gguf \
    OMNI_LIB_PATH=/home/user/app/libtyrone_ov.so \
    PYTHONUNBUFFERED=1

WORKDIR /home/user/app

RUN pip install --no-cache-dir fastapi uvicorn

# Download pre-quantized Q8_0 GGUF weights (~945 MB total) into the image for fast cold starts.
RUN mkdir -p /home/user/models \
    && curl -fSL "https://huggingface.co/Serveurperso/OmniVoice-GGUF/resolve/main/omnivoice-base-Q8_0.gguf" \
        -o /home/user/models/omnivoice-base-Q8_0.gguf \
    && curl -fSL "https://huggingface.co/Serveurperso/OmniVoice-GGUF/resolve/main/omnivoice-tokenizer-Q8_0.gguf" \
        -o /home/user/models/omnivoice-tokenizer-Q8_0.gguf \
    && chown -R user:user /home/user

# Copy compiled shared libraries (libomnivoice, libggml*, libtyrone_ov)
COPY --from=builder --chown=user:user /out/lib/ ./
COPY --chown=user:user auth.py app.py ./

USER user

# Verify shared library linkage at build time so missing .so deps fail fast.
RUN python -c "import ctypes; ctypes.CDLL('/home/user/app/libtyrone_ov.so'); print('libtyrone_ov OK')"

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
