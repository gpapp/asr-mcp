# syntax=docker/dockerfile:1
# Prebuilt PyTorch image: ships torch/torchaudio + CUDA 12.6 + cuDNN 9, so we
# skip the multi-GB torch/cu121+nvidia-* wheel download. "Latest" CUDA 12 runtime
# is used (not CUDA 13) because onnxruntime-gpu wheels are built against CUDA 12.
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY requirements.txt .

# faster-whisper pulls the CPU onnxruntime wheel, whose files collide with
# onnxruntime-gpu (same package dir). Drop the CPU distribution, then
# force-reinstall the GPU wheel last so the CUDA execution provider stays
# intact (a silent CPU fallback would crash on GPU_SHRINK_RUN_OPTIONS). Both
# steps stay in this layer so the overwritten CPU files do not bloat the image.
# torch/torchaudio come from the base image; constrain them so deps don't
# replace the prebuilt CUDA build. The pytorch image marks Python as
# externally managed (PEP 668), so installs must opt in explicitly.
RUN --mount=type=cache,target=/root/.cache/uv \
    printf 'torch==%s\ntorchaudio==%s\n' "$(python3 -c 'import torch; print(torch.__version__)')" "$(python3 -c 'import torchaudio; print(torchaudio.__version__)')" > /tmp/constraints.txt && \
    uv pip install --system --break-system-packages -c /tmp/constraints.txt -r requirements.txt && \
    uv pip uninstall --system --break-system-packages onnxruntime onnxruntime-gpu && \
    uv pip install --system --break-system-packages --no-deps "onnxruntime-gpu==1.23.2"

# Install test tooling before COPYing code: editing app code must not
# invalidate (and re-download) the pytest layer.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --break-system-packages pytest

COPY asr_mcp ./asr_mcp
COPY tests ./tests

RUN mkdir -p /app/data /app/logs /app/models /app/voices

ENV PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    LOG_DIR=/app/logs \
    MODEL_CACHE_DIR=/app/models \
    PYTHONPATH=/app

EXPOSE 8080

CMD ["python3", "-m", "uvicorn", "asr_mcp.server:app", "--host", "0.0.0.0", "--port", "8080"]
