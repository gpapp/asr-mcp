# Build and image notes

How the Docker image is built and why it is structured this way. For runtime
settings see [../INSTALLATION.md](../INSTALLATION.md); for dev commands see
[../AGENTS.md](../AGENTS.md).

## Image layout

The Dockerfile uses `pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime` as the base.

- **Why a PyTorch base:** the project needs PyTorch (`qwen3` backend, CUDA probe
  paths) and a CUDA/cuDNN stack that matches ONNX Runtime GPU. The PyTorch
  runtime image already contains `torch`, `torchaudio`, CUDA 12.6 and cuDNN 9,
  so the build does not download the multi-GB `torch` + `nvidia-*` pip wheels.
- **Why CUDA 12 (not 13):** `onnxruntime-gpu` wheels are built against CUDA 12.
  The newest PyTorch runtime tags are CUDA 13-only; 2.14.1-cuda12.6-cudnn9 is the
  latest CUDA 12 runtime line and matches the project's ONNX Runtime GPU
  requirement.
- **Why not `nvidia/cuda` + pip torch wheels:** PyTorch's cu121/cu126 wheels
  declare `nvidia-cublas/cudnn/cufft/...` as pip dependencies, so pip installs
  them even when a CUDA base image is present. Using a CUDA base *and* pip torch
  wheels duplicates the CUDA stack (~2 GB base + ~2.7 GB wheels).

## Layers (cache order)

The Dockerfile is ordered so frequent edits invalidate only small layers:

1. `apt-get` installs `ffmpeg` (runtime system dep).
2. `COPY requirements.txt`.
3. `pip install -r requirements.txt` with a BuildKit pip cache mount. A
   constraints file pins `torch`/`torchaudio` to the base-image versions so
   dependency resolution cannot replace the prebuilt CUDA build.
4. Remove any CPU `onnxruntime` distribution pulled by `faster-whisper`, then
   install `onnxruntime-gpu --no-deps` in the **same** layer. This keeps the CUDA
   execution provider intact without leaving overwritten CPU-wheel files in an
   earlier layer.
5. `pip install pytest` (separate cached layer, before code copy).
6. `COPY asr_mcp` and `COPY tests`.

Practical effect:

- Editing `asr_mcp/` or `tests/` rebuilds only the COPY layers.
- Editing `requirements.txt` rebuilds the requirements/ORT/pytest layers, but
  not the PyTorch base.
- Changing the base image is the expensive operation (image pull).

## ONNX Runtime GPU rule

`faster-whisper` depends on the CPU `onnxruntime` wheel. CPU and GPU wheels
write the same `site-packages/onnxruntime/` files; whichever is installed last
wins. A CPU-last install silently disables CUDA and later fails on
`GPU_SHRINK_RUN_OPTIONS`.

The Dockerfile enforces:

```sh
pip uninstall -y onnxruntime onnxruntime-gpu
pip install --no-deps "onnxruntime-gpu>=1.22.0"
```

For local (non-Docker) installs, run the same two commands after
`pip install -r requirements.txt`.

## Build

```bash
docker compose build asr-mcp
docker compose up -d
```

The compose file passes build context from the repo root (`.`). `.dockerignore`
excludes runtime data/models/voices/logs, VCS metadata, docs, and local
artifacts to keep the context small.
