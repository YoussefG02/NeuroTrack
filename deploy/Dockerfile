# Dockerfile for NeuroTrack — Jetson Orin Nano deployment.
#
# IMPORTANT: build from the PROJECT ROOT (not from deploy/) so the build
# context contains lib/, output/, etc. Use the -f flag to point at this
# Dockerfile:
#
#   cd NeuroTrack_clean
#   docker build -t neurotrack -f deploy/Dockerfile .
#
# Default base image targets JetPack 5.1.x on Orin Nano (Ampere, Phase-1
# evaluation hardware class per organizer clarification):
#   FROM nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3
#
# To override for a newer JetPack (e.g. 5.1.3, 6.0) or a non-Jetson
# dev/test host (CUDA-capable desktop), pass --build-arg BASE=<image>:
#
#   docker build -t neurotrack -f deploy/Dockerfile . \
#       --build-arg BASE=nvcr.io/nvidia/l4t-pytorch:r35.4.1-pth2.1-py3
#
#   docker build -t neurotrack -f deploy/Dockerfile . \
#       --build-arg BASE=nvcr.io/nvidia/pytorch:23.10-py3
#
# All listed bases include PyTorch + CUDA + TensorRT bindings; the
# l4t-pytorch images additionally ship `trtexec` on $PATH.

ARG BASE=nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3
FROM ${BASE}

LABEL maintainer="Team NeuroTrack <competition>"
LABEL description="NeuroTrack: efficient aerial single-object tracker for AIC-4"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    WANDB_DISABLED=true

# Runtime system deps (most are already in l4t-pytorch but we re-install
# to handle non-Jetson bases as well).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip \
        libgl1 \
        libglib2.0-0 \
        ca-certificates \
        bash \
    && rm -rf /var/lib/apt/lists/*

# Python deps. We keep the list minimal — the l4t image already supplies
# torch/torchvision and we only add what's missing. NumPy is pinned to
# <2 because pytorch wheels older than 2.3 are built against the NumPy 1.x
# ABI; mixing with NumPy 2.x triggers a runtime "_ARRAY_API not found"
# warning. Pillow is needed by lib/train/data/image_loader.py;
# tensorboardX is loaded transitively by lib/train/admin/__init__.py;
# thop is used by tracking/profile_model.py.
RUN pip3 install --no-cache-dir \
        "numpy<2" \
        opencv-python-headless \
        pyyaml \
        easydict \
        Pillow \
        timm==0.9.7 \
        tensorboardX \
        thop \
        onnx \
        onnxruntime

# Install onnxruntime-gpu only for non-Jetson builds (Jetson needs a custom
# wheel; we leave it to the operator to pull the correct one if desired).
ARG ENABLE_ORT_GPU=0
RUN if [ "$ENABLE_ORT_GPU" = "1" ]; then \
        pip3 install --no-cache-dir onnxruntime-gpu; \
    fi

WORKDIR /workspace/neurotrack

# Copy the project. Order matters for layer caching: code last, data first.
# pretrained_models/ is for retraining only (AVTrack init weights). Inference
# uses the already-trained checkpoint under output/checkpoints/, so we omit
# pretrained_models/ here. Add it manually if you intend to retrain inside
# the container.
COPY lib/                ./lib/
COPY tracking/           ./tracking/
COPY deploy/             ./deploy/
COPY experiments/        ./experiments/
COPY output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar \
     ./output/checkpoints/train/neurotrack/robust_20ep/
COPY submissions/        ./submissions/
COPY report/             ./report/
COPY README.md           ./

# Smoke-test imports at build time (catch missing deps early).
RUN python3 -c "import torch; import numpy as np; import cv2; \
                from lib.config.neurotrack.config import cfg; \
                print('NeuroTrack image OK. PyTorch:', torch.__version__)"

# Default entrypoint: run the latency benchmark so a quick `docker run`
# verifies everything works.
CMD ["python3", "deploy/benchmark_latency.py", "--backend", "auto"]
