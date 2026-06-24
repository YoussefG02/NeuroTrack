# NeuroTrack Phase 2 submission image.
#
# Standard CUDA PyTorch base (NOT JetPack - the organizer asked not to use it).
# torch 2.1.0 + torchvision 0.16.0 + CUDA 11.8 ship in the base, so the rest of
# the deps come from requirements.txt. Everything is baked into the image, so
# the eval host needs no internet (the organizer warned it may have none).
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# System libraries OpenCV needs to decode video.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install Python deps first for layer caching (torch/torchvision already present).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the full submission (the model.pth is committed under checkpoints/).
COPY . .

# Build-time smoke test: prove the committed model loads with no internet.
# The build host has no GPU, so this exercises the CPU fallback path too.
RUN python -c "import predictor; predictor.load_model('cpu'); print('NeuroTrack load OK (no internet, CPU)')"

# The organizer runs the 4-command flow themselves; this default CMD documents
# and reproduces it for a quick `docker run`.
CMD ["bash", "-c", "python download.py && python inference.py data/test.json hidden predictions.csv && python check_submission.py sample_submission.csv predictions.csv"]
