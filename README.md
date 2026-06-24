# NeuroTrack: Efficient Aerial Single-Object Tracking

NeuroTrack is an efficient UAV single-object tracker built for MTC-AIC4 Phase 2.
It pairs a distilled DeiT-Tiny vision-transformer backbone with an OSTrack-style
center-prediction head, and is engineered for the competition's three pressures
at once: tracking accuracy, on-device efficiency, and robustness to both MP4
video-decode artifacts and out-of-distribution footage.

## Headline numbers

- 8.27 M parameters, 2.39 GMACs, 33 MB checkpoint. Far under every efficiency
  budget (50 M params, 30 GFLOPs, 0.5 GB).
- Clean never-trained benchmarks: DTB70 S_acc 0.7936, UAVDT S_acc 0.6212.
- A single PyTorch model, one forward pass per frame. No ensembling, no
  TensorRT, no exotic dependencies.

## What makes it work

1. **Video-decode robustness.** Phase 2 scores predictions on MP4-decoded
   frames, whose pixels differ slightly from the JPG frames used in training.
   On a stateful tracker that small shift occasionally cascades into a lost
   track. We measured this JPG-vs-MP4 gap directly and closed it with
   JPEG/compression augmentation during training.

2. **Efficiency-first, but properly trained.** We found the accuracy gap to a
   three-times-larger DeiT-Small was almost entirely a matter of training, not
   capacity. A properly trained DeiT-Tiny (real backbone learning rate, not a
   frozen backbone) matches DeiT-Small on DTB70 (0.7936 vs 0.7914) at one third
   the parameters, so it wins the efficiency-weighted score.

3. **Out-of-distribution robustness, verified on two benchmarks.** We evaluated
   on two independent never-trained datasets (DTB70 and UAVDT) and found a
   robustness trade-off: training the backbone from an ImageNet init on the
   competition data alone maximizes in-distribution accuracy but collapses on
   foreign footage (UAVDT 0.31). Initializing instead from large-scale tracking
   pretraining (AVTrack) and then training the backbone keeps the in-
   distribution peak while restoring cross-distribution robustness (UAVDT 0.62).
   The shipped model uses this recipe.

## Architecture

- **Backbone:** distilled DeiT-Tiny ViT (embed 192, depth 12, patch 16,
  stride 16), initialized from AVTrack-MD's tracking-pretrained student and
  fine-tuned end to end with compression augmentation.
- **Head:** OSTrack-style CenterPredictor (center, offset, size).
- **Inference post-processing:** adaptive Hann-window motion constraint plus a
  dynamic template update.
- **Device-aware:** uses the GPU when present and falls back to CPU
  automatically, so it runs as-is on any host.

## Repository structure

```text
NeuroTrack_phase2/
├── inference.py            # fixed organizer harness (unmodified)
├── check_submission.py     # fixed organizer harness (unmodified)
├── predictor.py            # our implementation: load_model, read_init_box, run_tracker
├── download.py             # verifies checkpoints/model.pth is present (no internet needed)
├── requirements.txt        # exact pinned dependencies
├── Dockerfile              # standard CUDA PyTorch image, deps + model baked in
├── sample_submission.csv   # organizer sample
├── test.json               # organizer sample manifest
├── checkpoints/
│   └── model.pth           # trained model, committed (33 MB)
├── lib/                    # model + tracker code
└── experiments/            # config files
```

## How to run

The exact evaluation flow:

```bash
pip install -r requirements.txt
python download.py
python inference.py data/test.json hidden predictions.csv
python check_submission.py sample_submission.csv predictions.csv
```

Or via Docker (recommended: it bakes every dependency and the model into the
image, so the pipeline runs with no internet access):

```bash
docker build -t neurotrack-phase2 .
docker run --rm --gpus all neurotrack-phase2
```

The image uses a standard CUDA PyTorch base (`pytorch/pytorch:2.1.0-cuda11.8-
cudnn8-runtime`). It runs on CPU as well if no GPU is available.

## Checkpoint

The trained model ships committed at `checkpoints/model.pth` (33 MB). `download.py`
confirms it is present and performs no network access, so the pipeline never
depends on internet connectivity at evaluation time.

## Predictor interface

`predictor.py` implements the three functions `inference.py` calls:
`load_model(device)`, `read_init_box(path)`, and
`run_tracker(model, video_path, init_box_path)`. `run_tracker` is hardened to
never raise and reconciles its output length to the metadata frame count, so a
decode hiccup cannot zero the run.

## License and attribution

Released under the MIT License (see `LICENSE`). Third-party components (OSTrack,
DeiT, AVTrack, timm, PyTorch, OpenCV) are credited in `THIRD_PARTY_NOTICES.md`,
all under permissive OSI-approved licenses that allow commercial use.
