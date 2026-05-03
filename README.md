# NeuroTrack: Efficient Aerial Single-Object Tracker

> ICMTC AIC-4 submission. Public Kaggle leaderboard score: **0.7414**.
> DeiT-Tiny backbone + CenterPredictor head, 8.27 M params, 19.65 ms latency
> on RTX 3060 (well under the 30 ms budget). Methodology: Cox-process
> occlusion masks + directional motion-blur augmentation, license-clean
> pretraining chain. Full technical writeup in `report/report.pdf`.

## Reproducing the public LB 0.7414 result

**1. Direct download link for the trained model checkpoint (32 MB):**

[`NeuroTrack_ep0017.pth.tar`](https://github.com/YoussefG02/NeuroTrack/raw/main/output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar)

The same file is also tracked at that path inside the repo, so a clean
`git clone` already includes it.

**2. Inference command** (this is exactly the command that produced the
bundled `submissions/submission_ep17_hann_template.csv`, public LB 0.7414):

```bash
python tracking/kaggle_submit.py \
    --cfg experiments/neurotrack/robust_20ep.yaml \
    --checkpoint output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar \
    --kaggle_root /path/to/kaggle_data \
    --out submission.csv \
    --use_adaptive_hann --use_template_update
```

`/path/to/kaggle_data` points to the unpacked `mtc-aic-4-phase-i` data
directory containing `metadata/contestant_manifest.json` and the
per-sequence `<dataset>/<seq_name>/` subdirectories.

**3. Training command** (full reproduction from scratch):

Prerequisites:

- Drop the AVTrack DeiT-Tiny init weights at
  `pretrained_models/avtrack_deit_tiny_distilled.pth.tar`. They are
  MIT-licensed and ~120 MB, but not bundled in this repo (size and
  redistribution policy). See `THIRD_PARTY_NOTICES.md` Section 3 for the
  upstream source.
- Edit `lib/train/admin/local.py` so `kaggle_train_dir` points at your
  local copy of the AIC-4 `public_train` data directory.

Then:

```bash
python tracking/train.py \
    --script neurotrack --config robust_20ep \
    --save_dir ./output --mode single --use_wandb 0
```

About 6 hours on a single RTX 3060 (12 GB), 20 epochs. Pick epoch 17
(val-best) for inference. See `lib/train/train_script_neurotrack.py` for the
full pipeline docstring and `experiments/neurotrack/robust_20ep.yaml` for
every training-time parameter (annotated).

## Deployment to Jetson Orin Nano (Round 2/3)

This README covers deploying NeuroTrack on the on-board NVIDIA Jetson
hardware. The organizers clarified that Phase 1 efficiency measurements run on
hardware "similar in performance to a 4 GB Jetson Orin Nano" (Ampere
architecture), and we assume Round 2/3 will target the same class. Submissions
**lock at the end of Phase 1**, so every deployment artifact lives inside this
package and no further code changes happen at runtime.

## Package Contents

```
NeuroTrack_submission/
├── LICENSE                                   # MIT (NeuroTrack)
├── README.md                                 # this file
├── THIRD_PARTY_NOTICES.md                    # license attributions for upstream components
├── lib/                                      # tracker source (Python, inference + training)
├── deploy/
│   ├── Dockerfile                            # l4t-pytorch container for inference
│   ├── neurotrack_ep17.onnx                  # ONNX export (~32 MB), opset 17
│   ├── export_onnx.py                        # script that produced the ONNX (re-runnable)
│   ├── build_tensorrt.sh                     # build TensorRT engine on the target Jetson
│   └── benchmark_latency.py                  # measure latency on any backend
├── experiments/neurotrack/
│   └── robust_20ep.yaml                      # final training config (reference)
├── output/checkpoints/train/neurotrack/robust_20ep/
│   └── NeuroTrack_ep0017.pth.tar             # FINAL TRAINED WEIGHTS (~32 MB, weights-only)
├── report/
│   └── report.pdf                            # 4-page technical report
├── submissions/
│   └── submission_ep17_hann_template.csv     # the 0.7414 LB submission
└── tracking/
    ├── kaggle_submit.py                      # generates the submission CSV (entry point)
    ├── live_demo.py                          # video-in / boxes-out demo runner
    ├── profile_model.py                      # measure params, FLOPs, latency
    └── _init_paths.py                        # path setup imported by the others
```

Note: the AVTrack DeiT-Tiny init weights (`avtrack_deit_tiny_distilled.pth.tar`)
are **not** bundled. The trained checkpoint at
`output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar`
already contains everything inference needs. The init weights are only
required to retrain from scratch; if you need them, they are MIT-licensed and
publicly available from the AVTrack release (see `THIRD_PARTY_NOTICES.md`,
section 3).

To retrain from scratch (reference only), read the comments and docstrings
inside `lib/train/train_script_neurotrack.py` and the
`experiments/neurotrack/robust_20ep.yaml` config.

## The Three Inference Paths

NeuroTrack ships three backends. The PyTorch and ONNX paths load the same
model weights and produce numerically equivalent outputs (we verified the
bundled ONNX matches the PyTorch reference within ~6e-4 on a fixed input).
The TensorRT engine is built on the deployment device, so its numerical
parity with PyTorch should be confirmed there with `deploy/benchmark_latency.py`
(or by running the same fixed-input check after the engine is built). Pick
whichever runtime is available on the target Jetson:

| Backend | When to use | Notes |
|---|---|---|
| **TensorRT FP16** | Production deploys. Needs JetPack with TensorRT. | Recommended path. Should fit inside the 30 ms budget on Orin Nano-class hardware. |
| **ONNX Runtime (CUDA/TRT EP)** | Backup when the TensorRT engine build fails. Needs `onnxruntime-gpu` or `onnxruntime-tensorrt`. | Slower than a dedicated TRT engine but more portable. |
| **PyTorch FP32** | Fallback for any environment. | Slowest. May exceed 30 ms on weaker hardware, so check the bundled benchmark first. |

We did not measure exact latencies on the target hardware ourselves. Trust the
bundled `deploy/benchmark_latency.py` on the actual deployment device.

## Quick Start (Recommended Path)

### Prerequisite: use a Python environment that has the deps

If you see `ModuleNotFoundError: No module named 'cv2'` (or `torch`, `numpy`,
etc.), you are running system Python instead of one with our deps installed.
Two options:

- **Activate the project venv** (development setup):
  ```powershell
  .\path\to\your\venv\Scripts\Activate.ps1
  python tracking/live_demo.py        # now resolves to the venv python
  ```
  PowerShell may complain about execution policy on first run. If it does:
  `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`.

- **Or call the venv python directly** (no activation needed):
  ```powershell
  & ".\path\to\your\venv\Scripts\python.exe" tracking/live_demo.py
  ```

The Docker path below sidesteps all of this. The container ships with every
dep preinstalled.

### Option A: On the Jetson directly (no Docker)

```bash
# 1. Install runtime deps (most JetPack images already have these)
sudo apt-get install -y python3-pip
pip3 install numpy opencv-python pyyaml easydict

# 2. Build TensorRT engine for your hardware (one-time, ~3 min)
cd NeuroTrack_submission
bash deploy/build_tensorrt.sh                # default: FP16
# Output:  deploy/neurotrack_ep17_fp16.engine

# 3. Verify latency hits the 30 ms budget
python3 deploy/benchmark_latency.py --backend tensorrt
# Look for "AIC-4 30ms budget: XX% used  [PASS]"

# 4. Run end-to-end on a test sequence (writes Kaggle CSV)
python3 tracking/kaggle_submit.py \
    --cfg experiments/neurotrack/robust_20ep.yaml \
    --checkpoint output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar \
    --kaggle_root /path/to/kaggle_data \
    --out my_submission.csv \
    --use_adaptive_hann --use_template_update
```

### Option B: Inside the provided Docker container

```bash
# Build from the project root with -f deploy/Dockerfile (the Dockerfile
# expects the build context to contain lib/, output/, etc.)
cd NeuroTrack_submission
docker build -t neurotrack -f deploy/Dockerfile .   # ~10 min build

# Run on a Jetson with the NVIDIA container runtime
docker run --runtime nvidia --rm -it neurotrack \
    bash deploy/build_tensorrt.sh                   # build engine
docker run --runtime nvidia --rm -it neurotrack \
    python3 deploy/benchmark_latency.py --backend tensorrt
```

## Hardware Notes

We did not have access to a physical Jetson during development. The benchmark
script (`deploy/benchmark_latency.py`) measures latency on whatever device
runs it, and that number is what to trust for the deployed configuration. On
a desktop RTX 3060 reference machine the PyTorch path measures **19.65 ms** per
frame (CUDA-event timing, 500-iter average; reproducible via
`tracking/profile_model.py`). Treat that as a sanity check. Measure on the Jetson before relying on
it.

If FP16 misses the 30 ms budget on the deployment device, fall back to INT8
quantization with `build_tensorrt.sh --int8`. To generate the calibration
cache, run ~50–200 representative images through the model in calibration
mode using TensorRT's `IInt8EntropyCalibrator2` API. We do not bundle a
calibration script because it must run on the target Jetson (TensorRT
calibration cannot be cross-compiled). With a DeiT-Tiny-class backbone
(8.27 M params, 2.39 GFLOPs), FP16 alone should be enough on Orin Nano-class
hardware. INT8 is the tighter-margin fallback for weaker Jetson variants.

## Backend-Specific Setup

### TensorRT (Option A path)

JetPack 4.6+ ships TensorRT 8.x. Verify with:

```bash
which trtexec
# typical path: /usr/src/tensorrt/bin/trtexec
trtexec --version
```

Build the FP16 engine (default, recommended):

```bash
bash deploy/build_tensorrt.sh
```

The script auto-locates `trtexec` and writes
`deploy/neurotrack_ep17_fp16.engine`. Engine files are hardware-specific:
they tie to a particular GPU compute capability and TensorRT version.
Rebuild on the deployment device instead of copying engines between
machines.

### ONNX Runtime fallback

```bash
pip3 install onnxruntime-gpu==1.16.* --extra-index-url \
    https://nvidia.box.com/shared/static/<jetson-wheel-url>
python3 deploy/benchmark_latency.py --backend onnx
```

For Orin with JetPack 5.x, NVIDIA publishes prebuilt onnxruntime-gpu wheels.
For the original Nano with JetPack 4.6, build from source (~30 min) or use
the PyTorch fallback.

### PyTorch fallback

Always available through the JetPack-bundled PyTorch:

```bash
python3 deploy/benchmark_latency.py --backend torch \
    --checkpoint output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar
```

## Memory Footprint

| Component | RAM |
|---|---|
| Model weights (FP32) | 32 MB |
| Model weights (FP16, TensorRT) | 17 MB |
| Activation peak (FP16) | ~150 MB |
| Total at runtime | **<250 MB** |

That fits well inside the 4 GB memory of a Jetson Orin Nano-class device.

## Troubleshooting

**`trtexec` not found.** Check `/usr/src/tensorrt/bin/trtexec`. If it is
missing, JetPack did not include TensorRT. Fall back to ONNX Runtime or
PyTorch.

**`Killed` during TensorRT build.** Out of memory. Lower the workspace:
`bash deploy/build_tensorrt.sh --workspace 1`.

**Latency budget exceeded.** Try INT8 (`--int8`). If that still falls short,
drop the search-region size from 256 to 192 (edit
`experiments/neurotrack/robust_20ep.yaml::DATA.SEARCH.SIZE`). It trades a
small amount of accuracy for a meaningful latency cut, but we did not
validate this path ourselves. Re-evaluate on the held-out sequences before
relying on it.

**ONNX output mismatch with PyTorch.** Re-run `deploy/export_onnx.py` from
the source checkpoint. We verified the bundled ONNX matches within 6e-4.

## Reproducibility Statement

- All training ran on a single NVIDIA RTX 3060 (12 GB).
- Total training wallclock: ~6 hours for the champion run.
- Random seed: PyTorch default (we did not pin a single seed; the report
  documents LB result stability across reruns).
- License chain: FAIR DeiT-Tiny ImageNet (Apache 2.0)
  → AVTrack DeiT-Tiny distilled (MIT)
  → NeuroTrack fine-tune on AIC-4 `public_train` (this submission).

### Cross-CUDA reproducibility caveat

The LB score we report (**0.7414**) was measured with our exact host
environment: RTX 3060 + PyTorch 2.11+cu128. The trained checkpoint and
inference code in this package are deterministic given an inference engine,
and we verified that:

- The bundled ONNX export matches the PyTorch reference **within 6e-4** per
  output tensor on a fixed input (`deploy/export_onnx.py`).
- The same checkpoint loads `strict=True` inside the bundled Docker image
  (`pytorch/pytorch:2.1.0-cuda11.8` base) and produces parameter-identical
  forward passes.

**However, bit-exact reproducibility of the final submission CSV does not
hold across CUDA versions.** The CenterPredictor head takes `argmax` over a
16×16 score map; a per-frame difference of ~6e-4 between CUDA kernels can
flip the argmax to a neighbouring cell. Once a frame diverges, the next
frame's search crop differs, and divergence compounds across the sequence.
This is inherent to argmax-based stateful trackers, not specific to
NeuroTrack.

We re-ran the full inference inside the Docker container and the resulting
CSV differs from the bundled reference as follows (per-sequence mean IoU
between the two CSVs):

| Bucket | Sequences |
|---|---|
| Bit-identical track (mean IoU > 0.99) | 19 / 89 |
| Sub-pixel drift (0.95–0.99) | 34 / 89 |
| Moderate drift, still on-target (0.50–0.95) | 34 / 89 |
| Lost target at a different frame (< 0.50) | 2 / 89 |

We expect the resulting LB score in different inference environments to
sit within the ~±0.01 noise band we documented for our perturbation
ablations (Section 4.3 of the report). For an exact reproduction of the
0.7414 score, run inference on the original host environment; for a
"close-enough" reproduction (within noise), the bundled Docker container
or any modern CUDA-capable PyTorch is sufficient.

## Further reading

See `report/report.pdf` for the full technical writeup.
