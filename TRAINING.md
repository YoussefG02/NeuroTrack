# Training NeuroTrack (reproduction)

This repository ships the inference submission plus the training code used to
produce `checkpoints/model.pth`. The model is a DeiT-Tiny tracker initialized
from AVTrack-MD's tracking-pretrained checkpoint, with the full backbone
fine-tuned end to end and compression augmentation.

## Environment

- Python 3.10, PyTorch 2.1 (CUDA 11.8), plus the packages in
  `requirements.txt` and `tensorboardX` for training-time logging.
- A single GPU is enough. We trained on an RTX 3060 (12 GB); a run takes about
  5 to 6 hours.

## Data

- Train on the AIC-4 `public_train` split only (253 loadable sequences). We do
  not add any external benchmark, which keeps DTB70 and UAVDT clean as
  generalization probes.
- Point the dataset root at the data through the `NEUROTRACK_DATA_ROOT`
  environment variable, or edit `lib/train/admin/local.py`.

## Initialization

- Download AVTrack-MD's `avtrack_deit_tiny_distilled.pth.tar` (MIT, from the
  AVTrack release) into `pretrained_models/`. The license chain is documented
  in `THIRD_PARTY_NOTICES.md`.

## Command

```bash
python tracking/train.py --script neurotrack --config robust_tiny3 \
    --save_dir ./output --mode single --use_wandb 0
```

- Config: `experiments/neurotrack/robust_tiny3.yaml` (AVTrack initialization,
  backbone multiplier 0.1, learning rate 4e-4, 30 epochs, compression
  augmentation at p=0.5).
- The final model is epoch 30. Strip the optimizer state and keep only the
  `net` entry of the checkpoint to produce the 33 MB
  `checkpoints/model.pth` that `predictor.py` loads.

The trainer resumes from the latest saved checkpoint automatically
(`load_latest=True`), so an interrupted run can be continued with the same
command.
