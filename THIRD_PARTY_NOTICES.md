# Third-Party Notices

We release NeuroTrack under the MIT License (see `LICENSE`).

NeuroTrack builds on several open-source components, each under its own permissive license. The notices below give the attribution those licenses ask for.

---

## 1. OSTrack (ECCV 2022)

**Project:** https://github.com/botaoye/OSTrack
**License:** MIT License
**Copyright:** Copyright (c) 2022 Botao Ye
**Citation:**
> Ye, B., Chang, H., Ma, B., Shan, S., Chen, X. "Joint Feature Learning and
> Relation Modeling for Tracking: A One-Stream Framework." ECCV 2022.

**How used:** We took these NeuroTrack files from OSTrack's MIT-licensed code, byte-identical or close to it:

- `lib/models/layers/attn.py`
- `lib/models/layers/attn_blocks.py`
- `lib/models/layers/head.py`
- `lib/models/layers/patch_embed.py`
- `lib/models/layers/rpe.py`
- `lib/models/layers/frozen_bn.py`
- `lib/utils/box_ops.py`
- `lib/utils/ce_utils.py`
- `lib/models/neurotrack/utils.py`
- `lib/models/neurotrack/vit.py` (1-line rename only)
- `lib/models/neurotrack/base_backbone.py` (positional-embedding logic in
  `finetune_track`)
- `lib/models/neurotrack/neurotrack.py` (model skeleton and `forward_head`
  logic)

---

## 2. DeiT: Data-efficient Image Transformers (ICML 2021)

**Project:** https://github.com/facebookresearch/deit
**License:** Apache License 2.0
**Copyright:** Copyright (c) 2015-present, Facebook, Inc. All rights reserved.
**Citation:**
> Touvron, H., Cord, M., Douze, M., Massa, F., Sablayrolles, A., Jégou, H.
> "Training data-efficient image transformers & distillation through
> attention." ICML 2021.

**How used:**
- We adapted `lib/models/neurotrack/deit.py` from DeiT's reference
  `DistilledVisionTransformer` code.
- The AVTrack-MD checkpoint we ship (see Section 3) traces upstream to
  FAIR's Apache-2.0 ImageNet-supervised DeiT-Tiny (non-distilled)
  checkpoint, `deit_tiny_patch16_224-a1311bcf.pth`. AVTrack-MD then
  performed its own student/teacher distillation on top of that init;
  the "distilled" in the AVTrack filename refers to that internal
  student/teacher scheme, not the upstream FAIR distilled variant. We
  do not redistribute the FAIR DeiT weight file; we ship only the
  AVTrack-derived checkpoint. **NeuroTrack's training chain uses no
  MAE weights anywhere** (verified against AVTrack's source: MAE
  references appear only as inactive timm registry entries, never
  selected by any AVTrack configuration).

---

## 3. AVTrack (ICML 2024)

**Project:** https://github.com/wuyou3474/AVTrack
**License:** MIT License
**Copyright:** Copyright (c) 2024 You Wu
**Citation:**
> Li, Y., Liu, M., Wu, Y., Wang, X., Yang, X., Li, S. "Learning Adaptive and
> View-Invariant Vision Transformer for Real-Time UAV Tracking." in ICML, 2024.

**How used:** We initialise from AVTrack-MD's released
`avtrack_deit_tiny_distilled.pth.tar`, which is a **6-layer half-depth
distilled student** of FAIR's 12-layer DeiT-Tiny (`a1311bcf.pth`,
Apache-2.0, ImageNet-supervised). The "distilled" in the AVTrack
filename refers to AVTrack-MD's own student/teacher scheme, not
upstream weight provenance. Our NeuroTrack model is a full 12-layer
DeiT-Tiny, so the AVTrack-MD student initialises layers 0-5 of our
backbone; layers 6-11 plus the tracking head start randomly initialised
and are trained from scratch on the AIC-4 `public_train` split with our
own robustness-aware objective.

---

## 4. timm: PyTorch Image Models

**Project:** https://github.com/huggingface/pytorch-image-models
**License:** Apache License 2.0
**Copyright:** Copyright 2019 Ross Wightman

**How used:** We import helpers and reference classes at runtime from
several timm modules: `timm.models.layers` (`trunc_normal_`, `DropPath`,
`Mlp`, `to_2tuple`, `lecun_normal_`), `timm.models.vision_transformer`
(`VisionTransformer`, `_cfg`), `timm.models.registry` (`register_model`),
`timm.models.helpers` (`build_model_with_cfg`, `named_apply`,
`adapt_input_conv`), and `timm.data` (ImageNet normalization constants).
We do not vendor any timm code into NeuroTrack.

---

## 5. Standard runtime dependencies

We import the following standard Python libraries at runtime without
redistributing them; each project hosts its own license text:

- PyTorch (BSD-3-Clause), torchvision (BSD-3-Clause)
- NumPy (BSD-3-Clause)
- OpenCV / opencv-python-headless (Apache-2.0)
- Pillow (HPND, MIT-style)
- PyYAML (MIT)
- gdown (MIT)
- pandas (BSD-3-Clause)

**easydict (LGPL-3.0).** We import `easydict.EasyDict` for attribute-style
access to the config object (`lib/config/neurotrack/config.py`). easydict is
licensed under the LGPL-3.0 (weak copyleft). We use it **unmodified as a dynamic
library import**, which the LGPL explicitly permits from software under any
license; the dependency is independently installable and can be replaced or
relinked without affecting NeuroTrack's own MIT-licensed code. The LGPL does not
restrict commercial use of software that merely imports the library. Project:
https://github.com/makinacorpus/easydict

---

## What is original to NeuroTrack (MIT, see `LICENSE`)

The NeuroTrack team wrote the following from scratch, with no third-party inheritance:

- The robustness-aware fine-tuning objective (`lib/train/actors/neurotrack.py`),
  including Cox-process occlusion masking and directional motion-blur
  invariance losses.
- Cox-process occlusion masking implementation
  (`lib/train/data/cox_process_mask.py`).
- Directional motion-blur augmentation
  (`lib/train/data/motion_blur.py`).
- Shape-filtered pretrained-weight loader helper in
  `lib/models/neurotrack/neurotrack.py::_load_filtered_checkpoint`.
- NeuroTrack inference tracker with post-processing toggles
  (`lib/test/tracker/neurotrack.py`).
- Kaggle MTC-AIC4 training dataset class
  (`lib/train/dataset/kaggle_train.py`).
- The configuration and training-recipe tooling shipped here
  (`experiments/neurotrack/robust_20ep.yaml`,
  `experiments/neurotrack/robust_tiny3.yaml`, `tracking/train.py`) and the
  Phase 2 inference entry point (`predictor.py`).
