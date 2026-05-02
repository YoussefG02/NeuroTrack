"""Training entry point for NeuroTrack.

Invoked via the top-level launcher:

    python tracking/train.py --script neurotrack --config robust_20ep \\
        --save_dir ./output --mode single --use_wandb 0

Pipeline (driven by config; defaults shown match ``robust_20ep.yaml``):

  1. Load YACS config (`experiments/neurotrack/<config>.yaml`) and update
     the global cfg singleton.
  2. Build train / val dataloaders. ``KAGGLE_TRAIN`` reads the AIC-4
     ``public_train`` split from `lib/train/admin/local.py::kaggle_train_dir`;
     ``KAGGLE_VAL`` is a held-out 10% slice of the same split, NEVER
     ``public_lb`` or any external benchmark. (See
     ``lib/train/dataset/kaggle_train.py``.)
  3. Build the NeuroTrack model (``lib/models/neurotrack/neurotrack.py``).
     The shape-filtered checkpoint loader copies AVTrack-DeiT-Tiny weights
     where shapes match (typically 169/188 tensors) and randomly initialises
     the head and CE-mask tensors.
  4. Construct the loss objective: GIoU + L1 + focal-classification + cosine.
     Weights come from ``cfg.TRAIN.GIOU_WEIGHT`` / ``L1_WEIGHT``. The actor
     (``lib/train/actors/neurotrack.py``) layers the robustness-aware
     contributions on top: Cox-process occlusion masks
     (``lib/train/data/cox_process_mask.py``) and directional motion-blur
     augmentation (``lib/train/data/motion_blur.py``), each with a
     feature-consistency loss against the clean template at
     ``ROBUSTNESS_WEIGHT = 0.5``.
  5. Optimiser: AdamW with split parameter groups. Backbone parameters use
     ``LR * BACKBONE_MULTIPLIER`` (5e-5 * 1e-3 = 5e-8 effectively, since the
     AVTrack init is already UAV-tracker-adapted); the head trains at full
     ``LR`` (5e-5). Step LR-schedule with one drop at ``LR_DROP_EPOCH``
     (epoch 15 for the 20-ep recipe).
  6. ``LTRTrainer.train`` runs ``cfg.TRAIN.EPOCH`` epochs. Checkpoints land
     under ``output/checkpoints/train/neurotrack/<config>/``.
     ``load_latest=True`` means a re-launched run auto-resumes from the
     most recent saved epoch.

Reproducing the champion (LB 0.7414):

  - Use the unmodified ``experiments/neurotrack/robust_20ep.yaml``.
  - Single GPU, batch 8, ~6 hours wallclock on RTX 3060 (12 GB).
  - The val-best checkpoint is epoch 17. Generate the Kaggle CSV with
    ``tracking/kaggle_submit.py --use_adaptive_hann --use_template_update``.

Notes:

  - This recipe FINETUNES the AVTrack-pretrained backbone with a low backbone
    LR. To pretrain from raw ImageNet weights instead, raise
    ``BACKBONE_MULTIPLIER`` to 0.1 and ``LR`` to 4e-4 (the standard
    OSTrack-from-ImageNet recipe).
  - We do not pin a torch random seed; the report documents LB stability
    across reruns.
"""
import os
from lib.utils.box_ops import giou_loss
from torch.nn.functional import l1_loss
from torch.nn import BCEWithLogitsLoss
from lib.train.trainers import LTRTrainer
from torch.nn.parallel import DistributedDataParallel as DDP
from .base_functions import *
from lib.models.neurotrack import build_neurotrack
from lib.train.actors.neurotrack import NeuroTrackActor
import importlib
from ..utils.focal_loss import FocalLoss


def run(settings):
    """Top-level training entry. ``settings`` carries CLI args and the loaded cfg."""
    settings.description = 'Training script for NeuroTrack'

    # 1. Load YACS config from experiments/neurotrack/<config>.yaml.
    if not os.path.exists(settings.cfg_file):
        raise ValueError("%s doesn't exist." % settings.cfg_file)
    config_module = importlib.import_module("lib.config.%s.config" % settings.script_name)
    cfg = config_module.cfg
    config_module.update_config_from_file(settings.cfg_file)
    if settings.local_rank in [-1, 0]:
        print("New configuration is shown below.")
        for key in cfg.keys():
            print("%s configuration:" % key, cfg[key])
            print('\n')

    update_settings(settings, cfg)

    # Per-run log file under <save_dir>/logs/<script>-<config>.log.
    log_dir = os.path.join(settings.save_dir, 'logs')
    if settings.local_rank in [-1, 0]:
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
    settings.log_file = os.path.join(log_dir, "%s-%s.log" % (settings.script_name, settings.config_name))

    # 2. Dataloaders. KAGGLE_TRAIN / KAGGLE_VAL split lives in
    # lib/train/dataset/kaggle_train.py. No public benchmark sequences leak in.
    loader_train, loader_val = build_dataloaders(cfg, settings)

    # 3. Model. Backbone init comes from cfg.MODEL.PRETRAIN_FILE (AVTrack
    # checkpoint by default); shape-mismatched tensors are skipped.
    net = build_neurotrack(cfg)

    net.cuda()
    if settings.local_rank != -1:
        net = DDP(net, device_ids=[settings.local_rank], find_unused_parameters=True)
        settings.device = torch.device("cuda:%d" % settings.local_rank)
    else:
        settings.device = torch.device("cuda:0")
    settings.deep_sup = getattr(cfg.TRAIN, "DEEP_SUPERVISION", False)
    settings.distill = getattr(cfg.TRAIN, "DISTILL", False)
    settings.distill_loss_type = getattr(cfg.TRAIN, "DISTILL_LOSS_TYPE", "KL")

    # 4. Loss objective + actor. Robustness-aware augmentations and
    # feature-consistency losses are added inside NeuroTrackActor.
    focal_loss = FocalLoss()
    objective = {'giou': giou_loss, 'l1': l1_loss, 'focal': focal_loss, 'cls': BCEWithLogitsLoss()}
    loss_weight = {'giou': cfg.TRAIN.GIOU_WEIGHT, 'l1': cfg.TRAIN.L1_WEIGHT, 'focal': 1., 'cls': 1.0, 'cos': 0.2}
    actor = NeuroTrackActor(net=net, objective=objective, loss_weight=loss_weight, settings=settings, cfg=cfg)

    # 5. Optimiser + step LR scheduler. Split parameter groups so the
    # backbone trains at LR * BACKBONE_MULTIPLIER. See base_functions.py.
    optimizer, lr_scheduler = get_optimizer_scheduler(net, cfg)
    use_amp = getattr(cfg.TRAIN, "AMP", False)
    trainer = LTRTrainer(actor, [loader_train, loader_val], optimizer, settings, lr_scheduler, use_amp=use_amp)

    # 6. Train. load_latest=True auto-resumes from the most recent saved
    # epoch under the run's checkpoint dir, so re-launching is idempotent.
    trainer.train(cfg.TRAIN.EPOCH, load_latest=True, fail_safe=True)
