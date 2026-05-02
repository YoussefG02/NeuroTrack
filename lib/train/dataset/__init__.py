"""Training dataset classes registered with the NeuroTrack training pipeline.

Only ``KaggleTrain`` is currently in use -- all other public-benchmark
dataset loaders (LaSOT, GOT-10k, COCO, ImageNet-VID, TrackingNet, UAV123,
UAV20L, DTB70, UAVDT, VisDrone-SOT) were either explored in failed
experiments (documented in the report's ablation table) or never used at
all. They have been pruned from the submission package and archived under
``NeuroTrack_archive/lib_pruned/train_dataset/``.

If you need to retrain on additional datasets, restore the relevant
module from the archive and re-register the import here.
"""
from .kaggle_train import KaggleTrain
