import os


class EnvironmentSettings:
    """Training-time dataset/workspace paths.

    Inference (the Phase 2 evaluation path) does NOT use this class. It is read
    only by the training pipeline. To keep the submission free of absolute
    paths, every location is derived from a ``NEUROTRACK_DATA_ROOT`` environment
    variable (default: ``./data`` relative to the launch directory). Point that
    variable at your local data root to retrain; leave it unset for inference.
    """

    def __init__(self):
        data_root = os.environ.get("NEUROTRACK_DATA_ROOT", "data")

        def d(*parts):
            return os.path.join(data_root, *parts)

        self.workspace_dir = "output"
        self.tensorboard_dir = os.path.join("output", "tensorboard")
        self.pretrained_networks = "pretrained_models"

        # Kaggle MTC-AIC4 competition dataset (the only data the champion uses).
        self.kaggle_train_dir = d("kaggle_data")

        # Generic / external benchmarks (optional; used only by ablation
        # experiments, never by the champion recipe). All relative to data_root.
        self.got10k_dir = d("got10k")
        self.got10k_val_dir = d("got10k", "val")
        self.lasot_dir = d("lasot")
        self.trackingnet_dir = d("trackingnet")
        self.coco_dir = d("coco")
        self.uav123_dir = d("UAV123")
        self.dtb70_dir = d("DTB70")
        self.uavtrack112_dir = d("V4RFlight112")
        self.uavdt_dir = d("uavdt")
        self.visdrone_dir = d("visdrone")

        # Unused legacy fields kept for interface compatibility.
        self.lasot_lmdb_dir = d("lasot_lmdb")
        self.got10k_lmdb_dir = d("got10k_lmdb")
        self.trackingnet_lmdb_dir = d("trackingnet_lmdb")
        self.coco_lmdb_dir = d("coco_lmdb")
        self.imagenet_dir = d("vid")
        self.imagenet_lmdb_dir = d("vid_lmdb")
        self.imagenetdet_dir = ""
        self.lvis_dir = ""
        self.sbd_dir = ""
        self.ecssd_dir = ""
        self.hkuis_dir = ""
        self.msra10k_dir = ""
        self.davis_dir = ""
        self.youtubevos_dir = ""
