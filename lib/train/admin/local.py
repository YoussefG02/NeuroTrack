class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = 'D:/ICMTC/SGLATrack'
        self.tensorboard_dir = 'D:/ICMTC/SGLATrack/tensorboard'
        self.pretrained_networks = 'D:/ICMTC/SGLATrack/pretrained_networks'
        self.lasot_dir = 'D:/ICMTC/SGLATrack/data/lasot'
        self.got10k_dir = 'D:/ICMTC/SGLATrack/data/got10k/train'
        self.got10k_val_dir = 'D:/ICMTC/SGLATrack/data/got10k/val'
        self.lasot_lmdb_dir = 'D:/ICMTC/SGLATrack/data/lasot_lmdb'
        self.got10k_lmdb_dir = 'D:/ICMTC/SGLATrack/data/got10k_lmdb'
        self.trackingnet_dir = 'D:/ICMTC/SGLATrack/data/trackingnet'
        self.trackingnet_lmdb_dir = 'D:/ICMTC/SGLATrack/data/trackingnet_lmdb'
        self.coco_dir = 'D:/ICMTC/SGLATrack/data/coco'
        self.coco_lmdb_dir = 'D:/ICMTC/SGLATrack/data/coco_lmdb'
        self.lvis_dir = ''
        self.sbd_dir = ''
        self.imagenet_dir = 'D:/ICMTC/SGLATrack/data/vid'
        self.imagenet_lmdb_dir = 'D:/ICMTC/SGLATrack/data/vid_lmdb'
        self.imagenetdet_dir = ''
        self.ecssd_dir = ''
        self.hkuis_dir = ''
        self.msra10k_dir = ''
        self.davis_dir = ''
        self.youtubevos_dir = ''
        # UAV competition datasets (external public benchmarks — optional)
        self.uav123_dir = 'D:/ICMTC/SGLATrack/data/UAV123'
        self.dtb70_dir = 'D:/ICMTC/SGLATrack/data/DTB70'
        self.uavtrack112_dir = 'D:/ICMTC/SGLATrack/data/V4RFlight112'
        # Kaggle MTC-AIC4 competition dataset (train split only)
        self.kaggle_train_dir = 'D:/ICMTC/kaggle_data'
        # UAVDT-S external dataset (50 SOT sequences, not in Kaggle's sources)
        self.uavdt_dir = 'D:/ICMTC/uavdt'
        # VisDrone-SOT external dataset (86 SOT sequences, not in Kaggle's sources)
        self.visdrone_dir = 'D:/ICMTC/datasets/visdrone'
        # GOT-10k generic tracker pretraining dataset (~9,335 sequences)
        self.got10k_dir = 'D:/ICMTC/datasets/got10k'
