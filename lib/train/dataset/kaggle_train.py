"""
Kaggle MTC-AIC4 dataset loader (train split only).

Layout expected (produced by tracking/extract_kaggle_frames.py):

    <root>/metadata/contestant_manifest.json
    <root>/<dataset>/<seq_name>/<seq_name>.mp4     (source videos, not read here)
    <root>/<dataset>/<seq_name>/annotation.txt     (one x,y,w,h per frame)
    <root>/<dataset>/<seq_name>/img/000001.jpg     (extracted frames, 1-indexed)
    <root>/<dataset>/<seq_name>/img/000002.jpg
    ...

Only the ``train`` split from the manifest is exposed — public_lb and hidden
are never accessible from this class, guaranteeing we respect Kaggle's split
boundaries during training.
"""
import json
import os
from collections import OrderedDict

import numpy as np
import torch

from .base_video_dataset import BaseVideoDataset
from lib.train.data import jpeg4py_loader_w_failsafe
from lib.train.admin import env_settings


class KaggleTrain(BaseVideoDataset):
    def __init__(self, root=None, image_loader=jpeg4py_loader_w_failsafe,
                 split='train', data_fraction=None):
        root = env_settings().kaggle_train_dir if root is None else root
        super().__init__('KaggleTrain', root, image_loader)

        self.manifest_path = os.path.join(root, 'metadata', 'contestant_manifest.json')
        with open(self.manifest_path) as f:
            manifest = json.load(f)

        if 'train' not in manifest:
            raise RuntimeError(f"Expected 'train' key in {self.manifest_path}")

        # Optional train/val split within Kaggle's train pool. By default use
        # all 255 sequences for training. If split='val', return the last 10%
        # so a validation loader can sample from them — but note these ARE
        # still Kaggle train sequences, never public_lb or hidden.
        seq_keys = sorted(manifest['train'].keys())
        if split == 'val':
            seq_keys = seq_keys[-max(1, len(seq_keys) // 10):]
        elif split == 'train':
            pass  # use all
        else:
            raise ValueError(f"Unknown split: {split}")

        self.sequence_info_list = []
        skipped_missing = []
        for k in seq_keys:
            info = manifest['train'][k]
            seq_dir = os.path.join(root, info['dataset'], info['seq_name'])
            img_dir = os.path.join(seq_dir, 'img')
            # Silently skip sequences whose frames weren't extracted — typically
            # due to a corrupt source video in the competition archive. We don't
            # want training to crash mid-run on a missing file.
            if not os.path.isdir(img_dir):
                skipped_missing.append(k)
                continue
            extracted = len([n for n in os.listdir(img_dir) if n.endswith('.jpg')])
            if extracted < info['n_frames']:
                skipped_missing.append(f"{k} ({extracted}/{info['n_frames']})")
                continue
            self.sequence_info_list.append({
                'name': f"kaggle_{info['dataset']}_{info['seq_name']}",
                'seq_name': info['seq_name'],
                'dataset': info['dataset'],
                'seq_dir': seq_dir,
                'img_dir': img_dir,
                'anno_path': os.path.join(seq_dir, 'annotation.txt'),
                'n_frames': info['n_frames'],
                'native_fps': info.get('native_fps', 30),
            })
        if skipped_missing:
            print(f"[KaggleTrain] Skipped {len(skipped_missing)} sequence(s) with "
                  f"missing/incomplete frames: {skipped_missing[:5]}"
                  + ('...' if len(skipped_missing) > 5 else ''))

        if data_fraction is not None:
            import random
            n = int(len(self.sequence_info_list) * data_fraction)
            self.sequence_info_list = random.sample(self.sequence_info_list, n)

        self.sequence_list = [s['name'] for s in self.sequence_info_list]

    # --- BaseVideoDataset API --------------------------------------------

    def get_name(self):
        return 'kaggle_train'

    def has_class_info(self):
        return False

    def has_occlusion_info(self):
        return True  # annotations mark target loss with 0,0,0,0

    def get_num_sequences(self):
        return len(self.sequence_info_list)

    def get_num_classes(self):
        return 0

    def get_sequences_in_class(self, class_name):
        return []

    def get_sequence_info(self, seq_id):
        info = self.sequence_info_list[seq_id]
        bbox = self._read_bb_anno(info['anno_path'])
        # (x, y, w, h); 0,0,0,0 means target not visible
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid.clone().byte()
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    @staticmethod
    def _read_bb_anno(anno_path):
        # Kaggle annotation files have irregular formatting — most sequences
        # use a consistent comma-delimited ``x,y,w,h`` per line, but at least
        # one file (dataset3/group4_1) mixes comma-delimited visible rows
        # with space-delimited ``0 0 0 0`` invisible rows. Parse line-by-line
        # to tolerate both.
        import re
        rows = []
        with open(anno_path) as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                parts = [p for p in re.split(r'[,\s]+', ln) if p]
                if len(parts) < 4:
                    # malformed; treat as not-visible
                    rows.append([0.0, 0.0, 0.0, 0.0])
                else:
                    rows.append([float(p) for p in parts[:4]])
        gt = np.asarray(rows, dtype=np.float32)
        if gt.ndim == 1:
            gt = gt[None, :]
        return torch.tensor(gt)

    def _get_frame(self, seq_info, frame_id):
        # frame_id is 0-indexed in BaseVideoDataset convention; JPGs are
        # 1-indexed on disk (000001.jpg).
        frame_num = frame_id + 1
        frame_path = os.path.join(seq_info['img_dir'], f"{frame_num:06d}.jpg")
        return self.image_loader(frame_path)

    def get_class_name(self, seq_id):
        return ''

    def get_frames(self, seq_id, frame_ids, anno=None):
        info = self.sequence_info_list[seq_id]

        frame_list = [self._get_frame(info, f_id) for f_id in frame_ids]

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[f_id, ...].clone() for f_id in frame_ids]

        object_meta = OrderedDict({
            'object_class_name': None,
            'motion_class': None,
            'major_class': None,
            'root_class': None,
            'motion_adverb': None,
        })

        return frame_list, anno_frames, object_meta
