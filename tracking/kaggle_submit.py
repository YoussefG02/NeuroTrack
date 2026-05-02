"""
Produce a Kaggle MTC-AIC4 submission CSV by running NeuroTrack on every
public_lb sequence and writing one predicted bbox per frame.

CSV format (matches metadata/sample_submission.csv):

    id,x,y,w,h
    <dataset>/<seq_name>_<frame_idx>,x,y,w,h
    ...

- frame_idx is 0-indexed
- frame 0 is the provided ground-truth init bbox (verbatim from annotation.txt)
- frames 1..N-1 are NeuroTrack predictions

Usage:

    python tracking/kaggle_submit.py \
        --cfg experiments/neurotrack/robust.yaml \
        --checkpoint output/checkpoints/train/neurotrack/robust/NeuroTrack_ep0010.pth.tar \
        --kaggle_root D:/ICMTC/kaggle_data \
        --out submission.csv

If ``--from_frames`` is set (default), reads pre-extracted JPGs from
``<kaggle_root>/<dataset>/<seq_name>/img/000001.jpg``. Otherwise decodes
the .mp4 on the fly (slower but no disk footprint).
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'lib'))

from lib.config.neurotrack.config import cfg as default_cfg, update_config_from_file


def load_tracker(cfg_path: str, checkpoint_path: str, postproc: dict | None = None):
    """Load NeuroTrack from a config + checkpoint, return an inference tracker.
    ``postproc`` is an optional dict of per-feature toggles applied to params:
    e.g. ``{'use_adaptive_hann': True, 'use_template_update': True}``.
    """
    update_config_from_file(cfg_path)
    cfg = default_cfg
    # During inference we don't want any pretrain-file side-effects.
    cfg.MODEL.PRETRAIN_FILE = ''

    # Build a Params shim the tracker expects
    from types import SimpleNamespace
    params = SimpleNamespace()
    params.cfg = cfg
    params.checkpoint = checkpoint_path
    params.debug = False
    params.save_all_boxes = False
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE
    if postproc:
        for k, v in postproc.items():
            setattr(params, k, v)

    from lib.test.tracker.neurotrack import neurotrack
    tracker = neurotrack(params, dataset_name='kaggle')
    return tracker


def read_init_bbox(anno_path: str) -> list[float]:
    with open(anno_path) as f:
        line = f.readline().strip()
    # Kaggle annotations are comma-separated x,y,w,h (first line = init)
    parts = [p for p in line.replace(',', ' ').split() if p]
    return [float(p) for p in parts[:4]]


def iter_frames_from_jpg(img_dir: str, n_frames: int):
    for i in range(1, n_frames + 1):
        path = os.path.join(img_dir, f"{i:06d}.jpg")
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"Missing frame: {path}")
        yield cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def iter_frames_from_video(video_path: str, n_frames: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    for _ in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()


def track_sequence(tracker, frames_iter, init_bbox):
    """Run tracker over the sequence. Returns list of [x,y,w,h] for every
    frame (including frame 0 == init_bbox)."""
    predictions = []
    first = next(frames_iter)
    tracker.initialize(first, {'init_bbox': init_bbox})
    predictions.append(list(init_bbox))
    for frame in frames_iter:
        out = tracker.track(frame)
        predictions.append(list(out['target_bbox']))
    return predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--kaggle_root', default='D:/ICMTC/kaggle_data')
    ap.add_argument('--out', default='submission.csv')
    ap.add_argument('--from_frames', action='store_true', default=True,
                    help='Read pre-extracted JPGs (default). --no-from_frames to use .mp4 directly')
    ap.add_argument('--no-from_frames', dest='from_frames', action='store_false')
    # Post-processing toggles (default False, matching the clean baseline)
    ap.add_argument('--use_adaptive_hann', action='store_true', default=False)
    ap.add_argument('--use_temporal_smoothing', action='store_true', default=False)
    ap.add_argument('--use_redetection', action='store_true', default=False)
    ap.add_argument('--use_template_update', action='store_true', default=False)
    # Tunable postproc hyperparameters (overrides tracker defaults when set)
    ap.add_argument('--hann_multiplier', type=float, default=None)
    ap.add_argument('--template_update_threshold', type=float, default=None)
    ap.add_argument('--template_update_interval', type=int, default=None)
    args = ap.parse_args()

    postproc = dict(
        use_adaptive_hann=args.use_adaptive_hann,
        use_temporal_smoothing=args.use_temporal_smoothing,
        use_redetection=args.use_redetection,
        use_template_update=args.use_template_update,
    )
    if args.hann_multiplier is not None:
        postproc['hann_multiplier'] = args.hann_multiplier
    if args.template_update_threshold is not None:
        postproc['template_update_threshold'] = args.template_update_threshold
    if args.template_update_interval is not None:
        postproc['template_update_interval'] = args.template_update_interval
    on = [k for k, v in postproc.items() if v]
    if on:
        print(f"Post-processing enabled: {on}")

    manifest_path = os.path.join(args.kaggle_root, 'metadata', 'contestant_manifest.json')
    with open(manifest_path) as f:
        manifest = json.load(f)

    public_lb = manifest['public_lb']
    print(f"Submitting predictions for {len(public_lb)} public_lb sequences")

    tracker = load_tracker(args.cfg, args.checkpoint, postproc=postproc)

    rows: list[tuple[str, float, float, float, float]] = []
    t0 = time.time()
    for idx, seq_key in enumerate(sorted(public_lb.keys()), start=1):
        info = public_lb[seq_key]
        seq_dir = os.path.join(args.kaggle_root, info['dataset'], info['seq_name'])
        anno_path = os.path.join(seq_dir, 'annotation.txt')
        init_bbox = read_init_bbox(anno_path)

        if args.from_frames:
            img_dir = os.path.join(seq_dir, 'img')
            frames_iter = iter_frames_from_jpg(img_dir, info['n_frames'])
        else:
            video_path = os.path.join(args.kaggle_root, info['video_path'])
            frames_iter = iter_frames_from_video(video_path, info['n_frames'])

        preds = track_sequence(tracker, frames_iter, init_bbox)
        assert len(preds) == info['n_frames'], (seq_key, len(preds), info['n_frames'])

        # Row id: <dataset>/<seq_name>_<frame_idx>
        for f_idx, bb in enumerate(preds):
            rows.append((f"{info['dataset']}/{info['seq_name']}_{f_idx}", *bb))

        elapsed = time.time() - t0
        print(f"[{idx:3d}/{len(public_lb)}] {seq_key}: {info['n_frames']} frames "
              f"(elapsed {elapsed:.1f}s, {len(rows)/elapsed:.0f} frames/s)", flush=True)

    # Write CSV
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'x', 'y', 'w', 'h'])
        for row in rows:
            w.writerow(row)

    print(f"\nWrote {len(rows)} rows to {args.out}")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")


if __name__ == '__main__':
    main()
