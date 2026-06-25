"""
predictor.py -- NeuroTrack tracker for the MTC-AIC4 Phase 2 evaluation harness.

This is the ONLY file we modify. It implements the three callables that the
fixed ``inference.py`` imports:

    load_model(device="cuda")            -> model            (called ONCE)
    read_init_box(path)                  -> [x, y, w, h]
    run_tracker(model, video, box_path)  -> List[dict]       (one per frame)

Design notes
------------
* All paths are resolved relative to THIS file (``HERE``). No absolute paths.
* The returned "model" is our DeiT-Tiny NeuroTrack tracker instance, which
  carries the network plus the adaptive-Hann + dynamic-template post-processing
  that produced public-LB 0.7414 in Phase 1. The tracker is stateful per
  sequence; ``model.initialize(...)`` resets that state, so a single instance
  is safely reused across every sequence in the dataset.
* The checkpoint is fetched by ``download.py`` (Google Drive) into
  ``checkpoints/model.pth`` before evaluation.
"""

import os
import sys

# Resolve our package + config locations relative to this file so the harness
# can be launched from any working directory without absolute paths.
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cv2
import torch

from download import download_checkpoint

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Training/inference config (shipped under experiments/). Relative to HERE.
CFG_PATH = os.path.join(HERE, "experiments", "neurotrack", "robust_20ep.yaml")

# Google Drive file id for the trained checkpoint, used by download.py only as a
# fallback: the checkpoint is committed at checkpoints/model.pth, so no download
# happens at evaluation time (the file already exists). See README.
CHECKPOINT_FILE_ID = "1wSQ58aNt5zncRxHq1PZAZ6nHFwwkoOUF"

# Champion post-processing configuration (the 0.7414 setup).
POSTPROC = {
    "use_adaptive_hann": True,
    "use_template_update": True,
}


# ---------------------------------------------------------------------------
# 1. Model loading (called once)
# ---------------------------------------------------------------------------

def load_model(device="cuda"):
    """Build the NeuroTrack tracker once, with weights from download.py.

    Returns the tracker instance, which ``run_tracker`` uses for every
    sequence. The tracker's network is created, weight-loaded, moved to GPU,
    and set to eval mode inside its constructor.
    """
    from types import SimpleNamespace
    from lib.config.neurotrack.config import (
        cfg as default_cfg,
        update_config_from_file,
    )
    from lib.test.tracker.neurotrack import neurotrack

    # Fetch weights (no-op if checkpoints/model.pth already exists). The
    # checkpoint dir is resolved relative to THIS file so the harness works
    # regardless of the current working directory.
    checkpoint_path = download_checkpoint(
        file_id=CHECKPOINT_FILE_ID,
        checkpoint_dir=os.path.join(HERE, "checkpoints"),
    )

    update_config_from_file(CFG_PATH)
    cfg = default_cfg
    cfg.MODEL.PRETRAIN_FILE = ""  # no training-time pretrain side effects

    # The tracker reads its crop/search geometry and the post-proc toggles
    # off this lightweight params object.
    params = SimpleNamespace()
    params.cfg = cfg
    params.checkpoint = checkpoint_path
    params.debug = False
    params.save_all_boxes = False
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE
    for key, value in POSTPROC.items():
        setattr(params, key, value)

    tracker = neurotrack(params, dataset_name="kaggle")
    return tracker


# ---------------------------------------------------------------------------
# 2. First-frame bounding box
# ---------------------------------------------------------------------------

def read_init_box(path):
    """Read the first-frame box. Format: ``x,y,w,h`` (comma or whitespace)."""
    with open(path, "r") as f:
        line = f.readline().strip()
    parts = [p for p in line.replace(",", " ").split() if p]
    x, y, w, h = (float(v) for v in parts[:4])
    return [x, y, w, h]


# ---------------------------------------------------------------------------
# 3. Track one sequence
# ---------------------------------------------------------------------------

def _open_capture(video_path):
    """Open a video robustly. Try the default backend, then force FFMPEG.

    Returns an opened cv2.VideoCapture, or a (possibly unopened) capture if all
    attempts fail. Never raises.
    """
    try:
        cap = cv2.VideoCapture(video_path)
        if cap is not None and cap.isOpened():
            return cap
    except Exception:
        pass
    # Fallback: explicitly request the FFMPEG backend (handles some files the
    # default backend refuses).
    try:
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        return cap
    except Exception:
        return cv2.VideoCapture(video_path)


def run_tracker(model, video_path, init_box_path):
    """Run the tracker over one video. Returns one dict per decoded frame.

    Required output format:
        [{"frame_idx": 0, "x": ..., "y": ..., "w": ..., "h": ...}, ...]

    Robustness contract: this function NEVER raises. The fixed inference.py
    calls it without a try/except, so an unhandled exception here would abort
    the entire evaluation run (zero output -> disqualification). On any error we
    return whatever predictions were accumulated so far. Frame decoding uses the
    same cv2 end-of-stream loop as the reference harness, so our per-sequence
    row count matches the evaluator's by construction.
    """
    predictions = []
    cap = None
    target_count = 0
    try:
        init_box = read_init_box(init_box_path)
        cap = _open_capture(video_path)
        # Expected output length is the video's metadata frame count. The
        # organizer confirmed the expected per-sequence row count is the
        # metadata frame count, and our output length must equal it.
        try:
            target_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        except Exception:
            target_count = 0
        frame_idx = 0

        with torch.no_grad():
            while True:
                try:
                    success, frame = cap.read()
                except Exception:
                    break
                if not success or frame is None:
                    break

                # Our tracker expects RGB (matches the training pipeline).
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                if frame_idx == 0:
                    # First frame: initialize from the ground-truth box and emit
                    # it as the frame-0 prediction. initialize() also resets all
                    # per-sequence post-processing state.
                    model.initialize(rgb, {"init_bbox": init_box})
                    pred_box = list(init_box)
                else:
                    out = model.track(rgb)
                    pred_box = list(out["target_bbox"])

                x, y, w, h = pred_box
                predictions.append({
                    "frame_idx": frame_idx,
                    "x": x, "y": y, "w": w, "h": h,
                })
                frame_idx += 1
    except Exception as exc:  # never propagate -- protect the whole run
        print(f"[predictor] WARNING: run_tracker error on {video_path}: {exc}. "
              f"Returning {len(predictions)} frame(s) decoded so far.")
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    # Reconcile output length to the metadata frame count so the row count
    # always matches what the evaluator expects, even if the decoder returns a
    # slightly different number of frames or the video is partially unreadable.
    # This is a no-op for the competition videos (counts already agree); it only
    # acts as a safety net on the hidden set. Pad short with the last box (or
    # the init box if nothing decoded), truncate if long.
    if target_count and target_count > 0:
        if len(predictions) > target_count:
            predictions = predictions[:target_count]
        elif len(predictions) < target_count:
            if predictions:
                fill = {k: predictions[-1][k] for k in ("x", "y", "w", "h")}
            else:
                try:
                    ib = read_init_box(init_box_path)
                except Exception:
                    ib = [0.0, 0.0, 0.0, 0.0]
                fill = {"x": ib[0], "y": ib[1], "w": ib[2], "h": ib[3]}
            for i in range(len(predictions), target_count):
                predictions.append({"frame_idx": i, **fill})

    return predictions
