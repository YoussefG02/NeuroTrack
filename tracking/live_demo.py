"""NeuroTrack Live Demo

Run the trained NeuroTrack model on a webcam feed or a local video file.
Mirrors the postprocessing recipe that produced our 0.7414 public-LB
result (adaptive Hann window + dynamic template update), so the runtime
behaviour matches what is shipped for Phase 2/3 evaluation.

Usage
-----
Webcam (default):
    python tracking/live_demo.py

Video file:
    python tracking/live_demo.py --source path/to/video.mp4

Choose a different checkpoint:
    python tracking/live_demo.py \\
        --checkpoint output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar

Disable post-processing (raw model output, much weaker tracking):
    python tracking/live_demo.py --no-postproc

Controls
--------
- Drag a bounding box with the left mouse button to initialise the target.
- Press 'r' to reset and draw a new box.
- Press 'q' to quit.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'lib'))

from lib.config.neurotrack.config import cfg as default_cfg, update_config_from_file


# ---------------------------------------------------------------- mouse UI

class BBoxSelector:
    """Mouse callback wrapper that captures a click-and-drag bbox."""

    def __init__(self):
        self.drawing = False
        self.start = (-1, -1)
        self.current = (-1, -1)
        self.bbox = None      # final [x, y, w, h] once the user releases

    def __call__(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start = (x, y)
            self.current = (x, y)
            self.bbox = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.current = (x, y)
            x0, y0 = min(self.start[0], x), min(self.start[1], y)
            w, h = abs(x - self.start[0]), abs(y - self.start[1])
            if w > 5 and h > 5:
                self.bbox = [x0, y0, w, h]

    def reset(self):
        self.drawing = False
        self.bbox = None


# ---------------------------------------------------------------- tracker setup

def build_tracker(cfg_path: str, checkpoint_path: str, postproc_on: bool):
    """Construct the inference tracker with the same params as kaggle_submit."""
    update_config_from_file(cfg_path)
    cfg = default_cfg
    cfg.MODEL.PRETRAIN_FILE = ''   # don't reload donor on top of trained ckpt

    params = SimpleNamespace()
    params.cfg = cfg
    params.checkpoint = checkpoint_path
    params.debug = False
    params.save_all_boxes = False
    params.template_factor = cfg.TEST.TEMPLATE_FACTOR
    params.template_size = cfg.TEST.TEMPLATE_SIZE
    params.search_factor = cfg.TEST.SEARCH_FACTOR
    params.search_size = cfg.TEST.SEARCH_SIZE

    # Champion postproc settings: adaptive Hann + dynamic template update.
    # These produced the 0.7414 LB result; matching them here makes the
    # live demo behave like the shipped tracker.
    params.use_adaptive_hann   = postproc_on
    params.use_template_update = postproc_on
    params.use_redetection     = False
    params.use_temporal_smoothing = False

    from lib.test.tracker.neurotrack import neurotrack as Tracker
    return Tracker(params, dataset_name='live_demo')


# ---------------------------------------------------------------- video source

def open_source(source: str):
    """Return a cv2.VideoCapture for either a webcam index or a file path."""
    # Webcam: try index 0 first, then 1..4
    if source == 'webcam' or source == '':
        for idx in range(5):
            cap = cv2.VideoCapture(idx)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return cap, f'webcam[{idx}]'
        raise RuntimeError("No webcam found (tried indices 0..4).")
    # Treat as file path
    if not os.path.isfile(source):
        raise FileNotFoundError(f"Video file not found: {source}")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    return cap, os.path.basename(source)


# ---------------------------------------------------------------- HUD overlay

def draw_hud(frame, *, source_name: str, fps: float, tracking: bool,
             score: float, bbox: list[float] | None):
    """Status bar at the top + tracking box overlay."""
    h, w = frame.shape[:2]

    # Top status bar (semi-transparent)
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 32), (0, 0, 0), -1)
    cv2.addWeighted(bar, 0.6, frame, 0.4, 0, frame)

    status = (f"NeuroTrack  |  src: {source_name}  |  {fps:5.1f} FPS  |  "
              f"{'TRACKING' if tracking else 'IDLE'}")
    if tracking:
        status += f"  |  conf {score:.2f}"
    cv2.putText(frame, status, (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Help line at the bottom
    help_text = ("LMB drag = select target  |  'r' = reset  |  'q' = quit"
                 if not tracking else "'r' = reset  |  'q' = quit")
    cv2.putText(frame, help_text, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)

    # Tracking box
    if tracking and bbox is not None:
        x, y, bw, bh = [int(v) for v in bbox]
        # Color codes confidence: green > yellow > red
        if score >= 0.6:
            color = (0, 200, 0)
        elif score >= 0.3:
            color = (0, 215, 235)
        else:
            color = (0, 0, 220)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
        # Confidence bar above the box
        bar_w = max(40, bw)
        bar_x0, bar_y0 = x, max(0, y - 8)
        cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + 4),
                      (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x0, bar_y0),
                      (bar_x0 + int(bar_w * max(0.0, min(1.0, score))),
                       bar_y0 + 4), color, -1)


# ---------------------------------------------------------------- main loop

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default=os.path.join(
        ROOT, 'experiments/neurotrack/robust_20ep.yaml'))
    ap.add_argument('--checkpoint', default=os.path.join(
        ROOT,
        'output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar'))
    ap.add_argument('--source', default='webcam',
                    help='"webcam" or path to a video file')
    ap.add_argument('--no-postproc', action='store_true',
                    help='disable Hann window + dynamic template update '
                         '(shows the raw model behaviour)')
    args = ap.parse_args()

    print("Loading NeuroTrack ...")
    print(f"  cfg:        {args.cfg}")
    print(f"  checkpoint: {args.checkpoint}")
    print(f"  postproc:   {'OFF (raw)' if args.no_postproc else 'champion (hann + template)'}")
    if not os.path.isfile(args.checkpoint):
        sys.exit(f"ERROR: checkpoint not found: {args.checkpoint}")
    if not os.path.isfile(args.cfg):
        sys.exit(f"ERROR: config not found: {args.cfg}")

    tracker = build_tracker(args.cfg, args.checkpoint,
                            postproc_on=not args.no_postproc)

    cap, source_name = open_source(args.source)
    print(f"Opened source: {source_name}")
    print("Drag a bounding box around the target with the left mouse button.")

    cv2.namedWindow('NeuroTrack Live Demo', cv2.WINDOW_AUTOSIZE)
    selector = BBoxSelector()
    cv2.setMouseCallback('NeuroTrack Live Demo', selector)

    is_webcam = args.source in ('webcam', '')
    tracking = False
    last_score = 0.0
    last_bbox = None
    fps_buffer = deque(maxlen=30)
    last_t = time.perf_counter()

    # State for video-file playback:
    #   - Before tracker is initialised, we HOLD on frame 0 and don't
    #     advance, so the user has time to draw the bbox.
    #   - Once tracking starts, we advance one frame per iteration.
    #   - When the video runs out, we hold on the last frame instead of
    #     exiting, so the user can hit 'r' to restart or 'q' to quit.
    held_frame = None
    end_of_stream = False

    def rewind():
        """Seek back to frame 0 (video files only)."""
        if not is_webcam:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Prime the first frame
    ok, frame = cap.read()
    if not ok:
        print("Cannot read first frame from source.")
        cap.release()
        cv2.destroyAllWindows()
        return
    if is_webcam:
        frame = cv2.flip(frame, 1)
    held_frame = frame.copy()

    while True:
        # --- Decide which frame to display this iteration ---
        if not tracking and not is_webcam:
            # Video file, waiting for user's bbox: hold frame 0
            frame = held_frame.copy()
        elif end_of_stream and not is_webcam:
            # Video file ran out: hold the last frame, allow 'r' to restart
            frame = held_frame.copy()
        else:
            ok, raw = cap.read()
            if not ok:
                # End of video file: enter the "end" state, keep holding
                end_of_stream = True
                frame = held_frame.copy()
            else:
                if is_webcam:
                    raw = cv2.flip(raw, 1)
                frame = raw
                held_frame = raw.copy()

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # --- Initialize tracker on user's bbox selection ---
        if selector.bbox is not None and not tracking:
            init_bbox = selector.bbox
            print(f"Initializing on bbox {init_bbox} ...")
            tracker.initialize(frame_rgb, {'init_bbox': init_bbox})
            tracking = True
            last_bbox = list(init_bbox)
            selector.reset()
            end_of_stream = False
            # For video files, the held frame IS frame 0; we want tracking
            # to advance starting NEXT iteration.

        # --- Track step ---
        if tracking and not end_of_stream:
            out = tracker.track(frame_rgb)
            last_bbox = out['target_bbox']
            last_score = float(getattr(tracker, 'last_score', 0.0))

        # --- FPS smoothing ---
        now = time.perf_counter()
        dt = now - last_t
        last_t = now
        if dt > 0:
            fps_buffer.append(1.0 / dt)
        fps_now = float(np.mean(fps_buffer)) if fps_buffer else 0.0

        # --- Draw drag-rect preview if the user is currently selecting ---
        if selector.drawing:
            x0, y0 = selector.start
            x1, y1 = selector.current
            cv2.rectangle(frame, (x0, y0), (x1, y1), (50, 220, 50), 2)

        draw_hud(frame, source_name=source_name, fps=fps_now,
                 tracking=tracking, score=last_score, bbox=last_bbox)
        if end_of_stream:
            h, _ = frame.shape[:2], None
            cv2.putText(frame, "END OF VIDEO -- 'r' to restart, 'q' to quit",
                        (frame.shape[1] // 2 - 220, frame.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 220), 2,
                        cv2.LINE_AA)
        cv2.imshow('NeuroTrack Live Demo', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:    # q or ESC
            break
        elif key == ord('r'):
            tracking = False
            last_bbox = None
            last_score = 0.0
            selector.reset()
            end_of_stream = False
            rewind()
            ok, frame = cap.read()
            if ok:
                if is_webcam:
                    frame = cv2.flip(frame, 1)
                held_frame = frame.copy()
            print("Reset. Draw a new bounding box.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
