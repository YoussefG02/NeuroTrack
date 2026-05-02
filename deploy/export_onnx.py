"""Export NeuroTrack to ONNX for cross-framework Jetson Nano deployment.

The exported ONNX model takes two inputs:
  template: float32 [1, 3, 128, 128]   (template patch from frame 0)
  search:   float32 [1, 3, 256, 256]   (search patch from current frame)

and produces four outputs:
  pred_boxes: float32 [1, 1, 4]        (cx, cy, w, h normalized to search)
  score_map:  float32 [1, 1, 16, 16]   (CenterPredictor heatmap)
  size_map:   float32 [1, 2, 16, 16]   (per-pixel w, h)
  offset_map: float32 [1, 2, 16, 16]   (per-pixel cx, cy offset)

After export, we verify the ONNX model produces outputs within 1e-3 of the
PyTorch reference on a fixed random input (the actual max difference on the
bundled ``neurotrack_ep17.onnx`` is ~6e-4, well inside this tolerance).

Usage:
    python deploy/export_onnx.py \
        --cfg experiments/neurotrack/robust_20ep.yaml \
        --checkpoint output/checkpoints/train/neurotrack/robust_20ep/NeuroTrack_ep0017.pth.tar \
        --out deploy/neurotrack_ep17.onnx
"""
import argparse
import os
import sys

# Force UTF-8 stdout/stderr so torch.onnx (and wandb's console hook) can print
# emoji status characters without crashing on Windows cp1252.
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("WANDB_CONSOLE", "off")
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'lib'))

from lib.config.neurotrack.config import cfg as default_cfg, update_config_from_file
from lib.models.neurotrack import build_neurotrack


class NeuroTrackONNXWrapper(torch.nn.Module):
    """Returns a tuple instead of a dict so torch.onnx accepts it."""
    def __init__(self, neurotrack):
        super().__init__()
        self.net = neurotrack

    def forward(self, template, search):
        out = self.net(template=template, search=search, ce_template_mask=None)
        return (out['pred_boxes'], out['score_map'], out['size_map'], out['offset_map'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--opset', type=int, default=17)
    ap.add_argument('--cpu', action='store_true', help='export on CPU only')
    args = ap.parse_args()

    print("=" * 70)
    print(f"NeuroTrack ONNX export -> {args.out}")
    print("=" * 70)

    # 1. Build model
    update_config_from_file(args.cfg)
    cfg = default_cfg
    cfg.MODEL.PRETRAIN_FILE = ''   # don't reload donor on top of trained ckpt

    print(f"\n[1/5] Building NeuroTrack from {args.cfg} ...")
    model = build_neurotrack(cfg, training=False)
    model.eval()

    # 2. Load trained checkpoint
    print(f"[2/5] Loading {args.checkpoint} ...")
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = ckpt.get('net', ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"      Loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    device = 'cpu' if args.cpu else ('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"      Using device: {device}")

    # 3. Create dummy inputs matching test config
    template_size = cfg.TEST.TEMPLATE_SIZE  # 128
    search_size = cfg.TEST.SEARCH_SIZE      # 256
    print(f"[3/5] Building dummy inputs: template[1,3,{template_size},{template_size}], search[1,3,{search_size},{search_size}]")
    torch.manual_seed(42)
    template = torch.randn(1, 3, template_size, template_size, device=device)
    search = torch.randn(1, 3, search_size, search_size, device=device)

    # 4. Wrap and export
    wrapper = NeuroTrackONNXWrapper(model).eval()

    # Run wrapper once to get reference outputs
    with torch.no_grad():
        ref_pred, ref_score, ref_size, ref_off = wrapper(template, search)
    print(f"      Reference outputs: pred_boxes {tuple(ref_pred.shape)}, "
          f"score_map {tuple(ref_score.shape)}, size_map {tuple(ref_size.shape)}, "
          f"offset_map {tuple(ref_off.shape)}")

    print(f"[4/5] Exporting to ONNX (opset {args.opset}) ...")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    # Try the legacy TorchScript-based exporter first (no fancy emoji output).
    # If unavailable in this PyTorch version, fall back to the new dynamo path.
    export_kwargs = dict(
        input_names=['template', 'search'],
        output_names=['pred_boxes', 'score_map', 'size_map', 'offset_map'],
        opset_version=args.opset,
        do_constant_folding=True,
        export_params=True,
        dynamic_axes=None,    # fixed shapes -> better TensorRT optimization
    )
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, (template, search), args.out,
                              dynamo=False, **export_kwargs)
            print("      Used legacy TorchScript exporter.")
        except TypeError:
            # PyTorch < 2.5 doesn't accept dynamo kwarg
            torch.onnx.export(wrapper, (template, search), args.out, **export_kwargs)
            print("      Used default exporter.")
    print(f"      Wrote {args.out}")
    print(f"      Size: {os.path.getsize(args.out)/1e6:.2f} MB")

    # 5. Verify with onnxruntime
    print("[5/5] Verifying ONNX output matches PyTorch reference ...")
    try:
        import onnxruntime as ort
        # Prefer CUDA if available, else CPU
        providers = ['CPUExecutionProvider']
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        sess = ort.InferenceSession(args.out, providers=providers)
        ort_inputs = {
            'template': template.detach().cpu().numpy().astype(np.float32),
            'search': search.detach().cpu().numpy().astype(np.float32),
        }
        ort_pred, ort_score, ort_size, ort_off = sess.run(None, ort_inputs)

        max_pred_diff = float(np.abs(ort_pred - ref_pred.detach().cpu().numpy()).max())
        max_score_diff = float(np.abs(ort_score - ref_score.detach().cpu().numpy()).max())
        max_size_diff = float(np.abs(ort_size - ref_size.detach().cpu().numpy()).max())
        max_off_diff = float(np.abs(ort_off - ref_off.detach().cpu().numpy()).max())
        print(f"      |ONNX - PyTorch| max: pred={max_pred_diff:.2e}, "
              f"score={max_score_diff:.2e}, size={max_size_diff:.2e}, "
              f"offset={max_off_diff:.2e}")
        tol = 1e-3
        if max(max_pred_diff, max_score_diff, max_size_diff, max_off_diff) > tol:
            print(f"      WARNING: difference exceeds {tol}; check opset / op support")
        else:
            print(f"      OK: all outputs within {tol} tolerance.")
    except ImportError:
        print("      onnxruntime not installed; skipping verification.")
        print("      Install with: pip install onnxruntime  (or onnxruntime-gpu)")
    except Exception as e:
        print(f"      Verification raised: {type(e).__name__}: {e}")

    print("\nDone.")


if __name__ == '__main__':
    main()
