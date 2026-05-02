#!/bin/bash
# Build a TensorRT engine for NeuroTrack on a Jetson Nano (or any NVIDIA device
# with TensorRT installed). Run this ONCE on the target device after deploy.
# It is NOT a model change — it is hardware-specific compilation of the
# already-frozen ONNX graph.
#
# The script tries FP16 first (most accurate, sufficient for our latency
# budget on most hardware). If you need extreme latency, swap the trtexec
# invocation to --int8 with a calibration cache (see build_tensorrt_int8.sh
# in the same folder for that path).
#
# Usage:
#     bash deploy/build_tensorrt.sh                  # default: FP16 engine
#     bash deploy/build_tensorrt.sh --fp32           # FP32 fallback (slower)
#     bash deploy/build_tensorrt.sh --workspace 4    # 4 GB workspace
#
# Outputs:
#     deploy/neurotrack_ep17_fp16.engine
#
# Requirements on the Jetson:
#     - TensorRT >= 8.5 (ships with JetPack 5+ on Orin, or via JetPack 4.6 on
#       original Nano)
#     - trtexec on PATH (typically at /usr/src/tensorrt/bin/trtexec)
set -euo pipefail

ONNX="${ONNX:-deploy/neurotrack_ep17.onnx}"
PRECISION="fp16"
WORKSPACE_GB=2

while [[ $# -gt 0 ]]; do
    case "$1" in
        --fp32) PRECISION="fp32"; shift ;;
        --fp16) PRECISION="fp16"; shift ;;
        --int8) PRECISION="int8"; shift ;;
        --workspace) WORKSPACE_GB="$2"; shift 2 ;;
        --onnx) ONNX="$2"; shift 2 ;;
        *) echo "unknown arg: $1"; exit 1 ;;
    esac
done

if [[ ! -f "$ONNX" ]]; then
    echo "ERROR: ONNX file not found: $ONNX"
    echo "Run deploy/export_onnx.py on a machine with the trained PyTorch"
    echo "checkpoint to produce it (one-time, can be done on the dev box)."
    exit 1
fi

# Locate trtexec
if command -v trtexec >/dev/null 2>&1; then
    TRTEXEC="trtexec"
elif [[ -x "/usr/src/tensorrt/bin/trtexec" ]]; then
    TRTEXEC="/usr/src/tensorrt/bin/trtexec"
else
    echo "ERROR: trtexec not found. Install TensorRT or add it to PATH."
    exit 1
fi

ENGINE="${ONNX%.onnx}_${PRECISION}.engine"
WORKSPACE_MB=$((WORKSPACE_GB * 1024))

echo "================================================================="
echo "Building TensorRT engine"
echo "  ONNX:       $ONNX"
echo "  Precision:  $PRECISION"
echo "  Workspace:  ${WORKSPACE_GB} GB"
echo "  Output:     $ENGINE"
echo "================================================================="

PRECISION_FLAGS=""
case "$PRECISION" in
    fp16) PRECISION_FLAGS="--fp16" ;;
    int8) PRECISION_FLAGS="--int8 --calib=deploy/calibration_cache.bin"
          if [[ ! -f deploy/calibration_cache.bin ]]; then
              echo "WARN: No INT8 calibration cache. Engine accuracy may degrade."
              echo "      Run deploy/calibrate_int8.py first to produce one."
          fi
          ;;
    fp32) PRECISION_FLAGS="" ;;
esac

# Note: we use fixed shapes (the ONNX export pinned them) so no minShapes /
# optShapes / maxShapes flags are needed. trtexec auto-detects.
$TRTEXEC \
    --onnx="$ONNX" \
    --saveEngine="$ENGINE" \
    --memPoolSize="workspace:${WORKSPACE_MB}" \
    --warmUp=200 \
    --duration=10 \
    --avgRuns=100 \
    $PRECISION_FLAGS \
    --verbose 2>&1 | tail -80

if [[ -f "$ENGINE" ]]; then
    SIZE_MB=$(du -m "$ENGINE" | cut -f1)
    echo ""
    echo "================================================================="
    echo "SUCCESS: built $ENGINE (${SIZE_MB} MB)"
    echo ""
    echo "trtexec also reported a latency benchmark above. To run our own:"
    echo "    python deploy/benchmark_latency.py --engine $ENGINE"
    echo "================================================================="
else
    echo "ERROR: engine file was not created. See trtexec output above."
    exit 1
fi
