#!/bin/bash
# Run: bash scripts/build_fd_data.sh   (any working directory)
# Data-kernel wrapper (internet ON, CPU is enough): prepare_gt.py (GT renders + DINOv2 cache), then builds the
# diffoctreerast wheel (radiance-field renderer) into $OUT/wheels. A wheel build failure is logged, never fatal.
# Env passes through to prepare_gt.py (GT_SHARDS, GT_MAX_OBJ, GT_SUBSET, ...). Log: $OUT/prepare_gt.log (install_offline_fd.sh marker).
set -u
OUT=${OUTPUT_DIR:-/kaggle/working}
mkdir -p "$OUT/wheels"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"  # repo root (this script lives in scripts/)
python -u "$ROOT/prepare_gt.py"; RC=$?
(
  exec >> "$OUT/prepare_gt.log" 2>&1
  echo; echo "===== diffoctreerast wheel ====="
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; export PATH=$CUDA_HOME/bin:$PATH
  if nvcc --list-gpu-arch 2>/dev/null | grep -q compute_120; then export TORCH_CUDA_ARCH_LIST="7.5;12.0"
  else export TORCH_CUDA_ARCH_LIST="7.5;9.0+PTX"; fi
  export MAX_JOBS=${MAX_JOBS:-8}
  nvcc --version | tail -1; echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
  mkdir -p /tmp/build && cd /tmp/build && rm -rf diffoctreerast \
    && git clone -q --depth 1 --recursive https://github.com/JeffreyXiang/diffoctreerast.git \
    && pip wheel --no-build-isolation --no-deps -w "$OUT/wheels" ./diffoctreerast 2>&1 | tail -5
  ls -la "$OUT/wheels"
  pip install -q --no-index --no-deps --find-links "$OUT/wheels" diffoctreerast \
    && python -c "import diffoctreerast; print('DIFFOCTREERAST IMPORT OK', diffoctreerast.__file__)" \
    || echo "DIFFOCTREERAST BUILD/IMPORT FAILED (non-fatal)"
) || echo "diffoctreerast step failed (non-fatal)" >> "$OUT/prepare_gt.log"
exit $RC
