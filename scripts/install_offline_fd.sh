# Source me in the offline FD run (after kgpu installed requirements): install_offline.sh (CUDA-extension wheels, model paths)
# + the GT bundle from the `trellis-fd-data` kernel (prepare_gt.py output: gt_views/, gt_cams.json, torch/ with DINOv2).
#   source scripts/install_offline_fd.sh && bash scripts/run_fd.sh
source "$(dirname "${BASH_SOURCE[0]:-$0}")/install_offline.sh" || return 1
GT_DIR=
for d in /kaggle/input/notebooks/*/* /kaggle/input/*; do  # globs follow symlinked mounts, find -type d does not
  [ -f "$d/prepare_gt.log" ] && [ -f "$d/gt_cams.json" ] && { GT_DIR=$d; break; }
done
if [ -z "$GT_DIR" ]; then
  echo "GT bundle (prepare_gt.log + gt_cams.json) not found under /kaggle/input"; ls -la /kaggle/input/notebooks/*/ 2>&1 | head -30; return 1
fi
echo "GT bundle: $GT_DIR ($(ls "$GT_DIR/gt_views" | wc -l) views, $(python -c "import json,sys;print(len(json.load(open('$GT_DIR/gt_cams.json'))))") objects)"
export GT_DIR
# radiance-field renderer wheel built by build_fd_data.sh (non-fatal if absent)
if ls "$GT_DIR"/wheels/diffoctreerast*.whl >/dev/null 2>&1; then
  pip install -q --no-index --no-deps --find-links "$GT_DIR/wheels" diffoctreerast && python -c "import diffoctreerast; print('diffoctreerast OK')" || echo "WARNING: diffoctreerast install failed"
else echo "WARNING: no diffoctreerast wheel in $GT_DIR/wheels"; fi
# torch.hub wants a writable hub dir; the kernel input is read-only
rm -rf /tmp/torch && cp -r "$GT_DIR/torch" /tmp/torch && export TORCH_HOME=/tmp/torch
