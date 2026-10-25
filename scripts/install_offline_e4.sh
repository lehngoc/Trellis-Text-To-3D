# Source me in the offline E4 run, after kgpu installed requirements: adds the CUDA-extension wheels and points
# run_experiment.py --via-image at the bundled TRELLIS-image, SDXL, DINOv2 (torch.hub) and u2net (rembg).
#   source scripts/install_offline_e4.sh && python run_experiment.py --via-image ...
BUNDLE=
for d in /kaggle/input/notebooks/*/* /kaggle/input/*; do  # globs follow symlinked mounts, find -type d does not
  [ -f "$d/build_bundle.log" ] && [ -d "$d/wheels" ] && { BUNDLE=$d; break; }
done
if [ -z "$BUNDLE" ]; then
  echo "bundle with wheels/ not found under /kaggle/input"; ls -la /kaggle/input/notebooks/*/ 2>&1 | head -30; return 1
fi
echo "bundle: $BUNDLE"
pip install -q --no-index --no-deps --find-links "$BUNDLE/wheels" utils3d nvdiffrast diff_gaussian_rasterization
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRELLIS_IMAGE_MODEL=$BUNDLE/models/TRELLIS-image-large
export TRELLIS_SDXL=$BUNDLE/models/sdxl-base-1.0
export TRELLIS_TEXT_COND_MODEL=$BUNDLE/models/clip-vit-large-patch14
# torch.hub wants a writable hub dir; the kernel input is read-only
cp -r "$BUNDLE/torch" /tmp/torch && export TORCH_HOME=/tmp/torch
export U2NET_HOME=$BUNDLE/u2net
