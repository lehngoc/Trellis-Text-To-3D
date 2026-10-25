# Source me in the offline run, after kgpu installed requirements: adds the CUDA-extension wheels
# that build_bundle.sh compiled (they are not on PyPI, so they are not in the requirements lock)
# and points run_trellis.py at the bundled model folders.
#   source scripts/install_offline.sh && python run_trellis.py ...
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
export TRELLIS_MODELS_DIR=$BUNDLE/models
export TRELLIS_MODEL=$BUNDLE/models/TRELLIS-text-xlarge
export TRELLIS_SHARED_MODELS=$BUNDLE/models/shared
export TRELLIS_TEXT_COND_MODEL=$BUNDLE/models/clip-vit-large-patch14
