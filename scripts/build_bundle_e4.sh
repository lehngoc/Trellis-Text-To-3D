#!/bin/bash
# Online prep (internet ON, GPU not needed): compiles TRELLIS's CUDA extensions into $BUNDLE_DIR/wheels
# and downloads TRELLIS-text base/large/xlarge + shared decoders + CLIP into $BUNDLE_DIR/models.
# On Kaggle this runs in the setup kernel; the offline run installs the bundle with scripts/install_offline.sh.
set -uo pipefail
W=${BUNDLE_DIR:-/kaggle/working}
WH=$W/wheels
LOG=$W/build_bundle.log
mkdir -p "$WH" /tmp/build
exec > >(tee -a "$LOG") 2>&1
step() { echo; echo "===== $* ====="; }

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH=$CUDA_HOME/bin:$PATH
# T4 = sm_75, RTX PRO 6000 = sm_120. Without nvcc support for sm_120, ship PTX that the driver JIT-compiles.
if nvcc --list-gpu-arch 2>/dev/null | grep -q compute_120; then
  export TORCH_CUDA_ARCH_LIST="7.5;12.0"
else
  export TORCH_CUDA_ARCH_LIST="7.5;9.0+PTX"
fi
export MAX_JOBS=${MAX_JOBS:-8}
nvcc --version | tail -1; echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

step "utils3d (pinned commit used by TRELLIS)"
pip wheel -q --no-deps -w "$WH" "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

step "nvdiffrast"
cd /tmp/build
git clone -q --depth 1 https://github.com/NVlabs/nvdiffrast.git
pip wheel --no-build-isolation --no-deps -w "$WH" ./nvdiffrast 2>&1 | tail -3

step "diff-gaussian-rasterization (mip-splatting)"
git clone -q --depth 1 --recursive https://github.com/autonomousvision/mip-splatting.git
DGR=mip-splatting/submodules/diff-gaussian-rasterization
[ -f $DGR/third_party/glm/glm/glm.hpp ] || { rm -rf $DGR/third_party/glm; git clone -q --depth 1 https://github.com/g-truc/glm.git $DGR/third_party/glm; }
grep -q "<cstdint>" $DGR/cuda_rasterizer/rasterizer_impl.h || sed -i '1i #include <cstdint>' $DGR/cuda_rasterizer/rasterizer_impl.h
pip wheel --no-build-isolation --no-deps -w "$WH" ./$DGR 2>&1 | tail -3

step "install check of the built wheels"
ls -la "$WH" | grep -iE "utils3d|nvdiffrast|diff_gaussian"
pip install -q --no-index --no-deps --find-links "$WH" utils3d nvdiffrast diff_gaussian_rasterization \
  && python -c "import utils3d, nvdiffrast.torch, diff_gaussian_rasterization; print('EXT IMPORT OK')"

step "model weights"
# Plain files (local_dir), not the HF cache: Kaggle drops symlinks when it saves kernel output.
M=$W/models
python - <<PY
from huggingface_hub import snapshot_download as s
s("JeffreyXiang/TRELLIS-image-large", local_dir="$M/TRELLIS-image-large",
  allow_patterns=["pipeline.json", "ckpts/ss_dec_*", "ckpts/ss_flow_*", "ckpts/slat_dec_*", "ckpts/slat_flow_*"])
s("openai/clip-vit-large-patch14", local_dir="$M/clip-vit-large-patch14",
  allow_patterns=["*.json", "*.txt", "model.safetensors"])
s("stabilityai/stable-diffusion-xl-base-1.0", local_dir="$M/sdxl-base-1.0",
  allow_patterns=["model_index.json", "scheduler/*", "tokenizer*/*", "*/config.json", "*.fp16.safetensors"],
  ignore_patterns=["vae_1_0/*", "*decoder*", "*encoder*/*.onnx*"])
PY
rm -rf "$M"/*/.cache

step "DINOv2 (torch.hub) for TRELLIS-image conditioning"
export TORCH_HOME=$W/torch
python -c "import torch; m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg', pretrained=True); print('dinov2 OK', sum(p.numel() for p in m.parameters()))"

step "u2net for rembg (background removal)"
mkdir -p "$W/u2net"
curl -sSL -o "$W/u2net/u2net.onnx" https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx
find "$W" -type l | head -3
du -sh "$M"/* "$W/torch" "$W/u2net" "$WH"
echo "BUILD_BUNDLE OK"
