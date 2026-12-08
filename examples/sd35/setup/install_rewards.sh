#!/usr/bin/env bash
set -euo pipefail
envdir=/output/pre-rl-env
python3 -m venv --system-site-packages "$envdir"
export PATH="$envdir/bin:$PATH"
export PIP_CACHE_DIR=/output/cache/pip
setup=$(cd "$(dirname "$0")" && pwd)
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.huaweicloud.com/repository/pypi/simple}
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_DEFAULT_TIMEOUT=35
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
packages=/output/pre-rl-packages
mkdir -p "$packages"
python -m pip install --no-deps -r "$setup/rewards-requirements.txt"
python -m pip install --no-deps --no-build-isolation fairscale==0.4.13
for pair in 'hpsv2x|https://files.pythonhosted.org/packages/4e/87/7ff2e74350a04827802239e2146c38a27067ffcd8f73399131fa2fb5466e/hpsv2x-1.2.0.tar.gz|66220d040a34183e6cb53b22023a034278126f052506e54a9d89608d9e766f39' 'image_reward|https://files.pythonhosted.org/packages/ea/df/b2e66a6f93494ac43d2cfb77475e0321e062b765ec35a368a07decf22a1d/image_reward-1.5-py3-none-any.whl|b4917a680c3caa68a1ce3847cebab3ae6d5b4c409d7f8804f537b9d42662cf12'; do
    IFS='|' read -r name url sha <<< "$pair"
    dest="$packages/${url##*/}"
    if ! test -f "$dest"; then curl --retry 3 --connect-timeout 10 -fsSL "$url" -o "$dest.part"; mv "$dest.part" "$dest"; fi
    echo "$sha  $dest" | sha256sum --check
done
mkdir -p "$packages/patched"
python /assets/GuidanceNFT/sd35/baselines/diffusion_nft/scripts/rewrite_imagereward_wheel.py "$packages/image_reward-1.5-py3-none-any.whl" "$packages/patched/image_reward-1.5-py3-none-any.whl"
python -m pip install --no-deps --no-build-isolation "$packages/patched/image_reward-1.5-py3-none-any.whl" "$packages/hpsv2x-1.2.0.tar.gz"

# Each archive is verified against the same lock when fetched and when unpacked.
python "$setup/unpack_rewards.py" "${SD35_REWARD_SOURCES:-/sources}" "$packages/sources"
cd "$packages/sources"
export MMCV_WITH_OPS=1 FORCE_NPU=1 MAX_JOBS=${MAX_JOBS:-6}
python -m pip install --no-deps --no-build-isolation ./CLIP-d* ./open_clip-* ./CLIP_benchmark-*
python -m pip install --no-deps --no-build-isolation -e ./mmdetection-*
python -m pip install --no-deps --no-build-isolation ./mmcv-*
# OpenCV wheels share a module path. Use the headless native extension on the training image.
python -m pip install --no-deps --force-reinstall opencv-contrib-python-headless==4.11.0.86
