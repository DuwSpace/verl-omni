#!/usr/bin/env bash
set -euo pipefail
setup=$(cd "$(dirname "$0")" && pwd)
export NO_ALBUMENTATIONS_UPDATE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONPATH="/assets/GuidanceNFT/sd35/baselines/diffusion_nft/upstream:${PYTHONPATH:-}"
rewards=/output/pre-rl-env/bin/python
coco=/output/eval-env/bin/python
logging=/output/pre-rl-packages/logging
check_coco() {
    "$coco" -c 'import torch_npu; from tensorboard.compat.proto.graph_pb2 import GraphDef; from importlib.metadata import version; assert version("tensorflow") == "2.20.0"'
}
check_rewards() {
    "$rewards" - <<'PY'
from importlib.metadata import version
import cv2
import torch_npu
from mmcv.ops import nms
from flow_grpo import gen_eval
from pathlib import Path
import mmdet
for name, expected in {"diffusers":"0.33.1","transformers":"4.40.0","mmcv-full":"1.7.2","mmdet":"2.28.2",
                       "wandb":"0.18.7","paddleocr":"2.9.1","paddlepaddle":"2.6.2",
                       "image-reward":"1.5","hpsv2x":"1.2.0"}.items():
    assert version(name) == expected, name
assert (Path(mmdet.__file__).resolve().parents[1] / "configs/mask2former").is_dir()
PY
}
check_logging() {
    PYTHONPATH="$logging:$PYTHONPATH" "$rewards" -c 'import tensorboard; from torch.utils.tensorboard import SummaryWriter; assert tensorboard.__version__=="2.17.1"'
}
if [[ ${1:?} == check ]]; then
    check_coco
    check_rewards
    check_logging
else
    exec 8>/output/.sd35-environment.lock
    flock 8
    if ! check_coco; then
        python3 -m venv --system-site-packages /output/eval-env
        "$coco" -m pip install --no-deps -r "$setup/coco-requirements.txt"
        check_coco
    fi
    if ! check_rewards; then
        bash "$setup/install_rewards.sh"
        check_rewards
    fi
    if ! check_logging; then
        wheel=/output/rl-pickscore-step0500/wheels/tensorboard-2.17.1-py3-none-any.whl
        package=tensorboard==2.17.1
        if [[ -f "$wheel" ]]; then
            echo "253701a224000eeca01eee6f7e978aea7b408f60b91eb0babdb04e78947b773e  $wheel" | sha256sum --check
            package="$wheel"
        fi
        mkdir -p "$logging"
        "$rewards" -m pip install --no-deps --upgrade --target "$logging" "$package"
        check_logging
    fi
fi
echo 'Verified COCO, NPU GenEval, reward package versions and upstream TensorBoard.'
