#!/usr/bin/env bash
set -euo pipefail
root=${OUTPUT_DIR:-/output}
base=${MODEL_PATH:-/model}
assets=${ASSET_DIR:-/assets}
cold=${DMD2_DISTILL_STEPS:-200}
joint=${DMD2_JOINT_STEPS:-1000}
devices=${DMD2_WORLD_SIZE:-8}
run="$root/dmd2/pickscore/sd35-4step-distill$cold-joint$joint-${devices}npu"
loss=${JOINT_LOSS:-diffusion_nft}
if [[ $loss == diffusion_nft ]]; then run="$run-nft"; fi
mkdir -p "$run"
exec 8>"$run/lock"
flock -n 8
if [[ ! -s "$run/empty.safetensors" ]]; then
    python3 -m verl_omni.pipelines.sd35_dmdr.conditions "$base" "$run/empty.safetensors"
fi
if [[ -s "$run/model/provenance.json" ]]; then exit 0; fi
torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node="$devices" -m verl_omni.pipelines.sd35_dmd2.train \
    --initial "$root/cfg-distillation/results/student-step0500" --base "$base" \
    --reward "$assets/pickscore" --processor "$assets/pick-processor" --empty "$run/empty.safetensors" \
    --trajectories "$root/cfg-distillation/data/trajectories/train" --output "$run" \
    --coco "$assets/coco2017" --distill-steps "$cold" --critic-steps "${DMD2_CRITIC_STEPS:-10}" --gan-weight "${DMD2_GAN_WEIGHT:-0.01}" --joint-steps "$joint" --joint-loss "$loss" --reward-weight "${DMD2_REWARD_WEIGHT:-1.0}" 2>&1 | tee -a "$run/train.log"
