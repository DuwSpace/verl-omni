#!/usr/bin/env bash
set -euo pipefail
root=${OUTPUT_DIR:-/output}
base=${MODEL_PATH:-/model}
assets=${ASSET_DIR:-/assets}
cold=${DMDR_COLD_STEPS:-500}
joint=${DMDR_JOINT_STEPS:-50}
devices=${DMDR_WORLD_SIZE:-8}
run="$root/dmdr/pickscore/sd35-4step-cold$cold-joint$joint"
if [[ $devices != 4 ]]; then run="$run-${devices}npu"; fi
loss=${JOINT_LOSS:-diffusion_nft}
if [[ $loss == diffusion_nft ]]; then run="$run-nft"; fi
mkdir -p "$run"
exec 8>"$run/lock"
flock -n 8
if [[ ! -s "$run/empty.safetensors" ]]; then
    python3 -m verl_omni.pipelines.sd35_dmdr.conditions "$base" "$run/empty.safetensors"
fi
if [[ -s "$run/model/provenance.json" ]]; then exit 0; fi
torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29500 --nproc-per-node="$devices" -m verl_omni.pipelines.sd35_dmdr.train \
    --initial "$root/cfg-distillation/results/student-step0500" --base "$base" \
    --reward "$assets/pickscore" --processor "$assets/pick-processor" --empty "$run/empty.safetensors" \
    --trajectories "$root/cfg-distillation/data/trajectories/train" --output "$run" \
    --cold-steps "$cold" --joint-steps "$joint" --joint-loss "$loss" --reward-weight "${DMDR_REWARD_WEIGHT:-1.0}" 2>&1 | tee -a "$run/train.log"
