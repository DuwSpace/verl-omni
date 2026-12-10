#!/usr/bin/env bash
set -euo pipefail
root=${OUTPUT_DIR:-/output}
base=${MODEL_PATH:-/model}
updates=${DMD_UPDATES:-500}
sampling=${DMD_SAMPLING_STEPS:-4}
devices=${DMD_WORLD_SIZE:-4}
run="$root/dmd/sd35-${sampling}step-${updates}updates"
mkdir -p "$run"
exec 8>"$run/lock"
flock -n 8
if [[ ! -s "$root/dmd/data/empty-prompt.safetensors" ]]; then
    mkdir -p "$root/dmd/data"
    (
        flock -x 9
        if [[ ! -s "$root/dmd/data/empty-prompt.safetensors" ]]; then
            python3 -m verl_omni.pipelines.sd35_dmd.conditions "$base" "$root/dmd/data/empty-prompt.safetensors"
        fi
    ) 9>"$root/dmd/data/prepare.lock"
fi
if [[ ! -s "$run/model/provenance.json" ]]; then
    torchrun --standalone --nproc-per-node="$devices" -m verl_omni.pipelines.sd35_dmd.train \
        --initial "$root/cfg-distillation/results/student-step0500" --base "$base" \
        --empty "$root/dmd/data/empty-prompt.safetensors" --trajectories "$root/cfg-distillation/data/trajectories/train" \
        --updates "$updates" --inference-steps "$sampling" --output "$run" 2>&1 | tee -a "$run/train.log"
fi
if [[ ${DMD_DISTILL_ONLY:-0} == 1 ]]; then exit 0; fi
export DMD_MODEL_PATH="$run/model"
placement=$(seq -s, 0 "$((devices-1))")
exec bash examples/sd35/run.sh rl pickscore --model dmd --variant "dmd-${sampling}step-${updates}updates-cfg1-lora32" \
    actor_rollout_ref.rollout.pipeline.num_inference_steps="$sampling" \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps="$sampling" \
    trainer.n_gpus_per_node="$devices" reward.num_workers="$devices" \
    "++reward.models.pickscore.placement.devices=[$placement]" trainer.total_training_steps=50 trainer.test_freq=10
