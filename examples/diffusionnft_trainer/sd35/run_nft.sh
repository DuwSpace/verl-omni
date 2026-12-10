#!/usr/bin/env bash
set -euo pipefail
task=${1:?choose pickscore or geneval}
shift
output=${OUTPUT_DIR:-/output}
model=student
variant=""
while (( $# )); do
    case $1 in
        --model) model=${2:?choose student, base or dmd}; shift 2 ;;
        --variant) variant=${2:?supply an experiment name}; shift 2 ;;
        *) break ;;
    esac
done
if [[ -n $variant && ( ! $variant =~ ^[a-z0-9][a-z0-9_-]*$ || $variant == base-cfg3* || $variant == student-step0500-cfg1-lora32 ) ]]; then
    echo "Choose a distinct lowercase experiment name." >&2
    exit 2
fi
case $model in
    dmd)
        model_path=${DMD_MODEL_PATH:?set DMD_MODEL_PATH to the exported few-step generator}
        test -s "$model_path/provenance.json"
        guidance_scale=1.0
        model_run=dmd-cfg1-lora32 ;;
    student)
        model_path="$output/rl-pickscore-step0500-output/student"
        if [[ ! -d "$model_path" ]]; then model_path="$output/cfg-distillation/results/student-step0500"; fi
        guidance_scale=1.0
        model_run=student-step0500-cfg1-lora32 ;;
    base)
        model_path=${MODEL_PATH:-/model}
        guidance_scale=3.0
        model_run=base-cfg3-lora32 ;;
    *) echo "Unknown model: $model (choose student, base or dmd)" >&2; exit 2 ;;
esac
upstream=/assets/GuidanceNFT/sd35/baselines/diffusion_nft/upstream
prompts="$upstream/dataset/$task"
rollout_batch=16
if [[ $task == geneval ]]; then
    run=$output/verl-omni-rl-geneval-step0500
    steps=200
    test_freq=10
    beta=1.0
    val_batch=112
    export PYTHONPATH="$upstream:${PYTHONPATH:-}" DIFFUSION_NFT_REWARD_CKPT_DIR=/assets/reward_ckpts
    export DIFFUSION_NFT_GENEVAL_CLIP_CKPT=/assets/reward_ckpts/ViT-L-14.pt MPLCONFIGDIR=/tmp/geneval-mpl
    reward_config=(
        '+reward.models.geneval.backend=native' '+reward.models.geneval.offload=True'
        '+reward.models.geneval.placement.devices=[0,1,2,3,4,5,6,7]'
        '+reward.models.geneval.executor.model=verl_omni.utils.reward_score.geneval_reward:GenEvalNativeModel'
        '+reward.models.geneval.executor.kwargs.reward_python=/output/pre-rl-env/bin/python'
        '+reward.reward_functions.geneval.path=pkg://verl_omni.utils.reward_score.geneval_reward'
        '+reward.reward_functions.geneval.name=compute_score_geneval_native' '+reward.reward_functions.geneval.required=True'
    )
elif [[ $task == pickscore ]]; then
    run=$output/verl-omni-rl-pickscore-step0500/mb24
    steps=100
    test_freq=50
    beta=0.1
    val_batch=128
    reward_config=(
        '+reward.models.pickscore.backend=native' '+reward.models.pickscore.offload=True'
        '+reward.models.pickscore.model_path=/assets/pickscore' '+reward.models.pickscore.placement.devices=[0,1,2,3,4,5,6,7]'
        '+reward.models.pickscore.executor.model=verl_omni.utils.reward_score.pickscore_reward:PickScoreNativeModel'
        '+reward.models.pickscore.executor.kwargs.processor_path=/assets/pick-processor'
        '+reward.reward_functions.pickscore.path=pkg://verl_omni.utils.reward_score.pickscore_reward'
        '+reward.reward_functions.pickscore.name=compute_score_pickscore_native' '+reward.reward_functions.pickscore.required=True'
    )
else
    echo "Unknown reward task: $task" >&2
    exit 2
fi
data_dir="$run"
experiment_name="sd35_${task}_step500"
if [[ $model == dmd || $model == base || -n $variant || ! -d "$run" ]]; then
    name=$model_run
    if [[ -n $variant ]]; then
        name=$variant
        if [[ $model == base ]]; then name="$model_run-$variant"; fi
    fi
    experiment="$output/rl/experiments/$task/$name"
    run="$experiment/training"
    data_dir="$experiment/data"
    experiment_name="sd35_${task}_${name}"
fi
test -s "$model_path/model_index.json"
if [[ $model == student ]]; then test -s "$model_path/provenance.json"; fi
mkdir -p "$run"
exec 7>"$run/lock"
flock -n 7
if [[ $data_dir != "$run" ]]; then
    mkdir -p "$data_dir" "$experiment/results"
    if [[ ! -L "$experiment/results/metrics.log" ]]; then
        ln -s ../training/train.log "$experiment/results/metrics.log"
    fi
fi
exec > >(tee -a "$run/train.log") 2>&1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export VERL_DATAPROTO_SERIALIZATION_METHOD=numpy VLLM_ASCEND_ENABLE_NZ=0
export HF_DATASETS_CACHE="$run/datasets-cache" RAY_DEDUP_LOGS=1 HYDRA_FULL_ERROR=1
repo=$(cd "$(dirname "$0")/../../.." && pwd)
export PYTHONPATH="$repo/verl_omni/pipelines:$repo:${PYTHONPATH:-}"
python3 -m sd35_diffusion_nft.prepare_data "$task" "$prompts" "$data_dir"
python3 -m verl_omni.trainer.main_diffusion \
    hydra.run.dir="$run/hydra" data.train_files="$data_dir/train.parquet" data.val_files="$data_dir/test.parquet" \
    data.train_batch_size=48 data.val_batch_size="$val_batch" data.max_prompt_length=512 data.truncation=right \
    data.filter_overlong_prompts=False data.seed=42 \
    actor_rollout_ref.model.path="$model_path" actor_rollout_ref.model.algorithm=diffusion_nft \
    actor_rollout_ref.model.model_type=diffusion_nft_model actor_rollout_ref.model.attn_backend=_native_npu \
    "actor_rollout_ref.model.custom_chat_template=\"{{ messages[0].content }}\"" \
    'actor_rollout_ref.model.extra_tokenizers={clip:{path:tokenizer,max_length:77},t5:{path:tokenizer_3,max_length:256}}' \
    actor_rollout_ref.model.lora_rank=32 actor_rollout_ref.model.lora_alpha=64 \
    'actor_rollout_ref.model.target_modules=[to_q,to_k,to_v,to_out.0,add_q_proj,add_k_proj,add_v_proj,to_add_out]' \
    'actor_rollout_ref.model.policy_state_adapters=[default,old]' actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.ppo_mini_batch_size=48 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=24 actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.optim.lr=3e-4 actor_rollout_ref.actor.optim.weight_decay=0.0001 \
    'actor_rollout_ref.actor.optim.betas=[0.9,0.999]' actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_nft actor_rollout_ref.actor.diffusion_loss.mix_beta="$beta" \
    actor_rollout_ref.actor.diffusion_loss.ref_kl_coef=0.0001 actor_rollout_ref.actor.diffusion_loss.adv_clip_max=5.0 \
    actor_rollout_ref.rollout.name=vllm_omni actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.seed=42 actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.rollout.n=24 actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.rollout.free_cache_engine=True actor_rollout_ref.rollout.calculate_log_probs=False \
    actor_rollout_ref.rollout.rollout_adapter=old actor_rollout_ref.rollout.max_num_seqs="$rollout_batch" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.max_num_seqs="$rollout_batch" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.diffusion_batch_size="$rollout_batch" \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.request_batch_max_wait_ms=15 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.rollout.pipeline.height=512 actor_rollout_ref.rollout.pipeline.width=512 \
    actor_rollout_ref.rollout.pipeline.num_inference_steps=10 actor_rollout_ref.rollout.pipeline.guidance_scale="$guidance_scale" \
    actor_rollout_ref.rollout.pipeline.max_sequence_length=256 actor_rollout_ref.rollout.max_prompt_embed_length=333 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.num_inference_steps=40 \
    actor_rollout_ref.rollout.val_kwargs.pipeline.guidance_scale="$guidance_scale" actor_rollout_ref.rollout.val_kwargs.n=1 \
    algorithm.trainer_type=direct_preference algorithm.sample_source=online algorithm.timestep_fraction=0.99 \
    algorithm.old_policy_decay_schedule=linear_to_0_5 algorithm.old_policy_update_interval=1 algorithm.adv_mode=continuous \
    reward.num_workers=8 reward.reward_model.enable=False reward.reward_manager.name=MultiVisualRewardManager \
    "${reward_config[@]}" \
    trainer.device=npu 'trainer.logger=[console]' trainer.project_name=diffusion_nft trainer.experiment_name="$experiment_name" \
    trainer.default_local_dir="$run/checkpoints" trainer.val_before_train=False trainer.nnodes=1 trainer.n_gpus_per_node=8 \
    trainer.save_freq=50 trainer.test_freq="$test_freq" trainer.total_training_steps="$steps" trainer.total_epochs=1 "$@"
