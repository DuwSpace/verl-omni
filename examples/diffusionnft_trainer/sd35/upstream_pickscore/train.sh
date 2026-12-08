#!/usr/bin/env bash
set -euo pipefail
output=/output/rl-pickscore-step0500-output
world=${1:-8}
case $world in
    8) run="$output/eight-npu"; config=pickscore-8npu.json; visible=0,1,2,3,4,5,6,7 ;;
    2) run="$output"; config=pickscore.json; visible=0,1 ;;
    *) echo "PickScore supports the recorded 2- and 8-NPU runs" >&2; exit 2 ;;
esac
mkdir -p "$run"
src=$(cd "$(dirname "$0")" && pwd)
adapter=$(cd "$src/../../../../verl_omni/pipelines/sd35_diffusion_nft/upstream_pickscore" && pwd)
exec > >(tee -a "$run/launch.log") 2>&1
pub=/assets/GuidanceNFT/sd35
export DIFFUSION_NFT_UPSTREAM_ROOT="$pub/baselines/diffusion_nft/upstream" GUIDANCENFT_ASSETS=/assets DIFFUSION_NFT_OFFLINE=1
student="$output/student"
if [[ ! -d "$student" ]]; then student=/output/cfg-distillation/results/student-step0500; fi
export SD35_MODEL_DIR="$student" DIFFUSION_NFT_PICKSCORE_MODEL_DIR=/assets/pickscore DIFFUSION_NFT_PICKSCORE_PROCESSOR_DIR=/assets/pick-processor
export DIFFUSION_NFT_REWARD_CKPT_DIR=/assets/reward_ckpts HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=42 ASCEND_RT_VISIBLE_DEVICES="$visible"
# Use a local TensorBoard build compatible with the public trainer's W&B/protobuf.
export PYTHONPATH="$adapter:/output/pre-rl-packages/logging:$DIFFUSION_NFT_UPSTREAM_ROOT:$pub:${PYTHONPATH:-}"
export PICKSCORE_RL_CONFIG="$src/$config"
export DIFFUSION_NFT_CONFIG_SHA256
DIFFUSION_NFT_CONFIG_SHA256=$(sha256sum "$PICKSCORE_RL_CONFIG" | cut -d' ' -f1)
exec 7>"$run/.rl.lock"; flock -n 7
test -s "$SD35_MODEL_DIR/provenance.json" || { echo "Export the step-500 Student first." >&2; exit 1; }
cd "$DIFFUSION_NFT_UPSTREAM_ROOT"
mkdir -p "$run/train" "$run/wandb" "$run/tensorboard"
export WANDB_DIR="$run/wandb" WANDB_CACHE_DIR="$run/wandb/cache" WANDB_CONFIG_DIR="$run/wandb/config"
py=/output/pre-rl-env/bin/python
"$py" -c 'from torch.utils.tensorboard import SummaryWriter; import wandb; import tensorboard; assert tensorboard.__version__ == "2.17.1"'

"$py" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="$world" "$adapter/train_npu.py" \
  --config "$pub/baselines/diffusion_nft_sd35_v5/config/v5flow.py:$PICKSCORE_RL_CONFIG" \
  --config.pretrained.model="$SD35_MODEL_DIR" --config.pretrained.local_files_only=True \
  --config.save_dir="$run/train" --config.logdir="$run/wandb" --config.tensorboard_dir="$run/tensorboard" \
  --config.run_name=student_step500_pickscore_cfg1_${world}npu 2>&1 | tee -a "$run/train.log"
