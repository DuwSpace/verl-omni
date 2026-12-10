#!/usr/bin/env bash
set -euo pipefail
suite=$(cd "$(dirname "$0")" && pwd)
cd "$suite/../.."
export PYTHONPATH="$PWD/verl_omni/pipelines:$PWD:${CFG_DISTILL_VERL_SOURCE:+$CFG_DISTILL_VERL_SOURCE:}${PYTHONPATH:-}"
export OUTPUT_DIR=${OUTPUT_DIR:-/output} MODEL_PATH=${MODEL_PATH:-/model} COCO_PATH=${COCO_PATH:-/coco}
cfg=examples/cfg_distillation/sd35
rl=examples/diffusionnft_trainer/sd35
task=${1:---help}
if (( $# )); then shift; fi
export BASE_REVISION=${BASE_REVISION:-b940f670f0eda2d07fbb75229e779da1ad11eb80}
export EVAL_PYTHON=${EVAL_PYTHON:-/output/eval-env/bin/python} PRE_RL_PYTHON=${PRE_RL_PYTHON:-/output/pre-rl-env/bin/python}
export DIFFUSION_NFT_REWARD_CKPT_DIR=${DIFFUSION_NFT_REWARD_CKPT_DIR:-/assets/reward_ckpts} DIFFUSION_NFT_GENEVAL_CLIP_CKPT=${DIFFUSION_NFT_GENEVAL_CLIP_CKPT:-/assets/reward_ckpts/ViT-L-14.pt}
export DIFFUSION_NFT_CLIPSCORE_MODEL_DIR=${DIFFUSION_NFT_CLIPSCORE_MODEL_DIR:-/assets/clip} DIFFUSION_NFT_PICKSCORE_MODEL_DIR=${DIFFUSION_NFT_PICKSCORE_MODEL_DIR:-/assets/pickscore}
export DIFFUSION_NFT_PICKSCORE_PROCESSOR_DIR=${DIFFUSION_NFT_PICKSCORE_PROCESSOR_DIR:-/assets/pick-processor} DIFFUSION_NFT_BERT_TOKENIZER_DIR=${DIFFUSION_NFT_BERT_TOKENIZER_DIR:-/assets/bert-tokenizer}
export DIFFUSION_NFT_OCR_DET_MODEL_DIR=${DIFFUSION_NFT_OCR_DET_MODEL_DIR:-/assets/ocr/det} DIFFUSION_NFT_OCR_REC_MODEL_DIR=${DIFFUSION_NFT_OCR_REC_MODEL_DIR:-/assets/ocr/rec-en} DIFFUSION_NFT_OCR_CLS_MODEL_DIR=${DIFFUSION_NFT_OCR_CLS_MODEL_DIR:-/assets/ocr/cls}
case $task in
    dmd2) exec bash examples/dmd2/sd35/run.sh "$@" ;;
    dmdr) exec bash examples/dmdr/sd35/run.sh "$@" ;;
    distill) exec bash "$cfg/run_all.sh" "$@" ;;
    export-step500) exec python3 -m sd35_cfg_distillation.export_step500 "$@" ;;
    rl) exec bash "$rl/run_nft.sh" "$@" ;;
    upstream-pickscore) exec bash "$rl/upstream_pickscore/train.sh" "$@" ;;
    -h|--help) echo 'Usage: run.sh {dmd2 | dmdr | distill [--smoke|--resume|--stage STAGE] | export-step500 | rl {geneval|pickscore} [--model {student|base}] [--variant NAME] [Hydra overrides] | upstream-pickscore [2|8]}' ;;
    *) echo "Unknown SD3.5 task: $task" >&2; exit 2 ;;
esac
