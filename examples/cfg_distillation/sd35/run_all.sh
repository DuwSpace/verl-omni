#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
pipelines="$PWD/verl_omni/pipelines"
export PYTHONPATH="$pipelines:$PWD:${PYTHONPATH:-}"
stage=all
smoke=false
while (( $# )); do
    case $1 in
        --stage) stage=${2:?missing stage}; shift 2 ;;
        --smoke) smoke=true; shift ;;
        --resume) shift ;; # Stages always verify prior work before reusing it.
        *) echo "unknown argument $1" >&2; exit 2 ;;
    esac
done
out=${OUTPUT_DIR:?set OUTPUT_DIR}
mkdir -p "$out/logs"
exec 9>"$out/.run_all.lock"
flock -n 9 || { echo "run already active" >&2; exit 1; }
py=${PYTHON:-python3}
score_py=${EVAL_PYTHON:-$py}
phase7_py=${PRE_RL_PYTHON:-$py}
protocol_dir=${GUIDANCENFT_SD35:-/assets/GuidanceNFT/sd35}
clip=${CLIP_PATH:-/assets/clip}
pick=${PICK_PATH:-/assets/pickscore}
processor=${PICK_PROCESSOR:-/assets/pick-processor}
scorers=(--clip "$clip" --pick "$pick" --pick-processor "$processor")
evaluate() {
    local batch=${SD35_SCORE_BATCH_SIZE:-64}
    "$score_py" -m sd35_cfg_distillation.evaluate_coco "$1" --device npu --batch-size "$batch" --run "$out" --coco "${COCO_PATH:?}" \
        --agd-evaluator "${AGD_EVALUATOR:-/assets/agd/evaluator.py}" \
        --inception "${INCEPTION_PATH:-/assets/inception.pb}" "${scorers[@]}"
}
generate() { "$py" -m sd35_cfg_distillation.generate "$@" --base "${MODEL_PATH:?}" --run "$out"; }
train() { "$py" -m sd35_cfg_distillation.train "$@" --base "${MODEL_PATH:?}" --run "$out" "${scorers[@]}"; }
step() {
    case $1 in
        preflight) "$py" "$PWD/examples/sd35/setup/check_devices.py" "$out/device-readiness.json" ;;
        protocol) "$py" -m sd35_cfg_distillation.prepare_protocol "$protocol_dir" "$out/rl_handoff" ;;
        prepare)
            "$py" -m sd35_cfg_distillation.enroll_base "$out" "${MODEL_PATH:?}" "${BASE_REVISION:?verified source revision required}"
            "$py" -m sd35_cfg_distillation.prepare_coco "${COCO_PATH:?}" "$out/manifests"
            cp "$pipelines/sd35_cfg_distillation/experiment.yaml" "$out/experiment.resolved.yaml" ;;
        smoke-generation) generate smoke ;;
        search) generate search && evaluate search ;;
        score-search) evaluate search ;;
        collect) generate collect ;;
        smoke-training) train --smoke ;;
        train) train ;;
        export)
            final_step=$("$py" -c 'from sd35_cfg_distillation.run_inputs import FINAL_STEP; print(f"{FINAL_STEP:04d}")')
            "$py" -m sd35_cfg_distillation.export_rl_initial_models "${MODEL_PATH:?}" \
                "$out/training/checkpoints/step-$final_step/actor" "$out/models"
            "$py" -m sd35_cfg_distillation.handoff "$out" ;;
        evaluate)
            for group in base_cfg1 teacher_best_cfg student_cfg1; do generate final --group "$group" || return; done
            evaluate final ;;
        pre_rl_baseline) "$phase7_py" -m sd35_cfg_distillation.pre_rl --sd35 "$protocol_dir" --run "$out" ;;
        report) "$py" -m sd35_cfg_distillation.report "$out" ;;
        *) echo "unknown stage $1" >&2; return 2 ;;
    esac
}
if [[ $smoke == true ]]; then
    [[ $stage == all ]] || { echo "use --smoke or --stage separately" >&2; exit 2; }
    stages=(preflight prepare smoke-generation smoke-training)
elif [[ $stage == all ]]; then
    stages=(preflight prepare smoke-generation smoke-training search collect train export evaluate report protocol pre_rl_baseline report)
else
    stages=("$stage")
fi
for job in "${stages[@]}"; do
    logfile="$out/logs/$job-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
    echo "$job $logfile"
    step "$job" 2>&1 | tee "$logfile"
done
