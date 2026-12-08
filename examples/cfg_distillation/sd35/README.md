# SD3.5-Medium 固定 CFG 离线蒸馏

在授权的单节点 8 卡 Ascend 主机、完整的 verl-omni 工作树中运行。实验设计见[固定配置](../../../verl_omni/pipelines/sd35_cfg_distillation/experiment.yaml)。训练仅更新 Attention、AdaLN 和 FFN 线性层的 LoRA，rank 32、alpha 64、dropout 0。训练一个 epoch，AdamW LR 3e-5 恒定，warmup 为 0，关闭 EMA。

SD3.5 全流程的[准备与启动入口](../../sd35/README.md)覆盖 CFG、蒸馏、RL 与消融。

## 输入

- 从本分支的工作树启动，用 `OUTPUT_DIR` 指定可持久写入的实验目录。
- `MODEL_PATH` 为已获准使用、含全部组件的 Diffusers 模型。将本地权重已核实的来源 commit 填入 `BASE_REVISION`。作者使用 b940f670f0eda2d07fbb75229e779da1ad11eb80。首次运行将每个组件文件的 SHA-256 写入 base_identity.json，续跑校验同一来源。
- `COCO_PATH` 下需要 train2017、val2017 和 annotations/captions_{train,val}2017.json。
- `ASSETS_PATH` 为单独的只读评价资源目录。默认容器路径为 /assets/clip（OpenAI CLIP ViT-L/14）、/assets/pickscore（yuvalkirstain/PickScore_v1）、/assets/pick-processor（laion/CLIP-ViT-H-14-laion2B-s32B-b79K）、/assets/inception.pb（AGD 指定的 classify_image_graph_def.pb）和 /assets/agd/evaluator.py（AGD 的 agd/eval/evaluator.py）。支持 CLIP_PATH、PICK_PATH、PICK_PROCESSOR、INCEPTION_PATH、AGD_EVALUATOR 自定义容器内路径。评价 Python 解释器通过 EVAL_PYTHON 和 PRE_RL_PYTHON 选择。
- Phase 7 使用完整 GuidanceNFT checkout 的 sd35 目录，默认 /assets/GuidanceNFT/sd35。固定 GuidanceNFT 5e55702d3705ca3fad5f3d1c852eeb4fdc4d35fe，按发布的 sd35/setup_upstream.sh 准备 DiffusionNFT cbb14f84b8312b620390dfcbe2fab69c1383b104 和对应 patch。在隔离的评价环境中准备作者要求的七指标模型和运行依赖。使用作者支持的 DIFFUSION_NFT_*_DIR 和 DIFFUSION_NFT_*_CKPT 指向容器内实际模型位置。

## 启动与恢复

在已分配八张 NPU 的容器内，从工作树根目录运行。空间需覆盖离线轨迹、12 个 checkpoint、图像和完整模型导出。

```bash
bash examples/sd35/run.sh distill --smoke
bash examples/sd35/run.sh distill --resume
```

全流程依次执行环境检查、数据准备、40 步真实生成/轨迹 smoke、两次 8 卡 LoRA smoke 更新及恢复、CFG 筛选、正式采集、训练、合并导出、COCO 评价、公开协议评价与报告。stdout 和 stderr 按阶段保存到输出目录的 logs。生成、采集和 checkpoint 使用独立完成记录；用同一目录重跑会复核输入、数据和模型身份。调用时保留相同的容器内路径。进程被 SIGKILL 后，检查最近的日志和最后一个完成 checkpoint，再执行同一命令。

```bash
bash examples/sd35/run.sh distill --stage search
bash examples/sd35/run.sh distill --stage collect
bash examples/sd35/run.sh distill --stage train
bash examples/sd35/run.sh distill --stage export
bash examples/sd35/run.sh distill --stage evaluate
bash examples/sd35/run.sh distill --stage pre_rl_baseline
bash examples/sd35/run.sh distill --stage report
```

单阶段入口适用于上游产物已完成的续跑。训练默认恢复最后一个通过完整性检查的 checkpoint。复核较早断点时，在容器内使用独立输出目录，如下所示。

```bash
PYTHONPATH="$PWD/verl_omni/pipelines:$PWD:${PYTHONPATH:-}" python3 -m sd35_cfg_distillation.train --base /model --run /output \
  --clip /assets/clip --pick /assets/pickscore --pick-processor /assets/pick-processor \
  --resume-from /output/training/checkpoints/step-0250 --training-output /output/recovery-from-0250
```

## 独立复核

```bash
PYTHONPATH="$PWD:${PYTHONPATH:-}" python3 -m unittest discover -s tests/pipelines -p test_sd35_cfg_distillation_on_cpu.py -v
GUIDANCENFT_SD35="$GUIDANCENFT_SD35" OUTPUT_DIR="$OUTPUT_DIR" \
  bash examples/cfg_distillation/sd35/run_all.sh --stage protocol
```

正式产物按 cfg_search、trajectories、training、models、final_evaluation、pre_rl_baseline、rl_handoff、report 保存。smoke 独立存放。CFG 筛选读取五组全量指标。报告的吞吐量包含组内请求间隔，累计请求耗时和同步 denoise 耗时另列。只有模型、数据、采样器与评分协议一致时，后续 RL 对照才能沿用该 Step 0 基线。

在主采集已运行的情况下，另一个分配了八卡的环境可用 `python3 -m sd35_cfg_distillation.collect_extra` 从尾部分片补充采集。设置 `PYTHONPATH="$PWD/verl_omni/pipelines:$PWD:${PYTHONPATH:-}"`，使用同一提交、模型及输出挂载。通过 `--primary-physical` 和 `--physical` 分别传入两组宿主机设备号，通过 `--logical` 传入补充容器对应的八个可见设备号。各列表按 rank 排序。
