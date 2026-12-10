# SD3.5 实验入口

从本分支仓库根目录运行。源码和资源可以提前下载到宿主机。环境安装和实验启动在已分配 NPU 的容器内执行。

## 实验前准备

在宿主机准备第三方依赖和输入资源。默认保存到工作树同级的 `dependencies/` 和 `assets/`，可用 `SD35_DEPENDENCIES` 和 `ASSETS_PATH` 指定路径。

```bash
bash examples/sd35/set_up.sh sources
bash examples/sd35/set_up.sh assets
```

`sources` 按固定版本准备 verl、GuidanceNFT、DiffusionNFT、AGD 和评价依赖，核对 Git 提交与归档 SHA-256。它还在资源目录的 `sd35-evaluator-npu/` 准备公开评价脚本并逐文件校验补丁前后的哈希。`assets` 准备 SD3.5-Medium、COCO 2017 和评价权重。下载受限模型需要已获准的 Hugging Face 凭证。下载选项见 `set_up.sh assets --help`。

在容器内将工作树作为当前目录。准备以下挂载并让训练解释器可以导入固定版本的 verl（例如把 checkout 挂在 `/deps/verl` 并将其加入 `PYTHONPATH`）。

| 容器路径 | 内容 |
| --- | --- |
| `/model`、`/coco` | 完整 SD3.5-Medium、COCO 2017 |
| `/assets` | 上一步的资源目录，包括 GuidanceNFT 和评价权重 |
| `/sources` | `dependencies/phase7` 的锁定源码归档。可通过 `SD35_REWARD_SOURCES` 指定其他位置 |
| `/output` | 可写的持久化目录，包括评价环境、轨迹、日志和 checkpoint |

```bash
bash examples/sd35/set_up.sh env
bash examples/sd35/set_up.sh check
```

`env` 准备 COCO、GenEval 等评分环境与上游兼容依赖，`check` 校验版本和导入。相同环境内依次准备所有资源可用 `set_up.sh all`，并指定可写的 `ASSETS_PATH=/assets`。设备分配及容器生命周期由调用者管理。

## CFG 选择、蒸馏与评价

```bash
bash examples/sd35/run.sh distill --smoke
bash examples/sd35/run.sh distill --stage search
bash examples/sd35/run.sh distill --stage collect
bash examples/sd35/run.sh distill --stage train
bash examples/sd35/run.sh export-step500
```

完整流程使用 `distill --resume`。单阶段还支持 `prepare`、`export`、`evaluate`、`protocol`、`pre_rl_baseline` 和 `report`。`export-step500` 使用已完成的第 500 步 checkpoint 生成 RL 初始化模型，写入 `cfg-distillation/results/student-step0500/`；已有导出按来源和模型哈希复核。正式蒸馏的最终模型使用 `distill --stage export`。恢复已绑定代码提交的采集或蒸馏时，使用原始工作树和相同输入路径。评分批量可显式设置 `SD35_SCORE_BATCH_SIZE`，默认每卡 64。

## 强化学习与消融

```bash
bash examples/sd35/run.sh rl geneval --model student
bash examples/sd35/run.sh rl geneval --model base
bash examples/sd35/run.sh rl pickscore --model student
bash examples/sd35/run.sh rl pickscore --model base
bash examples/sd35/run.sh rl geneval --variant student-step0500-lr1e-4 actor_rollout_ref.actor.optim.lr=1e-4
```

每行独立启动一个作业。原生训练使用 `verl_omni.trainer.main_diffusion`，在当前环境前台运行。空输出目录中，各组实验写入 `rl/experiments/<任务>/<实验名>/{data,training,results}/`。`--model student`（默认）从 CFG 蒸馏第 500 步的合并模型初始化，训练采样与验证均用 CFG=1。`--model base` 从 `MODEL_PATH` 的原始 SD3.5-Medium 初始化，训练采样、策略更新与验证均用 CFG=3。两组分别以自己的初始模型作为冻结 reference。默认实验名为 `student-step0500-cfg1-lora32` 和 `base-cfg3-lora32`。已有 Student 作业沿用原位置和恢复点。同名实验从自己的检查点恢复。不同消融请使用不同实验名。配置分别在各自的 `training/hydra/.hydra/`。历史 GuidanceNFT 上游 PickScore 使用独立入口 `upstream-pickscore 2` 或 `upstream-pickscore 8`。

## 实现与产物

CFG 选择、轨迹采集、蒸馏与固定协议评价见 [sd35_cfg_distillation](../../verl_omni/pipelines/sd35_cfg_distillation/)。RL 数据转换和上游适配见 [sd35_diffusion_nft](../../verl_omni/pipelines/sd35_diffusion_nft/)。框架训练器和奖励执行器沿用各自的原生入口。

正式指标、配对样本、检查点与结果清单按阶段写入持久化输出，详见[蒸馏说明](../cfg_distillation/sd35/README.md)。运行监控、并发测速和曲线绘制由使用者按需在仓库外执行。

## Few-step DMD and PickScore RL

Run `bash examples/sd35/run.sh dmd-pickscore` inside the prepared SD3.5 environment. The recipe reads the merged step-500 Student and the training prompt embeddings under `/output/cfg-distillation`. The original SD3.5 model at `MODEL_PATH` provides both positive and empty-prompt predictions for the frozen CFG=3 teacher. A separate conditional fake-score LoRA takes two denoising updates per generator update. The conditional generator uses the same flow schedule and DPM-Solver++(2M) implementation as the subsequent DiffusionNFT rollout.

`DMD_WORLD_SIZE` selects the number of allocated NPUs (default 4), `DMD_UPDATES` sets the generator update budget (default 500), and `DMD_SAMPLING_STEPS` sets the number of denoising steps throughout (default 4). The generator starts from the existing CFG-distilled Student. Teacher and fake-score backbone weights stay frozen. Every 50 generator updates the trainer saves both adapters and optimizers. The merged generator pipeline is exported under `/output/dmd/`. PickScore RL starts from that export with fresh LoRA adapters, trains for 50 updates and validates every 10 updates. Training and validation both use CFG=1.
