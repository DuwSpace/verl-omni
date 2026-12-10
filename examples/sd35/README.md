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

## SD3.5-Medium DMDR

在已准备好的 SD3.5 环境中执行 `bash examples/sd35/run.sh dmdr`。默认从 CFG 蒸馏第 500 步 Student 初始化，在 8 张 NPU 上用四步采样训练。冷启动中使用整条采样轨迹的 PickScore、跨卡批次最大奖励归一化的指数权重、动态 Teacher LoRA 缩放和逐步退火的重加噪。第二阶段使用 DMD 代理损失和经 VAE、冻结 PickScore 回传的 ReFL 奖励联合更新。两阶段均持续训练 fake-score 网络。

`DMDR_COLD_STEPS` 默认 500，`DMDR_JOINT_STEPS` 默认 50，`DMDR_WORLD_SIZE` 默认 8。联合损失中的奖励使用 PickScore / 26，系数 `DMDR_REWARD_WEIGHT` 默认 1。日志输出原始 PickScore。验证从第 0 步开始，固定 64 条留出的 COCO 提示词和相同噪声，在冷启动每 100 步、阶段边界及联合训练每 10 步执行。日志、恢复检查点和最终合并模型写入 `$OUTPUT_DIR/dmdr/pickscore/` 下对应实验目录。

## SD3.5-Medium DMD2 与 PickScore

执行 `bash examples/sd35/run.sh dmd2`。默认在八卡上先完成 200 次 DMD2 生成器更新，再保留分布匹配、真假图像对抗损失和 critic 更新，额外联合可微 PickScore 训练 1,000 步。模型从 CFG 蒸馏第 500 步 Student 初始化；教师使用原始 SD3.5-Medium、CFG=3，学生以 CFG=1 采样。真实图像取自 COCO train2017，对应提示词及条件嵌入来自同一训练条目。

此 flow/DiT 适配复用四步 DPM-Solver++ 后向模拟，在 fake-score 网络的末端图像 token 上添加判别头，每次生成器更新前执行 10 次 critic 更新。生成器对抗项权重为 0.01；联合阶段奖励项为负的 PickScore / 26，权重为 1。固定 64 条验证提示词、种子及评价频率与 DMDR 相同。每 50 步原子保存恢复检查点，另保留蒸馏阶段结束时的检查点。最终合并后的 Diffusers 模型位于对应实验的 `model/`。运行参数见 `examples/dmd2/sd35/run.sh`。方法参考 [DMD2](https://arxiv.org/abs/2405.14867)。

### DiffusionNFT 联合阶段

DMDR 和 DMD2 的启动脚本默认使用 `JOINT_LOSS=diffusion_nft`，写入带 `-nft` 后缀的新实验目录。显式设置 `JOINT_LOSS=refl` 可以复现原实验。每次八卡联合更新选择一个训练提示词，全组用旧策略生成 24 张图，按组内标准化的 PickScore 计算连续优势。四个时间步按 0.99 比例抽取三个，原生 DiffusionNFT 使用 beta 0.1、优势裁剪 5、参考速度正则系数 0.0001。参考策略固定为联合开始时的生成器，旧策略按 linear_to_0_5 更新。每次优化器更新将蒸馏和 NFT 梯度累加，DMD2 另保留对抗项。验证仍使用固定的 64 条提示词。续训检查点包含当前策略、旧策略、冻结参考的适配器和优化器。
