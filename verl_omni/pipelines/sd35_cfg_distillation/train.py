# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Launch the branch's Ray/FSDP2 offline CFG trainer using the experiment YAML."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from .run_inputs import CONFIG, FINAL_STEP, SMOKE_STATES, source_commit


def command(args):
    train = CONFIG["training"]
    world = CONFIG["npu_count"]
    if world * train["micro_batch_size_per_npu"] * train["gradient_accumulation_steps"] != train["global_batch_size"]:
        raise ValueError("inconsistent batch configuration")
    repo = Path(__file__).resolve().parents[3]
    commit = source_commit()
    output = args.run.resolve(strict=True)
    if args.smoke:
        output = output / "smoke"
    training_dir = args.training_output.resolve() if args.training_output else output / "training"
    options = {
        "hydra.run.dir": str(training_dir / "hydra" / "${now:%Y-%m-%d_%H-%M-%S}"),
        "algorithm.trainer_type": "offline_cfg",
        "algorithm.sample_source": "offline",
        "actor_rollout_ref.model.model_type": "diffusion_distill_model",
        "actor_rollout_ref.model.algorithm": "offline_cfg",
        "actor_rollout_ref.model.path": str(args.base.resolve(strict=True)),
        "actor_rollout_ref.model.lora_rank": train["lora_rank"],
        "actor_rollout_ref.model.lora_alpha": train["lora_alpha"],
        "actor_rollout_ref.model.lora.merge": True,
        "actor_rollout_ref.model.lora.dropout": train["lora_dropout"],
        "actor_rollout_ref.model.attn_backend": "_native_npu",
        "actor_rollout_ref.model.enable_gradient_checkpointing": True,
        "actor_rollout_ref.actor.strategy": "fsdp2",
        "actor_rollout_ref.actor.fsdp_config.strategy": "fsdp2",
        "actor_rollout_ref.actor.fsdp_config.model_dtype": "fp32",
        "actor_rollout_ref.actor.fsdp_config.dtype": "bfloat16",
        "actor_rollout_ref.actor.fsdp_config.param_offload": True,
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload": True,
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": train["micro_batch_size_per_npu"],
        "actor_rollout_ref.actor.ppo_mini_batch_size": train["global_batch_size"],
        "actor_rollout_ref.actor.diffusion_loss.loss_mode": train["loss"],
        "actor_rollout_ref.actor.use_distill_loss": False,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.actor.optim.lr": train["lr"],
        "actor_rollout_ref.actor.optim.optimizer": "AdamW",
        "actor_rollout_ref.actor.optim.betas": train["betas"],
        "actor_rollout_ref.actor.optim.weight_decay": train["weight_decay"],
        "actor_rollout_ref.actor.optim.lr_scheduler_type": train["lr_scheduler"],
        "actor_rollout_ref.actor.optim.lr_warmup_steps": train["warmup_steps"],
        "actor_rollout_ref.actor.optim.clip_grad": train["grad_clip"],
        "actor_rollout_ref.actor.optim.total_training_steps": math.ceil(SMOKE_STATES / train["global_batch_size"])
        if args.smoke
        else FINAL_STEP,
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu": 1,
        "actor_rollout_ref.rollout.name": "vllm_omni",
        "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
        "actor_rollout_ref.rollout.rollout_attn_backend": "TORCH_SDPA",
        "actor_rollout_ref.rollout.max_num_seqs": 1,
        "actor_rollout_ref.rollout.pipeline.num_inference_steps": 40,
        "actor_rollout_ref.rollout.pipeline.max_sequence_length": 256,
        "actor_rollout_ref.rollout.pipeline.guidance_scale": 1.0,
        "reward.reward_model.enable": False,
        "trainer.total_epochs": train["epochs"],
        "trainer.nnodes": 1,
        "trainer.n_gpus_per_node": world,
        "trainer.logger": ["console"],
        "trainer.project_name": "offline_cfg",
        "trainer.experiment_name": "sd35_lora",
        "trainer.resume_mode": "resume_path" if args.resume_from else "auto",
        "trainer.resume_from_path": str(args.resume_from.resolve(strict=True)) if args.resume_from else None,
        "offline_cfg.run": str(args.run.resolve(strict=True)),
        "offline_cfg.smoke": args.smoke,
        "offline_cfg.code_commit": commit,
        "offline_cfg.training_output": str(args.training_output.resolve()) if args.training_output else None,
    }
    for name in ("clip", "pick", "pick_processor"):
        options["offline_cfg." + name] = str(getattr(args, name).resolve(strict=True))
    return repo, [
        sys.executable,
        "-m",
        "verl_omni.trainer.main_diffusion",
        "--config-name=offline_cfg_trainer",
        *[f"{k}={json.dumps(v)}" for k, v in options.items()],
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("base", "run", "clip", "pick", "pick-processor"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--resume-from", type=Path)
    cli.add_argument("--training-output", type=Path)
    cli.add_argument(
        "--print-config", action="store_true", help="compose the Hydra job without starting Ray or training"
    )
    args = cli.parse_args()
    root, argv = command(args)
    if args.print_config:
        argv.extend(["--cfg", "job"])
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
    env["TORCH_COMPILE_DISABLE"] = "1"
    subprocess.run(argv, cwd=root, env=env, check=True)
