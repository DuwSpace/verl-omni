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

"""Single-epoch offline CFG distillation on the colocated Ray ActorRollout group."""

import asyncio
import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from verl.checkpoint_engine import CheckpointEngineManager
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.metric import reduce_metrics
from verl.workers.rollout.llm_server import LLMServerManager

from verl_omni.trainer.diffusion.ray_diffusion_trainer import BaseRayDiffusionTrainer
from verl_omni.utils.dataset.offline_distill_dataset import OfflineDistillDataset, update_indices

from .evaluate_coco import directory_hash, paired_scores
from .metrics import diagnostics
from .prepare_protocol import digest
from .run_inputs import CONFIG, CONFIG_PATH, SMOKE_STATES, json_hash, manifest, model_files, read_best, write_json


class OfflineDistillRayTrainer(BaseRayDiffusionTrainer):
    def _create_dataloader(self, *unused):
        from transformers import AutoTokenizer

        offline_cfg = omega_conf_to_dataclass(self.config.offline_cfg)
        self.run = Path(offline_cfg.run)
        self.smoke = offline_cfg.smoke
        self.run_root = self.run / "smoke" if self.smoke else self.run
        self.training = Path(offline_cfg.training_output or self.run_root / "training")
        self.training.mkdir(parents=True, exist_ok=True)
        model = Path(self.config.actor_rollout_ref.model.path)
        self.clip_tokens = AutoTokenizer.from_pretrained(model / "tokenizer", local_files_only=True)
        self.t5_tokens = AutoTokenizer.from_pretrained(model / "tokenizer_3", local_files_only=True)
        model_hash = json_hash(model_files(model))
        best = 4.5 if self.smoke else read_best(self.run, model_hash)
        self.data = {}
        self.rows = {}
        self.identity = dict(base_sha256=model_hash, cfg=best, config_sha256=digest(CONFIG_PATH), smoke=self.smoke)
        for split in ("train", "val"):
            rows, fingerprint = manifest(self.run, "distill_" + split)
            if self.smoke:
                rows = rows[: CONFIG["npu_count"]]
            directory = self.run_root / "trajectories" / split
            identity = json.loads((directory / "generation.json").read_bytes())
            if (
                identity["manifest_sha256"],
                identity["model_sha256"],
                identity["cfg"],
                identity["config_sha256"],
                identity["smoke"],
            ) != (fingerprint, model_hash, best, digest(CONFIG_PATH), self.smoke):
                raise ValueError(f"{split} trajectory inputs differ")
            if json.loads((directory / "complete.json").read_bytes()) != dict(identity=identity, count=len(rows)):
                raise ValueError("trajectory collection incomplete")
            self.data[split] = OfflineDistillDataset(directory, rows, split, identity)
            self.rows[split] = rows
            self.identity[split] = json_hash([digest(p) for p in sorted(directory.glob("shard-*/index.json"))])
        self.total_states = SMOKE_STATES if self.smoke else len(self.data["train"])
        self.batch_size = CONFIG["training"]["global_batch_size"]
        self.total_training_steps = math.ceil(self.total_states / self.batch_size)
        self.global_steps = 0
        self.scorers = {key: Path(getattr(offline_cfg, key)) for key in ("clip", "pick", "pick_processor")}
        self.identity["scorers"] = {k: directory_hash(p) for k, p in self.scorers.items()}
        self.identity["train_code_commit"] = offline_cfg.code_commit

    def init_workers(self):
        pool = self._init_colocated_workers()
        self.llm_server_manager = LLMServerManager.create(
            config=self.config, worker_group=self.actor_rollout_wg, rollout_resource_pool=pool
        )
        self.client = self.llm_server_manager.get_client()
        self.checkpoint_manager = CheckpointEngineManager(
            config=omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine),
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )
        self.checkpoint_manager.sleep_replicas()

    def _batch(self, split, indices):
        records = [self.data[split][i] for i in indices]
        fields = {}
        for k in (
            "latents",
            "timesteps",
            "teacher_noise_pred",
            "prompt_embeds",
            "pooled_prompt_embeds",
            "conditional_noise_pred",
        ):
            if k in records[0]:
                values = torch.stack([row[k] for row in records])
                fields[k] = values if k in {"prompt_embeds", "pooled_prompt_embeds"} else values.unsqueeze(1)
        return tu.get_tensordict(tensor_dict=fields)

    def _fixed_ids(self, name):
        rows = self.rows["val"]
        if self.smoke:
            return [r["sample_id"] for r in rows]
        path = self.run / "manifests" / f"{name}_val_ids.json"
        manifest_hashes = json.loads((path.parent / "identity.json").read_bytes())["files"]
        if digest(path) != manifest_hashes[path.name]:
            raise ValueError(f"{name} validation IDs changed")
        return json.loads(path.read_bytes())

    def _velocity(self, dest, final):
        subset = set(self._fixed_ids("velocity"))
        rows = self.rows["val"]
        indices = [i * 40 + j for i, r in enumerate(rows) if final or r["sample_id"] in subset for j in range(40)]
        totals = np.zeros((40, 5), dtype=np.float64)
        subset_totals = np.zeros_like(totals)
        for start in range(0, len(indices), 32):
            block = indices[start : start + 32]
            batch = self._batch("val", block)
            tu.assign_non_tensor(
                batch, return_model_output=True, compute_loss=False, global_token_num=None, micro_batch_size_per_gpu=1
            )
            result = self.actor_rollout_wg.infer_actor_batch(batch)["diagnostic_sums"].reshape(-1, 5).cpu().numpy()
            if len(result) != len(block) or not np.isfinite(result).all():
                raise FloatingPointError("invalid validation reduction")
            for i, stats in zip(block, result, strict=True):
                totals[i % 40] += stats
                if rows[i // 40]["sample_id"] in subset:
                    subset_totals[i % 40] += stats
        write_json(
            dest / "velocity.json",
            dict(
                step=self.global_steps,
                states=len(indices),
                subset_states=len(subset) * 40,
                overall=diagnostics(totals.sum(0)),
                subset=diagnostics(subset_totals.sum(0)),
                timesteps=[diagnostics(t) for t in totals],
                subset_timesteps=[diagnostics(t) for t in subset_totals],
                sums=totals.tolist(),
            ),
        )

    async def _generate(self, rows, dest):
        async def one(row):
            prompt = row["prompt"]
            clip = self.clip_tokens(prompt, truncation=True, max_length=77)["input_ids"]
            t5 = self.t5_tokens(prompt, truncation=True, max_length=256)["input_ids"]
            result = await self.client.generate(
                request_id=f"validation-{self.global_steps}-{row['sample_id']}",
                prompt_ids=clip,
                extra_prompt_ids={"clip": clip, "t5": t5},
                sampling_params=dict(
                    height=512,
                    width=512,
                    num_inference_steps=40,
                    max_sequence_length=256,
                    seed=row["seed"],
                    guidance_scale=1.0,
                    output_type="image",
                    logprobs=False,
                ),
            )
            if result.extra_fields.get("global_steps") != self.global_steps:
                raise ValueError("rollout served stale weights")
            pixels = result.diffusion_output
            if tuple(pixels.shape) != (3, 512, 512) or pixels.dtype != torch.uint8:
                raise ValueError("invalid validation image")
            Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(dest / f"{row['sample_id']}.png")

        for offset in range(0, len(rows), 8):
            await asyncio.gather(*(one(row) for row in rows[offset : offset + 8]))

    def _validate_step(self, final=False):
        dest = self.training / "validation" / f"step-{self.global_steps:04d}"
        dest.mkdir(parents=True, exist_ok=True)
        self._velocity(dest, final)
        if final and not self.smoke:
            return
        by_id = {r["sample_id"]: r for r in self.rows["val"]}
        rows = [by_id[k] for k in self._fixed_ids("generation")]
        started = time.perf_counter()
        self.checkpoint_manager.update_weights(self.global_steps)
        try:
            asyncio.run(self._generate(rows, dest))
        finally:
            self.checkpoint_manager.sleep_replicas()
        elapsed = time.perf_counter() - started
        paths = [dest / f"{r['sample_id']}.png" for r in rows]
        prompts = [r["prompt"] for r in rows]
        clip = paired_scores(paths, prompts, self.scorers["clip"], self.scorers["clip"], "clip", "cpu", 16)
        pick = paired_scores(paths, prompts, self.scorers["pick"], self.scorers["pick_processor"], "pick", "cpu", 16)
        write_json(
            dest / "generation.json",
            dict(
                step=self.global_steps,
                generation_and_sync_seconds=elapsed,
                clip_score=float(np.mean(clip)),
                pick_score=float(np.mean(pick)),
                rows=[
                    dict(row, clip_score=c, pick_score=p, image_sha256=digest(path))
                    for row, c, p, path in zip(rows, clip, pick, paths, strict=True)
                ],
            ),
        )

    def _checkpoint(self):
        root = self.training / "checkpoints"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp) / "state"
            actor = stage / "actor"
            export_final = self.global_steps == self.total_training_steps and not self.smoke
            self.actor_rollout_wg.save_checkpoint(
                str(actor), None, self.global_steps, max_ckpt_to_keep=None, export_final_adapter=export_final
            )
            files = {str(p.relative_to(stage)): digest(p) for p in sorted(actor.rglob("*")) if p.is_file()}
            expected = {
                f"actor/{kind}_world_size_8_rank_{rank}.pt"
                for rank in range(8)
                for kind in ("model", "optim", "extra_state")
            }
            if export_final:
                expected.add("actor/final_lora.safetensors")
            if not expected.issubset(files):
                raise OSError(f"incomplete checkpoint: {sorted(expected - files.keys())}")
            write_json(
                stage / "complete.json",
                dict(
                    step=self.global_steps,
                    consumed=min(self.global_steps * self.batch_size, self.total_states),
                    identity=self.identity,
                    files=files,
                ),
            )
            dest = root / f"step-{self.global_steps:04d}"
            if dest.exists():
                raise FileExistsError(f"checkpoint already exists: {dest}")
            stage.rename(dest)
        return dest

    def _restore(self, directory):
        saved = json.loads((directory / "complete.json").read_bytes())
        step = int(saved["step"])
        if (
            saved["identity"] != self.identity
            or not 0 <= step <= self.total_training_steps
            or saved["consumed"] != min(step * self.batch_size, self.total_states)
        ):
            raise ValueError("checkpoint provenance or sampler mismatch")
        for relative, expected in saved["files"].items():
            if digest(directory / relative) != expected:
                raise ValueError(f"damaged checkpoint file {relative}")
        self.actor_rollout_wg.load_checkpoint(str(directory / "actor"), del_local_after_load=False)
        self.global_steps = step
        with (self.training / "resume.jsonl").open("a") as log:
            log.write(
                json.dumps(dict(path=str(directory), step=step, consumed=saved["consumed"], time=time.time())) + "\n"
            )

    def fit(self):
        root = self.training / "checkpoints"
        explicit = self.config.trainer.resume_from_path
        finished = sorted(root.glob("step-*/complete.json"))
        if explicit or finished:
            self._restore(Path(explicit) if explicit else finished[-1].parent)
        else:
            self._validate_step()
        seed = CONFIG["data"]["global_seed"]
        order = update_indices(self.total_states, seed, 0, 1, self.batch_size, completed=self.global_steps)
        for indices in order:
            start = time.perf_counter()
            batch = self._batch("train", indices)
            tu.assign_non_tensor(
                batch,
                global_batch_size=len(indices),
                mini_batch_size=len(indices),
                epochs=1,
                seed=seed,
                dataloader_kwargs={"shuffle": False},
            )
            before = self.actor_rollout_wg.offline_cfg_parameter_hashes() if self.smoke else None
            result = self.actor_rollout_wg.update_actor(batch)
            if self.smoke:
                after = self.actor_rollout_wg.offline_cfg_parameter_hashes()
                if (
                    len(before) != 8
                    or len(after) != 8
                    or any(a["frozen"] != b["frozen"] for a, b in zip(before, after, strict=True))
                    or all(a["trainable"] == b["trainable"] for a, b in zip(before, after, strict=True))
                ):
                    raise ValueError("LoRA update or frozen-weight smoke failed")
                write_json(
                    self.training / "smoke_hashes" / f"step-{self.global_steps + 1}.json",
                    dict(before=before, after=after),
                )
            metrics = reduce_metrics(tu.get(result, "metrics"))
            elapsed = time.perf_counter() - start
            step = self.global_steps + 1
            entry = dict(
                step=step,
                states=len(indices),
                consumed=min(step * self.batch_size, self.total_states),
                loss=float(metrics["loss"]),
                grad_norm=float(metrics["grad_norm"]),
                lr=float(metrics["lr"]),
                peak_allocated_bytes=float(metrics["peak_allocated_bytes"]),
                update_seconds=elapsed,
                states_per_second=len(indices) / elapsed,
            )
            if not all(math.isfinite(v) for v in entry.values()) or not math.isclose(
                entry["lr"], CONFIG["training"]["lr"]
            ):
                raise FloatingPointError("invalid optimizer update metrics")
            self.global_steps = step
            start_val = time.perf_counter()
            if step % CONFIG["validation"]["interval_optimizer_steps"] == 0 or step == self.total_training_steps:
                self._validate_step(final=step == self.total_training_steps)
            entry["validation_seconds"] = time.perf_counter() - start_val
            log_file = self.training / "metrics" / f"step-{step:04d}.json"
            write_json(log_file, entry)
            if (
                step % CONFIG["validation"]["checkpoint_interval_optimizer_steps"] == 0
                or step == self.total_training_steps
                or self.smoke
            ):
                start_save = time.perf_counter()
                path = self._checkpoint()
                if self.smoke and step == 1:
                    self._restore(path)
                    if self.actor_rollout_wg.offline_cfg_parameter_hashes() != after:
                        raise ValueError("smoke checkpoint restore differs from saved weights")
                entry["checkpoint_seconds"] = time.perf_counter() - start_save
                write_json(log_file, entry)
        write_json(
            self.training / "complete.json",
            dict(step=self.global_steps, states=self.total_states, identity=self.identity),
        )
