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

"""Eight independent TP=1 vLLM-Omni replicas for CFG search, collection and COCO evaluation."""

import argparse
import fcntl
import importlib.metadata
import json
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .prepare_protocol import digest
from .run_inputs import (
    CONFIG,
    CONFIG_PATH,
    FINAL_STEP,
    json_hash,
    manifest,
    model_files,
    read_best,
    source_commit,
    write_json,
)


def image_record(directory, row, identity):
    from PIL import Image

    stem = row["sample_id"]
    path = directory / "images" / f"{stem}.png"
    receipt = path.with_suffix(".json")
    if not (path.is_file() and receipt.is_file()):
        return None
    record = json.loads(receipt.read_bytes())
    if record["identity"] != identity or record["row"] != row:
        raise ValueError(f"generation inputs differ for {stem}")
    if digest(path) != record["image_sha256"]:
        return None
    with Image.open(path) as image:
        if image.size != (identity["resolution"],) * 2 or image.mode != "RGB":
            return None
        image.verify()
    return record


def request(engine, row, identity, mode):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    params = OmniDiffusionSamplingParams(
        height=identity["resolution"],
        width=identity["resolution"],
        num_inference_steps=identity["steps"],
        guidance_scale=identity["cfg"],
        seed=row["seed"],
        num_outputs_per_prompt=1,
        output_type="image" if mode == "image" else "latent",
        extra_args={"offline_cfg_mode": mode, "noise_level": 0.0, "logprobs": False},
    )
    start = time.perf_counter()
    outputs = list(engine.generate({"prompt": row["prompt"], "negative_prompt": ""}, sampling_params_list=[params]))
    if len(outputs) != 1 or not outputs[0].finished:
        raise RuntimeError(f"incomplete generation for {row['sample_id']}")
    result = outputs[0]
    observed = result.multimodal_output["metadata"]["rl"]
    nfe = int(observed["nfe"][0])
    if float(observed["applied_cfg"][0]) != identity["cfg"] or nfe != identity["steps"] * (
        2 if identity["cfg"] > 1 else 1
    ):
        raise ValueError(f"pipeline applied unexpected CFG or forward count for {row['sample_id']}")
    return result, time.perf_counter() - start


def save_image(engine, directory, row, identity):
    if image_record(directory, row, identity) is not None:
        return
    start_utc = time.time()
    result, elapsed = request(engine, row, identity, "image")
    end_utc = time.time()
    from PIL import Image

    image = result.images[0]
    if isinstance(image, dict):
        image = image["image"]
    if not isinstance(image, Image.Image) or image.size != (identity["resolution"],) * 2:
        raise ValueError("unexpected vLLM image payload")
    timings = result.multimodal_output["metadata"]["rl"]
    denoise = float(timings["denoise_seconds"][0])
    dest = directory / "images" / f"{row['sample_id']}.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        image.convert("RGB").save(f, format="PNG")
    os.replace(f.name, dest)
    write_json(
        dest.with_suffix(".json"),
        dict(
            row=row,
            identity=identity,
            image_sha256=digest(dest),
            request_start_utc=start_utc,
            request_end_utc=end_utc,
            end_to_end_seconds=elapsed,
            denoise_seconds=denoise,
            nfe=int(timings["nfe"][0]),
        ),
    )


def trajectory(engine, row, identity, split):
    result, elapsed = request(engine, row, identity, split)
    metadata = result.multimodal_output["metadata"]
    fields = {k: v for k, v in metadata["rl"].items() if k not in {"nfe", "applied_cfg"}}
    fields.update(metadata["prompt_embeddings"])
    fields.update(latents=result.trajectory_latents, timesteps=result.trajectory_timesteps)
    return row["sample_id"], {k: v[0].detach().cpu() for k, v in fields.items()}


def collect(engine, directory, rows, identity, split, rank):
    from verl_omni.utils.dataset.offline_distill_dataset import write_shard

    per_shard = CONFIG["collection"]["trajectories_per_shard"]
    for start in range(rank * per_shard, len(rows), CONFIG["npu_count"] * per_shard):
        members = rows[start : start + per_shard]
        dest = directory / f"shard-{start // per_shard:05d}"
        if dest.exists():
            index = json.loads((dest / "index.json").read_bytes())
            if index["identity"] != identity or index["rows"] != members:
                raise ValueError(f"shard provenance mismatch at {dest}")
            if digest(dest / "data.safetensors") == index["sha256"]:
                continue
            dest.rename(directory / f".corrupt-{dest.name}-{time.time_ns()}")
        write_shard(
            dest,
            members,
            (trajectory(engine, r, identity, split) for r in members),
            split,
            identity,
            identity["latent_shape"],
        )


def worker(job, collect_fn=collect):
    rank, device, model, groups = job
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = device
    import torch
    import torch_npu  # noqa: F401 (register Ascend backend)
    from vllm_omni.entrypoints.omni import Omni

    from verl_omni.pipelines.model_base import VllmOmniPipelineBase

    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        raise RuntimeError(f"replica {rank} cannot isolate assigned NPU {device}")
    architecture = json.loads((Path(model) / "model_index.json").read_bytes())["_class_name"]
    pipeline = VllmOmniPipelineBase.get_pipeline_path(architecture, "offline_cfg")
    if pipeline is None:
        raise ValueError(f"No offline CFG rollout registered for {architecture}")
    engine = Omni(
        model=str(model),
        dtype="bfloat16",
        mode="text-to-image",
        tensor_parallel_size=1,
        cfg_parallel_size=1,
        max_num_seqs=1,
        enable_dummy_pipeline=True,
        custom_pipeline_args={"pipeline_class": pipeline},
    )
    for directory, rows, identity, mode in groups:
        if mode == "image":
            for row in rows[rank :: CONFIG["npu_count"]]:
                save_image(engine, directory, row, identity)
        else:
            collect_fn(engine, directory, rows, identity, mode, rank)


def run(args):
    base_files = model_files(args.base)
    base_hash = json_hash(base_files)
    run_dir = args.run
    if json.loads((run_dir / "base_identity.json").read_bytes())["sha256"] != base_hash:
        raise ValueError("base weights differ from approved source")
    output = run_dir / "smoke" if args.stage == "smoke" else run_dir
    model = args.base
    model_hash = base_hash
    if args.stage == "final" and args.group == "student_cfg1":
        export = run_dir / "models"
        model = export / "student"
        info = json.loads((export / "export_manifest.json").read_bytes())
        recorded = info["files"]
        if info["step"] != FINAL_STEP or any(recorded.get("base/" + k) != v for k, v in base_files.items()):
            raise ValueError("incorrect final model export lineage")
        student_files = model_files(model)
        if any(recorded.get("student/" + k) != v for k, v in student_files.items()):
            raise ValueError("exported Student weights changed")
        model_hash = json_hash(student_files)

    model_config = json.loads((model / "transformer/config.json").read_bytes())
    vae_config = json.loads((model / "vae/config.json").read_bytes())
    vae_scale = 2 ** (len(vae_config["block_out_channels"]) - 1)
    common = dict(
        model_sha256=model_hash,
        base_sha256=base_hash,
        config_sha256=digest(CONFIG_PATH),
        scheduler_sha256=digest(model / "scheduler/scheduler_config.json"),
        code_commit=source_commit(),
        backend=importlib.metadata.version("vllm-omni"),
        steps=CONFIG["generation"]["num_inference_steps"],
        replicas=CONFIG["npu_count"],
        batch_size=1,
        dtype="bfloat16",
        smoke=args.stage == "smoke",
    )
    groups = []

    def add(directory, split, mode, scale, resolution):
        rows, fingerprint = manifest(run_dir, split)
        if args.stage == "smoke":
            rows = rows[: CONFIG["npu_count"]]
        identity = dict(
            common,
            manifest_sha256=fingerprint,
            split=split,
            mode=mode,
            cfg=scale,
            resolution=resolution,
            latent_shape=[model_config["in_channels"], resolution // vae_scale, resolution // vae_scale],
        )
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "generation.json"
        if path.exists() and json.loads(path.read_bytes()) != identity:
            raise ValueError(f"generation inputs differ at {path}")
        write_json(path, identity)
        groups.append((directory, rows, identity, mode))

    size = CONFIG["generation"]["width"]
    if args.stage in {"search", "smoke"}:
        for scale in CONFIG["cfg_search"]["scales"]:
            add(output / "cfg_search" / f"cfg-{scale:g}", "cfg_search", "image", scale, size)
    if args.stage in {"collect", "smoke"}:
        scale = 4.5 if args.stage == "smoke" else read_best(run_dir, base_hash)
        for split in ("train", "val"):
            add(output / "trajectories" / split, "distill_" + split, split, scale, size)
    if args.stage == "final":
        if args.group is None:
            raise ValueError("--group is required for final generation")
        best = read_best(run_dir, base_hash)
        for resolution in CONFIG["final_evaluation"]["resolutions"]:
            add(
                output / "final_evaluation" / str(resolution) / args.group,
                "final_eval",
                "image",
                best if args.group == "teacher_best_cfg" else 1.0,
                resolution,
            )
    allocation = os.getenv("NPU_IDS") or os.getenv("ASCEND_RT_VISIBLE_DEVICES") or "0 1 2 3 4 5 6 7"
    devices = allocation.replace(",", " ").split()
    if len(set(devices)) != CONFIG["npu_count"] or len(devices) != len(set(devices)):
        raise ValueError("eight distinct authorized NPU IDs are required")
    with ProcessPoolExecutor(
        max_workers=len(devices), mp_context=mp.get_context("spawn"), max_tasks_per_child=1
    ) as pool:
        list(pool.map(worker, [(rank, device, model, groups) for rank, device in enumerate(devices)]))
    for directory, rows, identity, mode in groups:
        if mode == "image":
            if any(image_record(directory, row, identity) is None for row in rows):
                raise OSError(f"incomplete group {directory}")
        else:
            from verl_omni.utils.dataset.offline_distill_dataset import OfflineDistillDataset

            dataset = OfflineDistillDataset(directory, rows, mode, identity)
            if len(dataset) != len(rows) * identity["steps"]:
                raise OSError("incomplete trajectory collection")
            dataset.close()
        write_json(directory / "complete.json", dict(identity=identity, count=len(rows)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["smoke", "search", "collect", "final"])
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--base", required=True, type=Path)
    cli.add_argument("--group", choices=CONFIG["final_evaluation"]["groups"])
    args = cli.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / ".generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
