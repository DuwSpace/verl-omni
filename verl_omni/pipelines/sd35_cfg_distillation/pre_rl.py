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

"""Run the released two-rank GuidanceNFT evaluation on the two complete CFG=1 models."""

import argparse
import csv
import fcntl
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

from .prepare_protocol import digest, prepare
from .run_inputs import FINAL_STEP, json_hash, model_files, write_json


def evaluator_scripts(sd35):
    """Check the exact prepared evaluators before executing the public protocol."""
    lock = json.loads(Path(__file__).with_name("guidancenft_evaluator.json").read_text())
    directory = sd35.parents[1] / "sd35-evaluator-npu"
    for source, hashes in lock.items():
        path = directory / Path(source).name
        if not path.is_file() or digest(path) != hashes["prepared"]:
            raise ValueError(f"Missing or modified evaluator {path}. Run examples/sd35/set_up.sh sources.")
    return directory


def check_rows(directory, expected, image_root, scores):
    from PIL import Image

    records = [json.loads(line) for line in (directory / "evaluation_results.jsonl").read_text().splitlines()]
    if len(records) != len(expected):
        raise ValueError(f"missing evaluation rows in {directory}")
    verified = []
    for row, paired in zip(sorted(records, key=lambda r: r["sample_id"]), expected, strict=True):
        for key in ("sample_id", "sample_seed", "prompt", "metadata"):
            if row[key] != paired[key]:
                raise ValueError(f"pairing differs at {directory}/{key}")
        image = image_root / f"{row['sample_id']:05d}.jpg"
        if image.resolve() != Path(row["image_path"]).resolve(strict=True):
            raise ValueError("per-sample image path mismatch")
        with Image.open(image) as jpg:
            if jpg.size != (512, 512):
                raise ValueError("unexpected pre-RL resolution")
            jpg.verify()
        hashed = digest(image)
        if row.get("image_sha256", hashed) != hashed:
            raise ValueError("scored JPEG changed")
        values = {key: float(row["scores"][key]) for key in scores}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("nonfinite benchmark score")
        verified.append(dict(**paired, image_sha256=hashed, image_path=str(image), scores=values))
    return verified


def evaluate(run_dir, sd35, models):
    from collections import defaultdict

    handoff = run_dir / "rl_handoff"
    prepare(sd35, handoff)
    protocol = yaml.safe_load((handoff / "evaluation_protocol.yaml").read_text())
    protocol["verified_on_npu"] = False
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("NPU_IDS", "0 1 2 3 4 5 6 7")
    devices = visible.replace(",", " ").split()
    if len(set(devices)) != len(devices) or len(devices) < 2:
        raise ValueError("GuidanceNFT requires two distinct authorized devices")
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(devices[:2])
    paired = defaultdict(list)
    for line in (handoff / "paired_samples.jsonl").read_text().splitlines():
        row = json.loads(line)
        paired[row["dataset"], row["seed"]].append(row)
    upstream = sd35 / "baselines/diffusion_nft/upstream"
    # These two pinned, read-only host checkouts can have different owners in Docker.
    git = ["git", "-c", f"safe.directory={sd35.parent}", "-c", f"safe.directory={upstream}"]
    upstream_commit = subprocess.check_output([*git, "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    author_commit = subprocess.check_output([*git, "-C", str(sd35), "rev-parse", "HEAD"], text=True).strip()
    if (upstream_commit, author_commit) != (protocol["diffusion_nft_commit"], protocol["guidancenft_commit"]):
        raise ValueError("author/upstream checkout differs")
    subprocess.run(
        [*git, "apply", "--reverse", "--check", str(sd35 / "patches/diffusion_nft_upstream.patch")],
        cwd=upstream,
        check=True,
    )
    code_dir = evaluator_scripts(sd35)
    toolkit = sd35 / "baselines/diffusion_nft_sd35_v5/tools"
    sys.path.insert(0, str(toolkit))
    from run_drawbench_paper_rewards import Coordinate, run_generation, run_rescore

    os.environ["PYTHONPATH"] = os.pathsep.join([str(sd35), str(upstream), os.environ.get("PYTHONPATH", "")])
    os.environ.update(DIFFUSION_NFT_OFFLINE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    eval_data = protocol["evaluation"]["datasets"]
    export = json.loads((models / "export_manifest.json").read_bytes())
    if export["step"] != FINAL_STEP:
        raise ValueError("final export missing")
    scorer_assets = {}
    for key, value in sorted(os.environ.items()):
        if key.startswith("DIFFUSION_NFT_") and (key.endswith("_DIR") or key.endswith("_CKPT")):
            if key in {"DIFFUSION_NFT_MEMORY_REPORT_DIR"}:
                continue
            path = Path(value).resolve(strict=True)
            files = (
                [path]
                if path.is_file()
                else sorted(p for p in path.rglob("*") if p.is_file() and ".git" not in p.parts)
            )
            scorer_assets[key] = {str(p.relative_to(path.parent if path.is_file() else path)): digest(p) for p in files}
    versions = {
        name: importlib.metadata.version(name) for name in ("diffusers", "transformers", "torch", "torch-npu", "Pillow")
    }
    protocol.update(
        adapter_source_sha256={p.name: digest(p) for p in code_dir.glob("*.py")},
        scorer_assets=scorer_assets,
        package_versions=versions,
        geneval_success="accuracy (native non-strict binary success)",
        geneval_dense="geneval",
        drawbench_scoring="PickScore during generation; four released rescorers on the saved JPEGs",
        phase7_dtype="fp16 autocast, fp32 VAE",
        backend="Diffusers on Ascend; HCCL",
        scheduler_config_sha256=digest(models / "base/scheduler/scheduler_config.json"),
    )
    means = []
    lineage = {}
    for group, directory_name in [("base_cfg1", "base"), ("student_cfg1", "student")]:
        model = models / directory_name
        files = model_files(model)
        if any(export["files"].get(directory_name + "/" + k) != v for k, v in files.items()):
            raise ValueError(f"{group}: export changed")
        model_hash = json_hash(files)
        lineage[group] = dict(path=str(model), sha256=model_hash)
        coord = Coordinate("pre_rl", group, group, 1.0, None, None, None, model_hash, "base_model")
        source = json_hash([protocol, model_hash])
        for seed in protocol["selected_seeds"]:
            started = time.perf_counter()
            out = run_dir / "pre_rl_baseline" / group / f"seed-{seed}"
            out.mkdir(parents=True, exist_ok=True)
            bound = out / "identity.json"
            identity = dict(source=source, seed=seed, group=group)
            if bound.exists() and json.loads(bound.read_bytes()) != identity:
                raise ValueError(f"pre-RL input identity changed at {out}")
            write_json(bound, identity)
            common = dict(
                upstream_root=upstream,
                base_model=model,
                sample_count=1000,
                full_dataset_samples=1000,
                seed=seed,
                eval_steps=40,
                resolution=512,
                source_id=source,
                world_size=2,
            )
            db = out / "drawbench"
            run_generation(coord, db / "generation", evaluator=code_dir / "evaluation.py", batch_size=8, **common)
            expected = paired["drawbench", seed]
            images = db / "generation/images"
            records = check_rows(db / "generation", expected, images, ["pickscore", "pickscore_normalized"])
            summary = {"pickscore": statistics.mean(r["scores"]["pickscore"] for r in records)}
            for reward, batch in eval_data["drawbench"]["rescore_batch_size_per_rank"].items():
                dest = db / "scores" / reward
                run_rescore(
                    coord,
                    db / "generation",
                    dest,
                    reward,
                    rescorer=code_dir / "rescore_saved_drawbench.py",
                    dataset_file=upstream / "dataset/drawbench/test.txt",
                    generation_batch_size=8,
                    batch_size=batch,
                    **common,
                )
                scored = check_rows(dest, expected, images, [reward])
                for record, match in zip(records, scored, strict=True):
                    if record["image_sha256"] != match["image_sha256"]:
                        raise ValueError("rescore image mismatch")
                    record["scores"].update(match["scores"])
                summary[reward] = statistics.mean(r["scores"][reward] for r in scored)
            for name in ("geneval", "ocr"):
                dest = out / name
                command = [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    "--nproc_per_node=2",
                    str(code_dir / "evaluation.py"),
                    "--model_type",
                    "sd3",
                    "--base_model",
                    str(model),
                    "--local_files_only",
                    "--dataset",
                    name,
                    "--reward",
                    name,
                    "--output_dir",
                    str(dest),
                    "--num_inference_steps",
                    "40",
                    "--resolution",
                    "512",
                    "--guidance_scale",
                    "1",
                    "--mixed_precision",
                    "fp16",
                    "--seed",
                    str(seed),
                    "--batch_size",
                    str(eval_data[name]["batch_size_per_rank"]),
                    "--save_images",
                ]
                subprocess.run(command, check=True, cwd=upstream)
                keys = ["accuracy", "strict_accuracy", "geneval"] if name == "geneval" else ["ocr"]
                scored = check_rows(dest, paired[name, seed], dest / "images", keys)
                if name == "geneval":
                    if any(r["scores"]["accuracy"] not in (0.0, 1.0) for r in scored):
                        raise ValueError("invalid GenEval success")
                    categories = defaultdict(list)
                    for r in scored:
                        categories[r["metadata"]["tag"]].append(r["scores"]["accuracy"])
                    if len(categories) != 6:
                        raise ValueError("missing GenEval categories")
                    write_json(dest / "category_success.json", {k: statistics.mean(v) for k, v in categories.items()})
                    summary["geneval"] = statistics.mean(r["scores"]["accuracy"] for r in scored)
                    write_json(dest / "dense_reward.json", statistics.mean(r["scores"]["geneval"] for r in scored))
                else:
                    summary["ocr"] = statistics.mean(r["scores"]["ocr"] for r in scored)
                records.extend(scored)
            write_json(out / "paired_results.json", records)
            write_json(
                out / "metrics.json", dict(metrics=summary, seconds=time.perf_counter() - started, records=len(records))
            )
            means.append(dict(group=group, seed=seed, **summary))
    with (handoff / "metrics_by_seed.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(means[0]))
        writer.writeheader()
        writer.writerows(means)
    aggregate = {}
    for key in means[0].keys() - {"seed", "group"}:
        groups = {g: [r[key] for r in means if r["group"] == g] for g in lineage}
        aggregate[key] = {g: dict(mean=statistics.mean(a), sample_std=statistics.stdev(a)) for g, a in groups.items()}
        aggregate[key]["student_minus_base"] = statistics.mean(
            s - b for s, b in zip(groups["student_cfg1"], groups["base_cfg1"], strict=True)
        )
    write_json(handoff / "summary.json", aggregate)
    protocol["verified_on_npu"] = True
    (handoff / "evaluation_protocol.yaml").write_text(yaml.safe_dump(protocol, sort_keys=False))
    return lineage


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sd35", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    args = cli.parse_args()
    run_dir = args.run.resolve(strict=True)
    with (run_dir / ".pre_rl.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(run_dir, args.sd35.resolve(strict=True), run_dir / "models")
