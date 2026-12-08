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

"""Audit formal output from disk and render training, COCO and Step 0 summaries."""

import argparse
import csv
import json
from pathlib import Path

import yaml

from .evaluate_coco import verify_group
from .metrics import METRICS, score
from .prepare_protocol import digest
from .run_inputs import CONFIG, FINAL_STEP, TRAIN_STATES, json_hash, manifest, model_files, read_best, write_json


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def audit_training(run, root):
    from verl_omni.utils.dataset.offline_distill_dataset import OfflineDistillDataset

    completed = read(root / "complete.json")
    check(
        (completed["step"], completed["states"], completed["identity"]["smoke"]) == (FINAL_STEP, TRAIN_STATES, False),
        "formal training incomplete",
    )
    byte_count = 0
    for split in ("train", "val"):
        rows, _ = manifest(run, "distill_" + split)
        directory = run / "trajectories" / split
        data = OfflineDistillDataset(directory, rows, split, read(directory / "generation.json"))
        check(len(data) == 40 * len(rows), f"trajectory count for {split}")
        data.close()
        byte_count += sum(p.stat().st_size for p in directory.glob("shard-*/*"))
    updates = []
    for step in range(1, FINAL_STEP + 1):
        record = read(root / "metrics" / f"step-{step:04d}.json")
        check(
            (record["step"], record["states"], record["consumed"])
            == (step, 96 if step == FINAL_STEP else 128, min(step * 128, TRAIN_STATES)),
            "training progress differs",
        )
        updates.append(record)
    for step in [*range(250, FINAL_STEP, 250), FINAL_STEP]:
        path = root / "checkpoints" / f"step-{step:04d}"
        receipt = read(path / "complete.json")
        check(receipt["step"] == step and receipt["identity"] == completed["identity"], "checkpoint identity")
        for name, hashed in receipt["files"].items():
            check(digest(path / name) == hashed, f"checkpoint checksum {path / name}")
    diagnostics, generation = [], []
    for step in [*range(0, FINAL_STEP, 50), FINAL_STEP]:
        directory = root / "validation" / f"step-{step:04d}"
        vel = read(directory / "velocity.json")
        check(
            vel["states"] == (20000 if step == FINAL_STEP else 2000)
            and vel["subset_states"] == 2000
            and len(vel["timesteps"]) == 40
            and vel["step"] == step,
            "velocity validation count",
        )
        diagnostics.append(vel)
        if step != FINAL_STEP:
            gen = read(directory / "generation.json")
            check(len(gen["rows"]) == 200 and gen["step"] == step, "image validation count")
            for row in gen["rows"]:
                check(
                    digest(directory / (row["sample_id"] + ".png")) == row["image_sha256"], "validation image changed"
                )
            generation.append(gen)
    return updates, diagnostics, generation, byte_count


def report(run):
    readiness = run / "device-readiness.json"
    if readiness.is_file():
        devices = read(readiness)
        check(
            devices["device_type"] == "npu" and devices["tensor_results"] == [2] * CONFIG["npu_count"],
            "8-NPU preflight missing",
        )
    else:
        env = read(run / "container-environment.json")
        check(
            env["scope"] == "container" and env["probes"] and all(p["returncode"] == 0 for p in env["probes"]),
            "8-NPU preflight missing",
        )
    handoff = run / "rl_handoff"
    lineage = read(handoff / "lineage.json")
    for group, info in lineage["groups"].items():
        check(json_hash(model_files(Path(info["path"]))) == info["sha256"], f"{group} model checksum")
    best = read_best(run, lineage["groups"]["base"]["sha256"])
    selected = read(run / "cfg_search/cfg_search_results.json")
    rows, _ = manifest(run, "cfg_search")
    for scale in CONFIG["cfg_search"]["scales"]:
        group = run / "cfg_search" / f"cfg-{scale:g}"
        verify_group(group, rows, read(group / "generation.json"))
    updates, _, _, byte_count = audit_training(run, run / "training")
    rows, _ = manifest(run, "final_eval")
    table = []
    for size in (512, 1024):
        for name in CONFIG["final_evaluation"]["groups"]:
            group = run / "final_evaluation" / str(size) / name
            result = read(group / "metrics.json")
            check(
                result["count"] == 5000
                and result["protocol"] == selected["evaluation_protocol"]
                and result["paired_scores_sha256"] == digest(group / "paired_scores.json"),
                "COCO metrics checksum",
            )
            verify_group(group, rows, result["identity"])
            table.append(
                dict(
                    resolution=size,
                    group=name,
                    **result["raw"],
                    score=score(result["raw"], selected["bounds"])[1],
                    images_per_wall_second=result["images_per_wall_second"],
                    sum_request_s=result["total_request_seconds"],
                    sum_denoise_s=result["total_denoise_seconds"],
                )
            )
    dest = run / "report"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = [
        "# SD3.5-Medium 固定 CFG LoRA 蒸馏",
        "",
        f"五组搜索共 25,000 张，最佳 CFG 为 {best:g}。",
        f"训练采集 9,500 条，验证采集 500 条，分片共 {byte_count:,} 字节。训练共 2,969 次更新、380,000 个状态。",
        f"训练更新耗时合计 {sum(r['update_seconds'] for r in updates):.1f} 秒。12 个 checkpoint 已逐文件核验。",
        "",
        "## COCO 评价",
        "",
        "| 分辨率 | 模型 | FID | Precision | Recall | CLIPScore | PickScore | 综合分 | 图/秒 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table:
        numbers = " | ".join(f"{row[key]:.5f}" for key in (*METRICS, "score", "images_per_wall_second"))
        lines.append(f"| {row['resolution']} | {row['group']} | {numbers} |")
    lines += [
        "",
        "综合分沿用 512 搜索边界。吞吐分母从组内首次请求至末次返回，涵盖续跑跨越的间隔。"
        "同步 denoise 和请求累计耗时见 metrics.csv。",
        "",
        "## RL Step 0",
        "",
    ]
    protocol = (
        yaml.safe_load((handoff / "evaluation_protocol.yaml").read_text())
        if (handoff / "evaluation_protocol.yaml").exists()
        else {}
    )
    phase7 = protocol.get("verified_on_npu") is True
    if phase7:
        mapped = [json.loads(line) for line in (handoff / "paired_samples.jsonl").read_text().splitlines()]
        check(digest(handoff / "paired_samples.jsonl") == protocol["sample_map_sha256"], "sample map changed")
        for group in ("base_cfg1", "student_cfg1"):
            for seed in (42, 123):
                directory = run / "pre_rl_baseline" / group / f"seed-{seed}"
                results = read(directory / "paired_results.json")
                expected = {(r["dataset"], r["sample_id"]): r for r in mapped if r["seed"] == seed}
                check(len(results) == len(expected) == 4230, "missing benchmark rows")
                for r in results:
                    pair = expected.pop((r["dataset"], r["sample_id"]))
                    check(
                        all(r[k] == v for k, v in pair.items()) and digest(Path(r["image_path"])) == r["image_sha256"],
                        "benchmark pairing or image changed",
                    )
        with (handoff / "metrics_by_seed.csv").open() as f:
            seeds = list(csv.DictReader(f))
        check(len(seeds) == 4, "missing seed-level results")
        summary = read(handoff / "summary.json")
        check(len(summary) == 7, "missing headline metrics")
        lines += [
            "已核验两模型两 seed 共 16,920 张。分 seed 结果见 ../rl_handoff/metrics_by_seed.csv。",
            "",
            "| 指标 | Base 均值 ± 样本标准差 | Student 均值 ± 样本标准差 | Student − Base |",
            "|---|---:|---:|---:|",
        ]
        for key, m in sorted(summary.items()):
            b, s = m["base_cfg1"], m["student_cfg1"]
            lines.append(
                f"| {key} | {b['mean']:.5f} ± {b['sample_std']:.5f} | "
                f"{s['mean']:.5f} ± {s['sample_std']:.5f} | {m['student_minus_base']:.5f} |"
            )
    else:
        lines.append("公开协议评价尚未通过完整核验。")
    (dest / "EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n")
    lineage["actual_evaluations"] = {"coco": str(run / "final_evaluation/scores.json")}
    if phase7:
        lineage["actual_evaluations"]["guidancenft"] = str(handoff / "metrics_by_seed.csv")
    write_json(handoff / "lineage.json", lineage)
    write_json(
        dest / "audit.json",
        dict(
            cfg_images=25000,
            trajectories=10000,
            states=TRAIN_STATES,
            updates=FINAL_STEP,
            checkpoints=12,
            validation_images=12000,
            final_images=30000,
            phase7="PASSED" if phase7 else "PENDING",
            phase7_images=16920 if phase7 else None,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    report(cli.parse_args().run.resolve(strict=True))
