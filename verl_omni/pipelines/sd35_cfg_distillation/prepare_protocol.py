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

"""Freeze GuidanceNFT's released row order, replicate identities and sample seeds."""

import argparse
import collections
import hashlib
import json
import tempfile
from pathlib import Path

import yaml

PUBLIC_SHA = {
    "drawbench": "9006b98feabb94b28a2bc0c88de42fd4f31a9ec3c2a19e308a02c5385b7172f0",
    "geneval": "cec4b24b9fee7bac21c8f787054ecc8dc9ff831674037713a4cd35e0f0a74a28",
    "ocr": "4dd8caf3ab6ade73bd376c7d14c6ca49b6eacfb1bd321e22c40714ae4a98d4dc",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(sd35, output):
    config = yaml.safe_load(Path(__file__).with_name("experiment.yaml").read_text())["pre_rl_baseline"]
    matrix = sd35 / "baselines/diffusion_nft_sd35_v5/config/four_family_three_seed_seven_reward_eval.json"
    manifest = json.loads(matrix.read_bytes())
    rows = []
    for name, spec in manifest["evaluation"]["datasets"].items():
        path = sd35 / spec["dataset_file"]
        if digest(path) != PUBLIC_SHA[name] or digest(path) != spec["dataset_sha256"]:
            raise ValueError(f"{name}: dataset SHA mismatch")
        counts = collections.Counter()
        ids = {}
        lines = path.read_text().splitlines()
        if len(lines) != config["datasets"][name]["images_per_seed"]:
            raise ValueError(f"{name}: row count mismatch")
        for i, line in enumerate(lines):
            meta = json.loads(line) if name == "geneval" else {}
            prompt = meta["prompt"] if meta else line.strip()
            key = (prompt, json.dumps(meta, sort_keys=True))
            prompt_id = ids.setdefault(key, len(ids))
            for seed in config["seeds"]:
                rows.append(
                    dict(
                        dataset=name,
                        sample_id=i,
                        seed=seed,
                        sample_seed=(seed + i) % (2**63 - 1),
                        prompt_id=prompt_id,
                        replicate_id=counts[key],
                        prompt=prompt,
                        metadata=meta,
                    )
                )
            counts[key] += 1
        if set(counts.values()) != {dict(drawbench=5, geneval=4, ocr=1)[name]}:
            raise ValueError(f"{name}: replicate mismatch")
    if len(rows) != 8460:
        raise ValueError("missing datasets")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=output, delete=False) as tmp:
        for row in rows:
            tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
    mapping = output / "paired_samples.jsonl"
    candidate = Path(tmp.name)
    if mapping.exists() and digest(mapping) != digest(candidate):
        candidate.unlink()
        raise ValueError("existing paired samples differ from public protocol")
    candidate.replace(mapping)
    protocol = dict(
        guidancenft_commit="5e55702d3705ca3fad5f3d1c852eeb4fdc4d35fe",
        diffusion_nft_commit=(sd35 / "baselines/diffusion_nft/UPSTREAM_COMMIT.txt").read_text().strip(),
        patch_sha256=digest(sd35 / "patches/diffusion_nft_upstream.patch"),
        manifest_sha256=digest(matrix),
        dataset_sha256=PUBLIC_SHA,
        base=manifest["base_model"],
        evaluation=manifest["evaluation"],
        selected_seeds=config["seeds"],
        groups=config["groups"],
        guidance_scale=1,
        sample_map_sha256=digest(mapping),
        sampler="StableDiffusion3Pipeline.__call__ with base revision scheduler; no evaluator scheduler replacement",
        verified_on_npu=False,
    )
    target = output / "evaluation_protocol.yaml"
    if target.exists():
        existing = yaml.safe_load(target.read_text())
        if any(existing.get(k) != v for k, v in protocol.items() if k != "verified_on_npu"):
            raise ValueError("existing evaluation protocol belongs to different inputs")
    else:
        target.write_text(yaml.safe_dump(protocol, sort_keys=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("sd35", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.sd35, args.output)
