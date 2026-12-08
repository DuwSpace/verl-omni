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

"""Prepare fixed COCO manifests from the original train/val2017 caption JSON."""

import argparse
import hashlib
import json
import random
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml

from .prepare_protocol import digest


def choose_rows(doc, partition, sizes, root, seed):
    images = {r["id"]: r["file_name"] for r in doc["images"]}
    if len(images) != len(doc["images"]):
        raise ValueError("duplicate COCO image ID")
    captions = defaultdict(list)
    seen = set()
    for row in doc["annotations"]:
        if row["id"] in seen or row["image_id"] not in images or not row["caption"].strip():
            raise ValueError("invalid or duplicate caption annotation")
        seen.add(row["id"])
        captions[row["image_id"]].append(row)
    if captions.keys() != images.keys():
        raise ValueError("missing captions")
    ids = sorted(images)
    random.Random(seed).shuffle(ids)
    if len(ids) < sum(sizes.values()):
        raise ValueError("insufficient COCO images")
    offset = 0
    for split, size in sizes.items():
        rows = []
        for image_id in ids[offset : offset + size]:
            sample_id = f"{partition}-{image_id:012d}"
            entropy = hashlib.sha256(f"{seed}/{sample_id}".encode()).digest()
            choices = sorted(captions[image_id], key=lambda r: r["id"])
            caption = choices[int.from_bytes(entropy[:8], "big") % len(choices)]
            relative = Path(partition) / images[image_id]
            if relative.parent != Path(partition) or not (root / relative).is_file():
                raise ValueError(f"invalid or missing COCO image {relative}")
            rows.append(
                dict(
                    image_id=image_id,
                    caption_id=caption["id"],
                    prompt=caption["caption"],
                    seed=int.from_bytes(entropy[8:16], "big") >> 1,
                    split=split,
                    sample_id=sample_id,
                    image_path=str(relative),
                )
            )
        offset += size
        yield split, rows


def prepare(root, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    config = Path(__file__).with_name("experiment.yaml")
    experiment = yaml.safe_load(config.read_text())
    data = experiment["data"]
    plans = {
        "train2017": {
            "cfg_search": data["cfg_search_prompts"],
            "distill_train": data["train_trajectories"],
            "distill_val": data["validation_trajectories"],
        },
        "val2017": {"final_eval": data["final_evaluation_prompts"]},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "manifests"
        stage.mkdir()
        identity = {"config_sha256": digest(config), "annotations": {}, "files": {}}
        for partition, sizes in plans.items():
            path = root / "annotations" / f"captions_{partition}.json"
            identity["annotations"][partition] = digest(path)
            doc = json.loads(path.read_bytes())
            if len(doc["images"]) != {"train2017": 118287, "val2017": 5000}[partition]:
                raise ValueError(f"incomplete {partition} annotation file")
            for split, rows in choose_rows(doc, partition, sizes, root, data["global_seed"]):
                pq.write_table(pa.Table.from_pylist(rows), stage / f"{split}.parquet")
                if split == "distill_val":
                    ids = [r["sample_id"] for r in rows]
                    for label, count in [
                        ("generation", experiment["validation"]["num_generation_prompts"]),
                        ("velocity", 50),
                    ]:
                        (stage / f"{label}_val_ids.json").write_text(json.dumps(ids[:count]))
        identity["files"] = {p.name: digest(p) for p in sorted(stage.iterdir())}
        (stage / "identity.json").write_text(json.dumps(identity, indent=2))
        if output.exists():
            if json.loads((output / "identity.json").read_bytes()) != identity or any(
                digest(output / k) != v for k, v in identity["files"].items()
            ):
                raise ValueError("existing manifest set differs or is damaged")
        else:
            stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("coco", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    prepare(args.coco, args.output)
