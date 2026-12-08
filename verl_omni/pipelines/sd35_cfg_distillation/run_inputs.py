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

"""Bind experiment inputs and outputs across generation, scoring and collection."""

import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import yaml

from .prepare_protocol import digest

CONFIG_PATH = Path(__file__).with_name("experiment.yaml")
CONFIG = yaml.safe_load(CONFIG_PATH.read_text())


TRAIN_STATES = CONFIG["data"]["train_trajectories"] * CONFIG["generation"]["num_inference_steps"]
FINAL_STEP = math.ceil(TRAIN_STATES / CONFIG["training"]["global_batch_size"])
SMOKE_STATES = 224


def source_commit():
    # A linked worktree's .git file can point outside its read-only container mount.
    commit = os.environ.get("CFG_DISTILL_SOURCE_COMMIT")
    if commit is None:
        repo = Path(__file__).resolve().parents[3]
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("invalid source commit")
    return commit


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, allow_nan=False)
    os.replace(tmp.name, path)


def manifest(run, split):
    import pyarrow.parquet as pq

    root = run / "manifests"
    identity = json.loads((root / "identity.json").read_bytes())
    path = root / f"{split}.parquet"
    if digest(CONFIG_PATH) != identity["config_sha256"] or digest(path) != identity["files"][path.name]:
        raise ValueError(f"manifest or config fingerprint differs for {split}")
    rows = pq.read_table(path).to_pylist()
    count_key = {
        "cfg_search": "cfg_search_prompts",
        "distill_train": "train_trajectories",
        "distill_val": "validation_trajectories",
        "final_eval": "final_evaluation_prompts",
    }[split]
    if len(rows) != CONFIG["data"][count_key] or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError(f"duplicate or missing samples in {split}")
    return rows, digest(path)


def model_files(model):
    index = model / "model_index.json"
    files = {"model_index.json": digest(index)}
    for name, component in json.loads(index.read_bytes()).items():
        if name.startswith("_") or not isinstance(component, list) or component[0] is None:
            continue
        directory = model / name
        entries = sorted(p for p in directory.rglob("*") if p.is_file())
        if not entries:
            raise ValueError(f"missing component {name} at {model}")
        files.update({p.relative_to(model).as_posix(): digest(p) for p in entries})
    return files


def read_best(run, base_hash):
    from .metrics import select

    record = json.loads((run / "cfg_search/cfg_search_results.json").read_bytes())
    _, manifest_hash = manifest(run, "cfg_search")
    scales = CONFIG["cfg_search"]["scales"]
    if (record["model_sha256"], record["manifest_sha256"], record["config_sha256"]) != (
        base_hash,
        manifest_hash,
        digest(CONFIG_PATH),
    ):
        raise ValueError("CFG selection belongs to different inputs")
    table = {}
    for scale in scales:
        group = run / "cfg_search" / f"cfg-{scale:g}"
        metrics_file = group / "metrics.json"
        if digest(metrics_file) != record["metrics_sha256"][str(scale)]:
            raise ValueError("CFG search metrics changed")
        metrics = json.loads(metrics_file.read_bytes())
        if metrics["count"] != CONFIG["cfg_search"]["prompts_per_scale"]:
            raise ValueError("incomplete CFG search metrics")
        table[scale] = metrics["raw"]
    expected = json.loads(json.dumps(select(table, scales)))
    if any(record[key] != value for key, value in expected.items()):
        raise ValueError("CFG selection or frozen normalization differs from raw results")
    return expected["best_cfg"]
