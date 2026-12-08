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

"""Supplement the live ascending eight-replica collector with another eight replicas."""

import argparse
import fcntl
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from . import generate
from .run_inputs import (
    CONFIG,
    CONFIG_PATH,
    digest,
    json_hash,
    manifest,
    model_files,
    read_best,
    source_commit,
    write_json,
)

RUN = Path(os.environ.get("OUTPUT_DIR", "/output"))
ROOT = RUN / "trajectories"
AUX = RUN / "extra-collection"
BATCH = CONFIG["collection"]["trajectories_per_shard"]
WIDTH = CONFIG["npu_count"]


def collect_tail(engine, directory, rows, identity, split, rank, *, physical):
    from verl_omni.utils.dataset.offline_distill_dataset import write_shard

    # The primary works from the front in each rank's lane, including validation last.
    # Keep at least two unpublished training shards ahead of its write cursor.
    train = ROOT / "train"
    train_count = CONFIG["data"]["train_trajectories"]
    train_shards = (train_count + BATCH - 1) // BATCH

    def has_margin(shard):
        limit = shard if split == "train" else train_shards
        return sum(not (train / f"shard-{i:05d}").exists() for i in range(rank, limit, WIDTH)) >= 2

    count = (len(rows) + BATCH - 1) // BATCH
    stage = AUX / "staging" / split
    stage.mkdir(parents=True, exist_ok=True)
    for shard in reversed(range(rank, count, WIDTH)):
        dest = directory / f"shard-{shard:05d}"
        if dest.exists():
            continue
        if not has_margin(shard):
            break
        staged = stage / dest.name
        members = rows[shard * BATCH : (shard + 1) * BATCH]
        if not staged.exists():
            write_shard(
                staged,
                members,
                (generate.trajectory(engine, row, identity, split) for row in members),
                split,
                identity,
                identity["latent_shape"],
            )
        record = json.loads((staged / "index.json").read_bytes())
        if (
            record["identity"] != identity
            or record["rows"] != members
            or digest(staged / "data.safetensors") != record["sha256"]
        ):
            raise ValueError(f"Invalid auxiliary shard {staged}")
        if dest.exists() or not has_margin(shard):
            break
        staged.rename(dest)
        event = dict(
            utc=datetime.now(UTC).isoformat(),
            split=split,
            shard=shard,
            physical_npu=physical,
            count=len(members),
            sha256=record["sha256"],
        )
        with (AUX / f"replica-{rank}.jsonl").open("a") as log:
            log.write(json.dumps(event) + "\n")
        print("EXTRA_PUBLISHED", event, flush=True)


def worker(job):
    job, physical = job
    return generate.worker(job, collect_fn=partial(collect_tail, physical=physical))


def main(selected, physical, primary):
    model = Path(os.environ.get("MODEL_PATH", "/model"))
    base = json_hash(model_files(model))
    cfg = read_best(RUN, base)
    groups = []
    for split in ("val", "train"):
        directory = ROOT / split
        identity = json.loads((directory / "generation.json").read_bytes())
        rows, sha = manifest(RUN, "distill_" + split)
        if (
            identity["manifest_sha256"],
            identity["model_sha256"],
            identity["code_commit"],
            identity["cfg"],
            identity["config_sha256"],
            identity["steps"],
            identity["smoke"],
            identity["replicas"],
        ) != (sha, base, source_commit(), cfg, digest(CONFIG_PATH), 40, False, WIDTH):
            raise ValueError(f"Collector input mismatch for {split}")
        groups.append((directory, rows, identity, split))
    write_json(
        AUX / "pool.json",
        dict(
            primary_physical=primary,
            extra_physical=physical,
            extra_logical=selected,
            source_commit=source_commit(),
            scheduler_sha256=digest(Path(__file__)),
            base_sha256=base,
            cfg=cfg,
            replicas_per_pool=WIDTH,
        ),
    )
    print("EXTRA_START", physical, selected, flush=True)
    jobs = [(r, str(logical), model, groups) for r, logical in enumerate(selected)]
    with ProcessPoolExecutor(max_workers=WIDTH, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        list(pool.map(worker, zip(jobs, physical, strict=True)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logical", type=int, nargs=WIDTH, required=True)
    parser.add_argument("--physical", type=int, nargs=WIDTH, required=True)
    parser.add_argument("--primary-physical", type=int, nargs=WIDTH, required=True)
    args = parser.parse_args()
    for pool in (args.logical, args.physical, args.primary_physical):
        if min(pool) < 0 or len(set(pool)) != WIDTH:
            parser.error("each pool must contain distinct nonnegative device IDs")
    if set(args.primary_physical) & set(args.physical):
        parser.error("primary and supplemental physical devices overlap")
    AUX.mkdir(exist_ok=True)
    with (AUX / ".pool.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.logical, args.physical, args.primary_physical)
