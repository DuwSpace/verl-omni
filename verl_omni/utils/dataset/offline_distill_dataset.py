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

"""State-level random access over atomic, provenance-bound trajectory shards."""

import hashlib
import json
import tempfile
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path

import numpy as np


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def update_indices(size, seed, rank, world, global_batch, completed=0):
    if size % world or global_batch % world or not 0 <= rank < world:
        raise ValueError("unequal DP batch")
    if not 0 <= completed <= (size + global_batch - 1) // global_batch:
        raise ValueError("invalid optimizer progress")
    order = np.random.Generator(np.random.PCG64(seed)).permutation(size)
    for start in range(completed * global_batch, size, global_batch):
        yield order[start : start + global_batch][rank::world]


def validate_tensors(data, split, latent_shape):
    import torch

    shapes = dict(
        latents=(40, *latent_shape),
        teacher_noise_pred=(40, *latent_shape),
        timesteps=(40,),
        sigmas=(41,),
        final_latent=tuple(latent_shape),
    )
    if split == "val":
        shapes["conditional_noise_pred"] = shapes["latents"]
    elif split != "train":
        raise ValueError("unknown split")
    if set(data) != set(shapes) | {"prompt_embeds", "pooled_prompt_embeds"}:
        raise ValueError("trajectory fields mismatch")
    if data["prompt_embeds"].ndim != 2 or data["pooled_prompt_embeds"].ndim != 1:
        raise ValueError("embedding shape mismatch")
    for k, t in data.items():
        dtype = torch.float32 if k in ("timesteps", "sigmas") else torch.bfloat16
        if k in shapes and tuple(t.shape) != shapes[k]:
            raise ValueError(f"{k}: shape mismatch")
        if t.device.type != "cpu" or t.dtype != dtype or not t.numel() or not torch.isfinite(t).all():
            raise ValueError(f"{k}: invalid storage")


def write_shard(dest, rows, tensors, split, identity, latent_shape):
    """Publish one directory containing safetensors and its verified row mapping."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    dest = Path(dest)
    rows = list(rows)
    ids = [r["sample_id"] for r in rows]
    if not 1 <= len(rows) <= 64 or len(set(ids)) != len(ids):
        raise ValueError("invalid shard membership")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "shard"
        stage.mkdir()
        data = []
        for row, t in zip(rows, tensors, strict=True):
            if t[0] != row["sample_id"]:
                raise ValueError("trajectory request mismatch")
            validate_tensors(t[1], split, latent_shape)
            data.append(t[1])
        path = stage / "data.safetensors"
        save_file({k: torch.stack([d[k] for d in data]) for k in data[0]}, str(path))
        with safe_open(str(path), framework="pt") as handle:
            for i, expected in enumerate(data):
                for key, value in expected.items():
                    if not torch.equal(handle.get_slice(key)[i], value):
                        raise OSError(f"shard round trip failed for {key}")
        record = dict(schema=1, split=split, identity=identity, rows=rows, sha256=file_sha(path))
        (stage / "index.json").write_text(json.dumps(record, indent=2))
        stage.rename(dest)


class OfflineDistillDataset:
    def __init__(self, root, expected_rows, split, identity, cache_size=4):
        self.root = Path(root)
        self.rows = []
        self.cache_size = cache_size
        self.cache = OrderedDict()
        if cache_size < 1:
            raise ValueError("cache_size must be positive")
        observed = []
        for shard in sorted(self.root.glob("shard-*")):
            index = json.loads((shard / "index.json").read_bytes())
            path = shard / "data.safetensors"
            if (index["schema"], index["split"], index["identity"]) != (1, split, identity) or file_sha(path) != index[
                "sha256"
            ]:
                raise ValueError(f"invalid shard {shard}")
            for i, row in enumerate(index["rows"]):
                observed.append(row)
                self.rows.append((path, i, row["sample_id"]))
        if observed != list(expected_rows) or len({r["sample_id"] for r in observed}) != len(observed):
            raise ValueError("shard index does not match source manifest")

    def __len__(self):
        return 40 * len(self.rows)

    def __getitem__(self, index):
        from safetensors import safe_open

        if not 0 <= index < len(self):
            raise IndexError(index)
        traj, step = divmod(index, 40)
        path, row, sample_id = self.rows[traj]
        if path not in self.cache:
            if len(self.cache) == self.cache_size:
                self.cache.popitem(last=False)[1][0].close()
            stack = ExitStack()
            handle = stack.enter_context(safe_open(str(path), framework="pt"))
            self.cache[path] = stack, handle
        self.cache.move_to_end(path)
        handle = self.cache[path][1]
        item = {
            k: handle.get_slice(k)[row, step]
            for k in ("latents", "teacher_noise_pred", "timesteps", "conditional_noise_pred")
            if k in handle.keys()
        }
        for k in ("prompt_embeds", "pooled_prompt_embeds"):
            item[k] = handle.get_slice(k)[row]
        return dict(item, sample_id=sample_id, step_index=step)

    def close(self):
        for stack, _ in self.cache.values():
            stack.close()
        self.cache.clear()
