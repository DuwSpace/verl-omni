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

"""Eight-way COCO scoring from the frozen AGD, CLIP and PickScore weights."""

import json
import multiprocessing as mp
import os
import tempfile
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


def bind(rank):
    import torch_npu  # noqa: F401 (register Ascend backend)

    torch.npu.set_device(rank)
    torch.npu.conv.allow_hf32 = False
    torch.npu.matmul.allow_hf32 = False
    torch.set_num_threads(2)
    return f"npu:{rank}"


def decoded_batches(paths, size, batch_size):
    from .evaluate_coco import load_image

    # Keep decoding the next two batches while the NPU runs the current one.
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = deque()
        batches = iter(range(0, len(paths), batch_size))

        def enqueue():
            offset = next(batches, None)
            if offset is not None:
                pending.append([pool.submit(load_image, path, size) for path in paths[offset : offset + batch_size]])

        enqueue()
        enqueue()
        while pending:
            decoded = [f.result() for f in pending.popleft()]
            enqueue()
            yield decoded


def inception_batch(model, images, device):
    rgb = np.stack([np.asarray(image) for image in images])
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous().to(device, torch.float32)
    return model(x).cpu().numpy()


def paired_batch(model, tokens, pixels, kind):
    import torch.nn.functional as F

    def unit(features):
        if not torch.is_tensor(features):
            features = features.pooler_output
        return F.normalize(features.float(), dim=-1)

    cosine = (unit(model.get_image_features(pixel_values=pixels)) * unit(model.get_text_features(**tokens))).sum(-1)
    scores = 100 * cosine.clamp_min(0) if kind == "clip" else model.logit_scale.float().exp() * cosine
    return scores.cpu().numpy()


@lru_cache(maxsize=1)
def scoring_models(inception, clip, pick, processor, device):
    from transformers import AutoModel, AutoProcessor

    from .inception_npu import inception_graph

    net = inception_graph(inception).to(device)
    models = [AutoModel.from_pretrained(p, local_files_only=True).to(device).eval() for p in (clip, pick)]
    processors = [AutoProcessor.from_pretrained(p, local_files_only=True) for p in (clip, processor)]
    return net, models, processors


@torch.inference_mode()
def worker(rank, args, real, fake, prompts, size, directory, ref_cache):
    from .prepare_protocol import digest

    device = bind(rank)
    indices = np.arange(rank, len(fake), 8)
    images = [fake[i] for i in indices]
    texts = [prompts[i] for i in indices]
    net, models, processors = scoring_models(args.inception, args.clip, args.pick, args.pick_processor, device)
    ref_path = ref_cache / f"rank-{rank}.npy"
    checksum = ref_path.with_suffix(".sha256")
    if not checksum.exists() or not ref_path.exists() or digest(ref_path) != checksum.read_text():
        ref = np.concatenate(
            [
                inception_batch(net, imgs, device)
                for imgs in decoded_batches([real[i] for i in indices], size, args.batch_size)
            ]
        )
        with tempfile.NamedTemporaryFile(dir=ref_cache, delete=False) as f:
            np.save(f, ref, allow_pickle=False)
        os.replace(f.name, ref_path)
        checksum.write_text(digest(ref_path))
    shared = processors[0].image_processor.to_dict() == processors[1].image_processor.to_dict()

    def prepare(images, offset):
        pixels = [processors[0](images=images, return_tensors="pt").pixel_values]
        pixels.append(pixels[0] if shared else processors[1](images=images, return_tensors="pt").pixel_values)
        tokens = [
            proc(
                text=texts[offset : offset + len(images)],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            )
            for proc in processors
        ]
        return images, pixels, tokens

    def prepared_batches():
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = None
            for j, imgs in enumerate(decoded_batches(images, None, args.batch_size)):
                following = pool.submit(prepare, imgs, j * args.batch_size)
                if pending is not None:
                    yield pending.result()
                pending = following
            if pending is not None:
                yield pending.result()

    results = [[], [], []]
    for imgs, pixels, tokens in prepared_batches():
        if any(im.size != (size, size) for im in imgs):
            raise ValueError("unexpected generated image size")
        results[0].append(inception_batch(net, imgs, device))
        for j, kind in enumerate(("clip", "pick")):
            results[j + 1].append(paired_batch(models[j], tokens[j].to(device), pixels[j].to(device), kind))
    pred, clip, pick = [np.concatenate(blocks) for blocks in results]
    if pred.shape != (len(indices), 2048) or not all(np.isfinite(x).all() for x in (pred, clip, pick)):
        raise ValueError("invalid NPU score shard")
    np.savez(directory / f"rank-{rank}.npz", indices=indices, pred=pred, clip=clip, pick=pick)
    print(f"NPU {rank}: scored {len(indices)} images", flush=True)


def distances(u, v):
    def compute(a, b):
        return ((a * a).sum(1)[:, None] - 2 * (a @ b.T) + (b * b).sum(1)).clamp_min_(0)

    result = compute(u.half(), v.half()).float()
    if not torch.isfinite(result).all():
        result = compute(u, v)
    return result


@torch.inference_mode()
def distribution_metrics(ref, pred, device):
    r = torch.from_numpy(ref).to(device)
    p = torch.from_numpy(pred).to(device)
    # AGD includes the sample itself when partitioning at zero-based index k=3.
    radii = [distances(a, a).topk(4, largest=False).values[:, -1] for a in (r, p)]
    cross = distances(r, p)
    precision = (cross <= radii[0][:, None]).any(dim=0).float().mean().item()
    recall = (cross <= radii[1]).any(dim=1).float().mean().item()
    # For covariance factors A A^T and B B^T, the Bures cross trace equals
    # the nuclear norm of A^T B. Avoid an eigensolver that dispatches to CPU.
    delta = r.mean(0) - p.mean(0)
    centered = [(x - x.mean(0)) / (len(x) - 1) ** 0.5 for x in (r, p)]
    if len(r) <= r.shape[1]:
        overlap = centered[0] @ centered[1].T
    else:
        factors = []
        for x in centered:
            u, s, _ = torch.linalg.svd(x.T @ x, full_matrices=False)
            factors.append(u * s.sqrt())
        overlap = factors[0].T @ factors[1]
    fid = delta.square().sum() + sum(x.square().sum() for x in centered) - 2 * torch.linalg.svdvals(overlap).sum()
    return dict(fid=fid.item(), precision=precision, recall=recall)


_executors = {}
_executor_lock = threading.Lock()


def launch_rank(rank, args, directory, cache):
    job = json.loads((directory / "inputs.json").read_text())
    worker(
        rank,
        args,
        [Path(p) for p in job["real"]],
        [Path(p) for p in job["fake"]],
        job["prompts"],
        job["size"],
        directory,
        cache,
    )


def executor(rank):
    with _executor_lock:
        if rank not in _executors:
            _executors[rank] = ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"))
        return _executors[rank]


@torch.inference_mode()
def group_statistics(rank, directory):
    device = bind(rank)
    stats = {}
    for kind in ("ref", "pred"):
        full = torch.from_numpy(np.load(directory / (kind + ".npy"))).to(device)
        shard = full[rank::8].contiguous()
        centered = shard - full.mean(0)
        stats[kind + "_cov"] = (centered.T @ centered / (len(full) - 1)).cpu().numpy()
        stats[kind + "_sum"] = shard.sum(0).cpu().numpy()
        radii = distances(shard, full).topk(4, largest=False).values[:, -1]
        other = "pred" if kind == "ref" else "ref"
        targets = torch.from_numpy(np.load(directory / (other + ".npy"))).to(device)
        stats[kind + "_covered"] = (distances(shard, targets) <= radii[:, None]).any(0).cpu().numpy()
    np.savez(directory / f"stats-{rank}.npz", **stats)


@torch.inference_mode()
def covariance_factor(rank, kind, directory):
    device = bind(rank)
    cov = torch.zeros((2048, 2048), device=device)
    for part in range(8):
        with np.load(directory / f"stats-{part}.npz") as z:
            cov += torch.from_numpy(z[kind + "_cov"]).to(device)
    u, s, _ = torch.linalg.svd(cov, full_matrices=False)
    np.save(directory / (kind + "_factor.npy"), (u * s.sqrt()).cpu().numpy())
    return cov.diag().sum().item()


@torch.inference_mode()
def merge_statistics(directory, traces, n):
    device = bind(2)
    sums = {}
    coverage = {}
    for kind in ("ref", "pred"):
        sums[kind] = torch.zeros(2048, device=device)
        coverage[kind] = torch.zeros(n, device=device, dtype=torch.bool)
    for rank in range(8):
        with np.load(directory / f"stats-{rank}.npz") as z:
            for kind in ("ref", "pred"):
                sums[kind] += torch.from_numpy(z[kind + "_sum"]).to(device)
                coverage[kind] |= torch.from_numpy(z[kind + "_covered"]).to(device)
    left, right = [torch.from_numpy(np.load(directory / (k + "_factor.npy"))).to(device) for k in ("ref", "pred")]
    overlap = torch.linalg.svdvals(left.T @ right).sum()
    fid = ((sums["ref"] - sums["pred"]) / n).square().sum() + sum(traces) - 2 * overlap
    return dict(
        fid=fid.item(), precision=coverage["ref"].float().mean().item(), recall=coverage["pred"].float().mean().item()
    )


def score_group(args, real, fake, prompts, size, cache_key):
    if len(real) != len(fake) or len(prompts) != len(fake) or len(fake) < 8:
        raise ValueError("invalid eight-way scoring inputs")
    cache = args.run / "cache" / "inception_npu" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        directory = Path(tmp)
        (directory / "inputs.json").write_text(
            json.dumps(dict(real=list(map(str, real)), fake=list(map(str, fake)), prompts=prompts, size=size))
        )
        futures = [executor(rank).submit(launch_rank, rank, args, directory, cache) for rank in range(8)]
        for f in futures:
            f.result()
        ref = np.empty((len(fake), 2048), np.float32)
        pred = np.empty_like(ref)
        clip, pick = np.empty(len(fake)), np.empty(len(fake))
        for rank in range(8):
            with np.load(directory / f"rank-{rank}.npz") as result:
                ids = result["indices"]
                if not np.array_equal(ids, np.arange(rank, len(fake), 8)):
                    raise ValueError("unexpected scoring shard")
                ref[ids] = np.load(cache / f"rank-{rank}.npy")
                pred[ids], clip[ids], pick[ids] = result["pred"], result["clip"], result["pick"]
        if len(fake) <= 2048:
            raw = distribution_metrics(ref, pred, bind(0))
        else:
            for name, array in (("ref", ref), ("pred", pred)):
                np.save(directory / (name + ".npy"), array)
            shards = [executor(rank).submit(group_statistics, rank, directory) for rank in range(8)]
            for future in shards:
                future.result()
            factors = [
                executor(rank).submit(covariance_factor, rank, kind, directory)
                for rank, kind in enumerate(("ref", "pred"))
            ]
            traces = [future.result() for future in factors]
            raw = executor(2).submit(merge_statistics, directory, traces, len(fake)).result()
    return raw, clip.tolist(), pick.tolist()
