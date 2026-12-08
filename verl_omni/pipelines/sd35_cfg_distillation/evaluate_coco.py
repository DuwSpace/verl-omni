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

"""Score verified image groups and publish the unique fixed CFG selection."""

import argparse
import csv
import importlib.metadata
import importlib.util
import json
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .generate import image_record
from .metrics import METRICS, score, select
from .prepare_protocol import digest
from .run_inputs import CONFIG, CONFIG_PATH, json_hash, manifest, read_best, write_json

AGD_SHA = "bc7e3ffe2213d7cda336f1915287562420a60d34a166731dc7d7b6ae2745d917"


def load_image(path, resolution=None):
    from PIL import Image, ImageOps

    with Image.open(path) as source:
        image = source.convert("RGB")
        if resolution is not None:
            image = ImageOps.fit(image, (resolution, resolution), method=Image.Resampling.BICUBIC)
        return image


def image_batches(paths, resolution, batch_size):
    for start in range(0, len(paths), batch_size):
        yield np.stack([np.asarray(load_image(p, resolution)) for p in paths[start : start + batch_size]])


def directory_hash(path):
    files = {
        str(p.relative_to(path)): digest(p)
        for p in sorted(path.rglob("*"))
        if p.is_file() and ".git" not in p.relative_to(path).parts
    }
    if not files:
        raise ValueError(f"empty scorer directory {path}")
    return json_hash(files)


def inception_metrics(args, real, fake, size, cache_key):
    import tensorflow.compat.v1 as tf

    if digest(args.agd_evaluator) != AGD_SHA:
        raise ValueError("AGD evaluator differs from pinned release")
    graph_path = args.inception.resolve(strict=True)
    spec = importlib.util.spec_from_file_location("cfg_agd_evaluator", args.agd_evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.INCEPTION_V3_PATH = str(graph_path)
    # Graph-local placeholders are required by the pinned TF1 Inception graph.
    with tf.Graph().as_default(), tf.Session(config=tf.ConfigProto(device_count={"GPU": 0})) as session:
        evaluator = module.Evaluator(session)

        def extract(paths):
            batches = image_batches(paths, size, args.batch_size)
            return evaluator.compute_activations(batches)[0]

        cache_dir = args.run / "cache" / "inception"
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f"{cache_key}.npy"
        checksum = path.with_suffix(".json")
        if checksum.exists() and path.exists() and json.loads(checksum.read_bytes())["sha256"] == digest(path):
            ref = np.load(path, allow_pickle=False)
        else:
            ref = extract(real)
            with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
                np.save(tmp, ref, allow_pickle=False)
            os.replace(tmp.name, path)
            write_json(checksum, {"sha256": digest(path)})
        pred = extract(fake)
        if ref.shape != pred.shape or ref.shape != (len(fake), 2048):
            raise ValueError("incomplete Inception features")
        fid = evaluator.compute_statistics(pred).frechet_distance(evaluator.compute_statistics(ref))
        precision, recall = evaluator.compute_prec_recall(ref, pred)
    return dict(fid=float(fid), precision=precision, recall=recall)


def paired_scores(paths, prompts, model_dir, processor_dir, kind, device, batch_size):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(device).eval()
    proc = AutoProcessor.from_pretrained(processor_dir, local_files_only=True)
    values = []

    def unit(features):
        if not torch.is_tensor(features):
            features = features.pooler_output
        return F.normalize(features.float(), dim=-1)

    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = [load_image(p) for p in paths[start : start + batch_size]]
            visual = proc(images=images, return_tensors="pt").to(device)
            tokens = proc(
                text=prompts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=77,
                return_tensors="pt",
            ).to(device)
            cos = (unit(model.get_image_features(**visual)) * unit(model.get_text_features(**tokens))).sum(-1)
            scores = 100 * cos.clamp_min(0) if kind == "clip" else model.logit_scale.float().exp() * cos
            values.extend(scores.cpu().tolist())
    if len(values) != len(prompts) or not np.isfinite(values).all():
        raise ValueError(f"invalid {kind} scores")
    return values


def verify_group(group, rows, identity):
    complete = json.loads((group / "complete.json").read_bytes())
    if complete != dict(identity=identity, count=len(rows)) or identity["smoke"]:
        raise ValueError(f"missing formal generation proof for {group}")
    receipts = [image_record(group, row, identity) for row in rows]
    if any(r is None for r in receipts):
        raise ValueError(f"incomplete image group {group}")
    return receipts


def evaluate(args, group, rows, identity, protocol, reference_hash):
    receipts = verify_group(group, rows, identity)
    fake = [group / "images" / f"{r['sample_id']}.png" for r in rows]
    real = [args.coco / r["image_path"] for r in rows]
    prompts = [r["prompt"] for r in rows]
    size = identity["resolution"]
    key = json_hash([identity, protocol, reference_hash, [r["image_sha256"] for r in receipts]])
    output = group / "metrics.json"
    sample_file = group / "paired_scores.json"
    if output.exists() and sample_file.exists():
        previous = json.loads(output.read_bytes())
        if previous["inputs_sha256"] == key and digest(sample_file) == previous["paired_scores_sha256"]:
            return previous
    start = time.perf_counter()
    cache_key = json_hash(
        [
            reference_hash,
            identity["manifest_sha256"],
            size,
            protocol["inception_sha256"],
            protocol["agd_evaluator_sha256"],
            protocol["resize"],
            protocol["versions"],
        ]
    )
    if args.device == "npu":
        from .score_npu import score_group

        raw, clip, pick = score_group(args, real, fake, prompts, size, json_hash([cache_key, protocol]))
    else:
        raw = inception_metrics(args, real, fake, size, cache_key)
        clip = paired_scores(fake, prompts, args.clip, args.clip, "clip", args.device, args.batch_size)
        pick = paired_scores(fake, prompts, args.pick, args.pick_processor, "pick", args.device, args.batch_size)
    write_json(
        sample_file,
        [dict(sample_id=r["sample_id"], clip_score=c, pick_score=p) for r, c, p in zip(rows, clip, pick, strict=True)],
    )
    raw.update(clip_score=float(np.mean(clip)), pick_score=float(np.mean(pick)))
    span = max(r["request_end_utc"] for r in receipts) - min(r["request_start_utc"] for r in receipts)
    result = dict(
        request_span_seconds=span,
        images_per_wall_second=len(rows) / span,
        batch_size=1,
        replicas=8,
        nfe_per_image=receipts[0]["nfe"],
        raw=raw,
        count=len(rows),
        identity=identity,
        protocol=protocol,
        inputs_sha256=key,
        paired_scores_sha256=digest(sample_file),
        reference_sha256=reference_hash,
        evaluation_seconds=time.perf_counter() - start,
        total_request_seconds=sum(r["end_to_end_seconds"] for r in receipts),
        total_denoise_seconds=sum(r["denoise_seconds"] for r in receipts),
    )
    write_json(output, result)
    return result


def run(args):
    # Queue the next group while the current group reduces its global metrics.
    with ThreadPoolExecutor(max_workers=2 if args.device == "npu" else 1) as pool:
        _run(args, pool)


def _run(args, pool):
    def version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name == "tensorflow":
                import tensorflow

                return tensorflow.__version__
            raise

    protocol = dict(
        agd_evaluator_sha256=digest(args.agd_evaluator),
        inception_sha256=digest(args.inception),
        feature="Inception v3 pool_3",
        k=3,
        resize="Pillow RGB bicubic center fit",
        clip="OpenAI CLIP ViT-L/14, 100*max(cosine,0)",
        clip_sha256=directory_hash(args.clip),
        pick="PickScore_v1, exp(logit_scale)*cosine",
        pick_sha256=directory_hash(args.pick),
        pick_processor_sha256=directory_hash(args.pick_processor),
        device=args.device,
        versions={name: version(name) for name in ("torch", "transformers", "numpy", "scipy", "Pillow", "tensorflow")},
    )
    if args.device == "npu":
        if protocol["agd_evaluator_sha256"] != AGD_SHA:
            raise ValueError("unexpected reference evaluator")
        protocol.update(
            scoring_replicas=8,
            scoring_batch_per_device=args.batch_size,
            backend="PyTorch Ascend FP32, HF32 disabled",
            torch_npu=version("torch-npu"),
            npu_implementation={
                name: digest(Path(__file__).with_name(name)) for name in ("inception_npu.py", "score_npu.py")
            },
        )
    search = args.stage == "search"
    split = "cfg_search" if search else "final_eval"
    rows, fingerprint = manifest(args.run, split)
    reference_hash = json_hash([digest(args.coco / r["image_path"]) for r in rows])
    root = args.run / ("cfg_search" if search else "final_evaluation")
    scales = CONFIG["cfg_search"]["scales"]
    groups = (
        [(f"cfg-{w:g}", w, CONFIG["generation"]["width"]) for w in scales]
        if search
        else [
            (f"{size}/{name}", name, size)
            for size in CONFIG["final_evaluation"]["resolutions"]
            for name in CONFIG["final_evaluation"]["groups"]
        ]
    )
    raw = {}
    hashes = {}
    scores = []
    base_hash = None
    search_choice = None
    jobs = []
    for relative, label, resolution in groups:
        group = root / relative
        identity = json.loads((group / "generation.json").read_bytes())
        if base_hash is None:
            base_hash = identity["base_sha256"]
            if not search:
                search_choice = read_best(args.run, base_hash)
        expected_scale = label if search else search_choice if label == "teacher_best_cfg" else 1.0
        if (
            identity["split"],
            identity["mode"],
            identity["cfg"],
            identity["resolution"],
            identity["manifest_sha256"],
            identity["config_sha256"],
            identity["base_sha256"],
        ) != (split, "image", expected_scale, resolution, fingerprint, digest(CONFIG_PATH), base_hash):
            raise ValueError(f"group provenance mismatch at {group}")
        if label != "student_cfg1" and identity["model_sha256"] != base_hash:
            raise ValueError("base model mismatch")
        jobs.append(
            (group, label, resolution, pool.submit(evaluate, args, group, rows, identity, protocol, reference_hash))
        )
    for group, label, resolution, future in jobs:
        result = future.result()
        if search:
            raw[label] = result["raw"]
            hashes[str(label)] = digest(group / "metrics.json")
        else:
            selection = json.loads((args.run / "cfg_search/cfg_search_results.json").read_bytes())
            if selection["evaluation_protocol"] != protocol:
                raise ValueError("final evaluation metric protocol differs from CFG search")
            norm, total = score(result["raw"], selection["bounds"])
            scores.append(dict(group=label, resolution=resolution, **result["raw"], score=total, normalized=norm))
    if search:
        result = select(raw, scales)
        result.update(
            config_sha256=digest(CONFIG_PATH),
            manifest_sha256=fingerprint,
            model_sha256=base_hash,
            metrics_sha256=hashes,
            evaluation_protocol=protocol,
        )
        for key, record in result["candidates"].items():
            scores.append(
                dict(
                    group=key,
                    resolution=CONFIG["generation"]["width"],
                    **record["raw"],
                    score=record["score"],
                    normalized=record["normalized"],
                )
            )
        write_json(root / "cfg_search_results.json", result)
    else:
        write_json(root / "scores.json", scores)
    with (root / "score_table.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["group", "resolution", *METRICS, "score"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["search", "final"])
    for arg in ("run", "coco", "agd-evaluator", "inception", "clip", "pick", "pick-processor"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--batch-size", type=int, default=16)
    run(cli.parse_args())
