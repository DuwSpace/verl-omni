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

"""Load the merged models, smoke-test generation, and bind the final checkpoint lineage."""

import argparse
import json
from pathlib import Path

from .prepare_protocol import digest
from .run_inputs import (
    CONFIG,
    CONFIG_PATH,
    FINAL_STEP,
    TRAIN_STATES,
    json_hash,
    manifest,
    model_files,
    read_best,
    write_json,
)


def handoff(run):
    import torch
    import torch_npu  # noqa: F401 (register Ascend backend)
    from diffusers import StableDiffusion3Pipeline
    from PIL import Image

    models = run / "models"
    dest = run / "rl_handoff"
    dest.mkdir(parents=True, exist_ok=True)
    storage = run / "smoke" / "exports"
    storage.mkdir(parents=True, exist_ok=True)
    export = json.loads((models / "export_manifest.json").read_bytes())
    base = json.loads((run / "base_identity.json").read_bytes())
    checkpoint = run / f"training/checkpoints/step-{FINAL_STEP:04d}"
    final = json.loads((checkpoint / "complete.json").read_bytes())
    if (
        digest(checkpoint / "complete.json") != export["checkpoint_receipt_sha256"]
        or digest(checkpoint / "actor/final_lora.safetensors") != export["adapter_sha256"]
        or base["sha256"] != export["base_sha256"]
        or final["consumed"] != TRAIN_STATES
    ):
        raise ValueError("final adapter or base provenance differs")
    best = read_best(run, base["sha256"])
    rows, _ = manifest(run, "distill_val")
    sample = rows[0]
    groups = {}
    for group in ("base", "student"):
        model = models / group
        files = model_files(model)
        recorded = {k.removeprefix(group + "/"): v for k, v in export["files"].items() if k.startswith(group + "/")}
        if files != recorded or any(
            v != base["files"].get(k) for k, v in files.items() if group == "base" or not k.startswith("transformer/")
        ):
            raise ValueError("export does not match original components and final transformer")
        identity = dict(model_hash=json_hash(files), sample=sample, steps=40, cfg=1.0, resolution=512)
        image_path, receipt = storage / f"{group}.png", storage / f"{group}.json"
        previous = json.loads(receipt.read_bytes()) if receipt.exists() else {}
        if (
            previous.get("identity") != identity
            or not image_path.exists()
            or digest(image_path) != previous.get("sha256")
        ):
            pipe = StableDiffusion3Pipeline.from_pretrained(
                model, local_files_only=True, torch_dtype=torch.bfloat16
            ).to("npu")
            with torch.inference_mode():
                image = pipe(
                    sample["prompt"],
                    negative_prompt="",
                    num_inference_steps=40,
                    height=512,
                    width=512,
                    guidance_scale=1.0,
                    generator=torch.Generator(device="cpu").manual_seed(sample["seed"]),
                ).images[0]
            image.save(image_path)
            del pipe
            torch.npu.empty_cache()
            with Image.open(image_path) as img:
                if img.size != (512, 512):
                    raise ValueError("export smoke failed")
                img.verify()
            write_json(receipt, dict(identity=identity, sha256=digest(image_path)))
        groups[group] = dict(path=str(model), sha256=identity["model_hash"], cfg=1.0, smoke_receipt=str(receipt))
        (dest / f"{group}_model_path.txt").write_text(str(model) + "\n")
    artifacts = {
        name: str(run / rel)
        for name, rel in {
            "coco": "final_evaluation/scores.json",
            "guidancenft": "rl_handoff/metrics_by_seed.csv",
        }.items()
        if (run / rel).exists()
    }
    write_json(
        dest / "lineage.json",
        dict(
            base_revision=base["source_revision"],
            base_manifest=str(run / "base_identity.json"),
            base_manifest_sha256=digest(run / "base_identity.json"),
            final_step=FINAL_STEP,
            groups=groups,
            best_cfg=best,
            final_checkpoint=str(checkpoint),
            adapter_sha256=export["adapter_sha256"],
            export_manifest=str(models / "export_manifest.json"),
            export_manifest_sha256=digest(models / "export_manifest.json"),
            merge="W + (lora_alpha / lora_rank) * (B @ A) in float32, cast to source dtype",
            transformer_dtypes=export["transformer_dtypes"],
            target_modules=export["target_modules"],
            training_config=CONFIG["training"],
            config_sha256=digest(CONFIG_PATH),
            training_identity=final["identity"],
            manifests_sha256=digest(run / "manifests/identity.json"),
            actual_evaluations=artifacts,
        ),
    )
    (dest / "README.md").write_text(
        "# RL 初始化模型\n\nbase_model_path.txt 和 student_model_path.txt 指向两个完整 Diffusers 目录，"
        f"默认使用 CFG=1。Student 已合并 step {FINAL_STEP} 的 LoRA。"
        "来源、权重哈希和两次加载生成的记录见 lineage.json。\n\n"
        "未来两组分别从各自的初始化模型构建 policy、old policy 和 reference。"
        "重用 Step 0 时核对模型哈希、scheduler、固定 Prompt/Seed、评分器权重与 evaluation_protocol.yaml。\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    handoff(cli.parse_args().run.resolve(strict=True))
