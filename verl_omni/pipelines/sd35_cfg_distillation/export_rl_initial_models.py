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

"""Assemble two complete Diffusers directories from base and final trained LoRA."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from .prepare_protocol import digest
from .run_inputs import CONFIG, CONFIG_PATH, FINAL_STEP, TRAIN_STATES, json_hash, model_files


def export(base, checkpoint, output):
    import torch
    from diffusers import SD3Transformer2DModel
    from safetensors import safe_open

    from .distill_lora import linear_targets

    index = base / "model_index.json"
    factor_file = checkpoint / "final_lora.safetensors"
    receipt = checkpoint.parent / "complete.json"
    final = json.loads(receipt.read_bytes())
    base_hash = json_hash(model_files(base))
    if (
        final["step"],
        final["consumed"],
        final["identity"]["base_sha256"],
        final["identity"]["smoke"],
        final["identity"]["config_sha256"],
        final["files"].get("actor/final_lora.safetensors"),
    ) != (FINAL_STEP, TRAIN_STATES, base_hash, False, digest(CONFIG_PATH), digest(factor_file)):
        raise ValueError("checkpoint is not the final formal update for this base and configuration")
    if output.exists():
        record = json.loads((output / "export_manifest.json").read_bytes())
        if record["checkpoint_receipt_sha256"] != digest(receipt):
            raise ValueError("existing export belongs to a different checkpoint")
        actual_files = {
            f"{group}/{k}": v for group in ("base", "student") for k, v in model_files(output / group).items()
        }
        if record["files"] != actual_files:
            raise OSError("existing exported model files differ")
        return
    transformer = SD3Transformer2DModel.from_pretrained(
        base, subfolder="transformer", local_files_only=True, torch_dtype="auto"
    )
    rank = CONFIG["training"]["lora_rank"]
    alpha = CONFIG["training"]["lora_alpha"]
    targets = linear_targets(transformer)
    with torch.no_grad(), safe_open(str(factor_file), framework="pt") as handle:
        if handle.metadata() != dict(
            step=str(FINAL_STEP), rank=str(rank), alpha=str(alpha), dropout=f"{CONFIG['training']['lora_dropout']:g}"
        ):
            raise ValueError("wrong final LoRA metadata")
        keys = {f"{name}.lora_{side}.default.weight" for name in targets for side in ("A", "B")}
        if keys != set(handle.keys()):
            raise ValueError("incomplete final adapter coverage")
        for name in targets:
            layer = transformer.get_submodule(name)
            a, b = (handle.get_tensor(f"{name}.lora_{side}.default.weight").float() for side in ("A", "B"))
            if a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank):
                raise ValueError(f"{name}: incompatible LoRA factor dimensions")
            merged = layer.weight.float() + (alpha / rank) * (b @ a)
            if not torch.isfinite(merged).all():
                raise ValueError(f"{name}: non-finite merge")
            layer.weight.copy_(merged)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "models"
        for model in ("base", "student"):
            dest = stage / model
            dest.mkdir(parents=True)
            shutil.copy2(index, dest / index.name)
            for key, cfg in json.loads(index.read_bytes()).items():
                if key.startswith("_") or not isinstance(cfg, list) or cfg[0] is None:
                    continue
                if model == "student" and key == "transformer":
                    transformer.save_pretrained(dest / key, safe_serialization=True)
                else:
                    shutil.copytree(base / key, dest / key)
        loaded = SD3Transformer2DModel.from_pretrained(
            stage / "student", subfolder="transformer", torch_dtype="auto", local_files_only=True
        )
        expected = transformer.state_dict()
        actual = loaded.state_dict()
        if actual.keys() != expected.keys() or any(not torch.equal(v, actual[k]) for k, v in expected.items()):
            raise OSError("merged transformer reload differs from computed tensors")
        hashes = {str(p.relative_to(stage)): digest(p) for p in sorted(stage.rglob("*")) if p.is_file()}
        (stage / "export_manifest.json").write_text(
            json.dumps(
                dict(
                    step=FINAL_STEP,
                    adapter_sha256=digest(factor_file),
                    base_source=str(base.resolve()),
                    base_sha256=base_hash,
                    checkpoint_receipt_sha256=digest(receipt),
                    adapter_source=str(factor_file.resolve()),
                    target_modules=targets,
                    transformer_dtypes=sorted({str(v.dtype) for v in transformer.parameters()}),
                    files=hashes,
                ),
                indent=2,
            )
        )
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "final_actor_checkpoint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.base, args.final_actor_checkpoint, args.output)
