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

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from diffusers import SD3Transformer2DModel
from safetensors import safe_open

from verl_omni.utils.fsdp_utils import export_fsdp_lora_adapter

from .distill_lora import linear_targets
from .run_inputs import CONFIG, CONFIG_PATH, digest, json_hash, model_files


def export(run, base):
    rank = CONFIG["training"]["lora_rank"]
    alpha = CONFIG["training"]["lora_alpha"]
    consumed = 500 * CONFIG["training"]["global_batch_size"]
    checkpoint = run / "training/checkpoints/step-0500"
    dest = run / "cfg-distillation/results/student-step0500"
    legacy = run / "rl-pickscore-step0500-output/student"
    if legacy.is_dir() and not dest.exists():
        dest = legacy
    dest.parent.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((checkpoint / "complete.json").read_bytes())
    assert (receipt["step"], receipt["consumed"], receipt["identity"]["smoke"]) == (500, consumed, False)
    assert receipt["identity"]["config_sha256"] == digest(CONFIG_PATH)
    assert json_hash(model_files(base)) == receipt["identity"]["base_sha256"]
    for name, expected in receipt["files"].items():
        assert digest(checkpoint / name) == expected, name
    meta = json.loads((checkpoint / "actor/lora_train_meta.json").read_bytes())
    assert (meta["r"], meta["lora_alpha"]) == (rank, alpha)
    if dest.exists():
        manifest = json.loads((dest / "provenance.json").read_bytes())
        assert (
            manifest["checkpoint_sha256"] == digest(checkpoint / "complete.json")
            and json_hash(model_files(dest)) == manifest["model_sha256"]
        )
        print("Verified existing model", dest, flush=True)
    else:
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            temp = Path(tmp)
            export_fsdp_lora_adapter(checkpoint / "actor", temp / "adapter", str(base))
            transformer = SD3Transformer2DModel.from_pretrained(
                base, subfolder="transformer", torch_dtype="auto", local_files_only=True
            )
            targets = linear_targets(transformer)
            factors = temp / "adapter/adapter_model.safetensors"
            with torch.no_grad(), safe_open(str(factors), framework="pt", device="cpu") as f:
                assert set(f.keys()) == {
                    f"base_model.model.{n}.lora_{side}.weight" for n in targets for side in ("A", "B")
                }
                for n in targets:
                    a, b = (f.get_tensor(f"base_model.model.{n}.lora_{side}.weight").float() for side in ("A", "B"))
                    layer = transformer.get_submodule(n)
                    assert a.shape == (rank, layer.in_features) and b.shape == (layer.out_features, rank)
                    merged = layer.weight.float() + (b @ a) * (alpha / rank)
                    assert torch.isfinite(merged).all()
                    layer.weight.copy_(merged.to(layer.weight.dtype))
            stage = temp / "student"
            stage.mkdir()
            shutil.copy2(base / "model_index.json", stage / "model_index.json")
            for k, v in json.loads((base / "model_index.json").read_bytes()).items():
                if k.startswith("_") or not isinstance(v, list) or v[0] is None:
                    continue
                if k == "transformer":
                    transformer.save_pretrained(stage / k, safe_serialization=True)
                else:
                    shutil.copytree(base / k, stage / k)
            loaded = SD3Transformer2DModel.from_pretrained(
                stage, subfolder="transformer", torch_dtype="auto", local_files_only=True
            )
            original = transformer.state_dict()
            reloaded = loaded.state_dict()
            assert original.keys() == reloaded.keys() and all(torch.equal(reloaded[k], v) for k, v in original.items())
            (stage / "provenance.json").write_text(
                json.dumps(
                    dict(
                        step=500,
                        consumed=consumed,
                        base_sha256=receipt["identity"]["base_sha256"],
                        checkpoint_sha256=digest(checkpoint / "complete.json"),
                        lora_rank=rank,
                        lora_alpha=alpha,
                        target_count=len(targets),
                        adapter_sha256=digest(factors),
                        model_sha256=json_hash(model_files(stage)),
                    ),
                    indent=2,
                )
            )
            stage.rename(dest)
            print("Verified merged step-500 Student", dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export the merged Student from distillation step 500.")
    parser.add_argument("--run", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "/output")))
    parser.add_argument("--base", type=Path, default=Path(os.environ.get("MODEL_PATH", "/model")))
    args = parser.parse_args()
    export(args.run, args.base)
