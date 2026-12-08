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

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from verl_omni.pipelines.sd35_cfg_distillation.enroll_base import enroll
from verl_omni.pipelines.sd35_cfg_distillation.metrics import METRICS, diagnostics, score, select, sums
from verl_omni.pipelines.sd35_cfg_distillation.prepare_coco import choose_rows
from verl_omni.pipelines.sd35_cfg_distillation.prepare_protocol import digest
from verl_omni.pipelines.sd35_cfg_distillation.run_inputs import CONFIG_PATH, json_hash, model_files
from verl_omni.utils.dataset.offline_distill_dataset import OfflineDistillDataset, update_indices, write_shard


class Contract(unittest.TestCase):
    def test_epoch(self):
        ranks = [list(update_indices(380000, 42, r, 8, 128)) for r in range(8)]
        self.assertEqual(len(ranks[0]), 2969)
        flattened = []
        for step, group in enumerate(zip(*ranks, strict=True)):
            self.assertEqual({len(v) for v in group}, {12 if step == 2968 else 16})
            flattened.extend(np.concatenate(group))
        np.testing.assert_array_equal(np.sort(flattened), np.arange(380000))
        np.testing.assert_array_equal(next(update_indices(380000, 42, 5, 8, 128, 2968)), ranks[5][-1])

    def test_cfg(self):
        scales = (1.0, 3.0, 4.5, 6.0, 7.5)
        table = {w: dict.fromkeys(METRICS, 1.0) for w in scales}
        self.assertEqual(select(table, scales)["best_cfg"], 1.0)
        table[1.0]["fid"] = 2.0
        result = select(table, scales)
        self.assertEqual(result["active_metrics"], ["fid"])
        self.assertEqual(result["best_cfg"], 3.0)
        self.assertEqual(score(dict(table[1.0], fid=0), result["bounds"])[1], 2.0)

    def test_velocity(self):
        c = [0, 0]
        self.assertIsNone(diagnostics(sums([1, 0], c, c))["projection"])
        d = diagnostics(sums([1, 1], [1, 0], c))
        self.assertEqual(d["orthogonal_error"], 1)
        self.assertEqual(d["mse"], 0.5)
        self.assertAlmostEqual(d["cosine"], 1 / np.sqrt(2))

    def test_resume_shard_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "shard-00000"
            path.mkdir()
            rows = [dict(sample_id="a")]
            payload = path / "data.safetensors"
            payload.write_bytes(b"index consistency test only")
            identity = dict(cfg=4.5)
            index = dict(schema=1, split="train", identity=identity, rows=rows, sha256=digest(payload))
            (path / "index.json").write_text(json.dumps(index))
            data = OfflineDistillDataset(root, rows, "train", identity)
            self.assertEqual(len(data), 40)
            for different_rows, other in ((rows, dict(cfg=3)), ([], identity)):
                with self.assertRaises(ValueError):
                    OfflineDistillDataset(root, different_rows, "train", other)
            payload.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                OfflineDistillDataset(root, rows, "train", identity)

    def test_model_enrollment_rejects_replaced_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            model = run / "model"
            index = {"_class_name": "StableDiffusion3Pipeline"}
            for key in (
                "transformer",
                "vae",
                "scheduler",
                "text_encoder",
                "text_encoder_2",
                "text_encoder_3",
                "tokenizer",
                "tokenizer_2",
                "tokenizer_3",
            ):
                (model / key).mkdir(parents=True)
                (model / key / "fixture").write_bytes(key.encode())
                index[key] = ["fixture", "fixture"]
            (model / "model_index.json").write_text(json.dumps(index))
            revision = "1" * 40
            enroll(run, model, revision)
            enroll(run, model, revision)
            identity = json.loads((run / "base_identity.json").read_bytes())
            self.assertEqual(identity["sha256"], json_hash(model_files(model)))
            self.assertEqual(identity["config_sha256"], digest(CONFIG_PATH))
            (model / "transformer/fixture").write_bytes(b"different")
            with self.assertRaises(ValueError):
                enroll(run, model, revision)

    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"), "requires torch and safetensors"
    )
    def test_shard_tensor_roundtrip(self):
        import torch

        from verl_omni.utils.dataset.offline_distill_dataset import validate_tensors

        with tempfile.TemporaryDirectory() as tmp:
            for split in ("train", "val"):
                root = Path(tmp) / split
                latents = torch.arange(40, dtype=torch.bfloat16).reshape(40, 1, 1, 1)
                tensors = dict(
                    latents=latents,
                    teacher_noise_pred=latents.clone(),
                    timesteps=torch.arange(40).float(),
                    sigmas=torch.arange(41).float(),
                    final_latent=latents[-1].clone(),
                    prompt_embeds=torch.zeros(2, 3, dtype=torch.bfloat16),
                    pooled_prompt_embeds=torch.zeros(3, dtype=torch.bfloat16),
                )
                if split == "val":
                    tensors["conditional_noise_pred"] = latents.clone()
                rows = [dict(sample_id="a")]
                with self.assertRaises(ValueError):
                    validate_tensors(tensors, "train" if split == "val" else "val", (1, 1, 1))
                write_shard(root / "shard-00000", rows, [("a", tensors)], split, {}, (1, 1, 1))
                data = OfflineDistillDataset(root, rows, split, {})
                try:
                    self.assertEqual(data[39]["latents"].item(), 39.0)
                    self.assertEqual(data[39]["step_index"], 39)
                    self.assertEqual(data[39]["latents"].dtype, torch.bfloat16)
                    self.assertEqual("conditional_noise_pred" in data[0], split == "val")
                finally:
                    data.close()

    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train2017").mkdir()
            doc = dict(images=[], annotations=[])
            for i in range(12):
                (root / "train2017" / str(i)).touch()
                doc["images"].append(dict(id=i, file_name=str(i)))
                for j in (0, 1):
                    doc["annotations"].append(dict(image_id=i, id=2 * i + j, caption=f"caption {j}"))

            def records():
                return [
                    row for _, rows in choose_rows(doc, "train2017", {"a": 5, "b": 4, "c": 3}, root, 42) for row in rows
                ]

            selected = records()
            doc["images"].reverse()
            doc["annotations"].reverse()
            self.assertEqual(selected, records())
            for k in ("seed", "sample_id", "image_id"):
                self.assertEqual(len({r[k] for r in selected}), 12)


if __name__ == "__main__":
    unittest.main()
