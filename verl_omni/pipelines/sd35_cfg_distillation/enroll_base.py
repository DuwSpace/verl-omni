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

"""Bind the approved base source and every Diffusers component to this run."""

import argparse
import json
import re
from pathlib import Path

from .prepare_protocol import digest
from .run_inputs import CONFIG_PATH, json_hash, model_files, write_json


def enroll(run, model, revision):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("BASE_REVISION must be the verified source commit of the local weights")
    index = json.loads((model / "model_index.json").read_bytes())
    required = {
        "transformer",
        "scheduler",
        "vae",
        "text_encoder",
        "text_encoder_2",
        "text_encoder_3",
        "tokenizer",
        "tokenizer_2",
        "tokenizer_3",
    }
    if index.get("_class_name") != "StableDiffusion3Pipeline" or not required.issubset(index):
        raise ValueError("incomplete Stable Diffusion 3 Diffusers pipeline")
    files = model_files(model)
    record = dict(
        source="stabilityai/stable-diffusion-3.5-medium",
        source_revision=revision,
        revision_provenance="operator-verified source revision",
        files=files,
        sha256=json_hash(files),
        config_sha256=digest(CONFIG_PATH),
    )
    target = run / "base_identity.json"
    if target.exists() and json.loads(target.read_bytes()) != record:
        raise ValueError("base source or experiment config changed for this run")
    write_json(target, record)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("run", type=Path)
    cli.add_argument("base", type=Path)
    cli.add_argument("revision")
    args = cli.parse_args()
    enroll(args.run, args.base, args.revision)
