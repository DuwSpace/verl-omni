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

"""Verify that the allocated devices can execute the configured workload."""

import argparse
import platform
from importlib import metadata
from pathlib import Path

import torch
import torch_npu  # noqa: F401 (register Ascend backend)
from sd35_cfg_distillation.run_inputs import CONFIG, source_commit, write_json


def check_devices(output):
    count = CONFIG["npu_count"]
    if not torch.npu.is_available() or torch.npu.device_count() != count:
        raise RuntimeError(f"The recipe requires {count} visible NPUs")
    results = [int((torch.ones(1, device=f"npu:{i}") + 1).item()) for i in range(count)]
    if results != [2] * count:
        raise RuntimeError(f"Unexpected device results: {results}")
    versions = {}
    for name in ("torch", "torch-npu", "ray", "diffusers", "transformers", "vllm", "vllm-omni"):
        versions[name] = metadata.version(name)
    write_json(
        output,
        dict(
            code_commit=source_commit(),
            python=platform.python_version(),
            versions=versions,
            device_type="npu",
            tensor_results=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    check_devices(parser.parse_args().output)
