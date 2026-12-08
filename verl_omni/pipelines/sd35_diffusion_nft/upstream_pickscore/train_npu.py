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

"""Run the pinned public DiffusionNFT trainer through Ascend's PyTorch CUDA-API adapter."""

import json
import os
import runpy
import sys
from pathlib import Path


def main():
    import torch
    import torch_npu  # noqa: F401 (register Ascend backend)
    from torch_npu.contrib import transfer_to_npu  # noqa: F401 (register Ascend backend)

    rank = int(os.environ["LOCAL_RANK"])
    cfg = json.loads(Path(os.environ["PICKSCORE_RL_CONFIG"]).read_bytes())
    world = int(os.environ["WORLD_SIZE"])
    if torch.npu.device_count() != world or world != cfg["world_size"]:
        raise RuntimeError("NPU visibility and configured RL world size differ")
    torch.npu.set_device(rank)
    assert cfg["cfg_mode"] == "cfg1" and cfg["evaluation"]["guidance_scales"] == [1.0] and not cfg["v5flow"]["enabled"]
    print(
        "PICKSCORE_RL",
        json.dumps(
            dict(
                rank=rank,
                device=torch.npu.get_device_name(rank),
                reward=cfg["reward_fn"],
                rollout_cfg=1.0,
                eval_cfg=cfg["evaluation"]["guidance_scales"],
                step_source=500,
            )
        ),
        flush=True,
    )
    runner = Path(os.environ["DIFFUSION_NFT_UPSTREAM_ROOT"]) / "scripts/train_nft_sd3.py"
    sys.path.insert(0, str(runner.parent))
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
