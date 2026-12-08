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
"""Launch the SD3.5 Flow-GRPO PickScore prompt preparation recipe."""

import sys
from pathlib import Path

# Data preparation also runs in an environment without the training stack.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "verl_omni/pipelines"))
from sd35_diffusion_nft.pickscore_data import (  # noqa: E402
    DATA_SOURCE,
    DEFAULT_DATASET,
    build_split,
    main,
    read_prompt_file,
    split_captions,
)

__all__ = ["DATA_SOURCE", "DEFAULT_DATASET", "build_split", "main", "read_prompt_file", "split_captions"]


if __name__ == "__main__":
    main()
