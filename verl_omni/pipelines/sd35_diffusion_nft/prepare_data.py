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

"""Convert GuidanceNFT prompt splits into verl training and validation records."""

import argparse
import json
from pathlib import Path

from datasets import Dataset

from .pickscore_data import build_split, read_prompt_file


def geneval(source, dest):
    for split, expected in (("train", 50000), ("test", 2212)):
        rows = []
        for line in (source / f"{split}_metadata.jsonl").read_text().splitlines():
            meta = json.loads(line)
            prompt = meta["prompt"]
            rows.append(
                {
                    "data_source": "geneval",
                    "prompt": [{"role": "user", "content": prompt}],
                    "ability": meta["tag"],
                    "reward_model": {"style": "model", "ground_truth": line},
                    "extra_info": {"split": split, "index": len(rows), "raw_prompt": prompt},
                }
            )
        if len(rows) != expected:
            raise ValueError(f"{split} contains {len(rows)} rows, expected {expected}")
        Dataset.from_list(rows).to_parquet(dest / f"{split}.parquet")


def pickscore(source, dest):
    for split, expected in (("train", 25432), ("test", 2048)):
        rows = read_prompt_file(source / f"{split}.txt")
        if len(rows) != expected:
            raise ValueError(f"{split} contains {len(rows)} rows, expected {expected}")
        build_split(rows, split).to_parquet(dest / f"{split}.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("geneval", "pickscore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    {"geneval": geneval, "pickscore": pickscore}[args.task](args.source, args.destination)
