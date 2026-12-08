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

"""Unpack the verified NPU operator and scoring sources into the persistent build tree."""

import hashlib
import json
import sys
from pathlib import Path

from sources import unpack_source

source, dest = map(Path, sys.argv[1:])
dest.mkdir(exist_ok=True, parents=True)
for entry in json.loads(Path(__file__).with_name("reward-sources.json").read_text()):
    name = entry["repo"].split("/")[-1] + "-" + entry["commit"]
    archive = source / (name + ".tar.gz")
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != entry["archive_sha256"]:
            raise ValueError(f"Unexpected source archive: {archive}")
    unpack_source(archive, dest / name)
