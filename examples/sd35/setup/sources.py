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

"""Prepare the exact source revisions consumed by the SD3.5 recipes."""

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def git(path, *args, check=True):
    return subprocess.run(
        ["git", "-c", "core.filemode=false", "-C", str(path), *args],
        check=check,
        stdout=subprocess.PIPE,
        stderr=None if check else subprocess.DEVNULL,
        text=True,
    )


def checkout(repository, revision, dest):
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "checkout"
            stage.mkdir()
            git(stage, "init", "--quiet")
            git(stage, "remote", "add", "origin", f"https://github.com/{repository}.git")
            git(stage, "fetch", "--depth=1", "origin", revision)
            git(stage, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            stage.rename(dest)
    if not (dest / ".git").exists() or git(dest, "rev-parse", "HEAD").stdout.strip() != revision:
        raise ValueError(f"Expected {repository} at {revision} in {dest}")


def download(url, dest, expected):
    def verify(path):
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch: {path}")

    if dest.exists():
        verify(dest)
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / "download"
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--output", str(part), url], check=True)
        verify(part)
        part.rename(dest)


def unpack_source(archive, dest):
    with tarfile.open(archive) as tar:
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                tar.extractall(tmp, filter="data")
                (Path(tmp) / dest.name).rename(dest)
            return
        for item in tar:
            if item.isfile() and (dest.parent / item.name).read_bytes() != tar.extractfile(item).read():
                raise ValueError(f"Existing source differs from {archive.name}: {item.name}")


def prepare_evaluator(sd35, dest):
    """Apply the pinned Ascend patch in a staging directory and verify both scripts."""
    setup = Path(__file__).resolve().parent
    lock = setup.parents[2] / "verl_omni/pipelines/sd35_cfg_distillation/guidancenft_evaluator.json"
    files = json.loads(lock.read_text())

    def verify(path, expected):
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"GenEval/DrawBench evaluator checksum differs: {path}")

    for source, hashes in files.items():
        verify(sd35 / source, hashes["source"])
    if dest.exists():
        for source, hashes in files.items():
            verify(dest / Path(source).name, hashes["prepared"])
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "evaluator"
        stage.mkdir()
        for source in files:
            shutil.copyfile(sd35 / source, stage / Path(source).name)
        subprocess.run(
            ["git", "apply", "--no-index", "--unidiff-zero", str(setup / "guidancenft-evaluator-npu.patch")],
            cwd=stage,
            check=True,
        )
        for source, hashes in files.items():
            verify(stage / Path(source).name, hashes["prepared"])
        stage.rename(dest)


def prepare(deps, assets):
    setup = Path(__file__).resolve().parent
    verl_pin = (setup.parents[2] / ".github/verl_pin.txt").read_text().strip()
    archive = deps / f"verl-{verl_pin[:7]}.tar.gz"
    download(
        f"https://codeload.github.com/verl-project/verl/tar.gz/{verl_pin}",
        archive,
        "3d5dfa00e5fdb199ba50a0e3e7d041e5c3dbfb7913ad0de9c2a25bce118c3ab4",
    )
    verl = deps / f"verl-{verl_pin}"
    unpack_source(archive, verl)

    author = assets / "GuidanceNFT"
    checkout("Teresa-l23/GuidanceNFT", "5e55702d3705ca3fad5f3d1c852eeb4fdc4d35fe", author)
    git(author, "diff", "--quiet", "HEAD", "--", "sd35")
    base = author / "sd35/baselines/diffusion_nft"
    upstream = base / "upstream"
    checkout("NVlabs/DiffusionNFT", (base / "UPSTREAM_COMMIT.txt").read_text().strip(), upstream)
    patch = str(author / "sd35/patches/diffusion_nft_upstream.patch")
    if git(upstream, "apply", "--reverse", "--check", patch, check=False).returncode:
        git(upstream, "diff", "--quiet", "HEAD")
        git(upstream, "apply", "--check", patch)
        git(upstream, "apply", patch)
    git(upstream, "apply", "--reverse", "--check", patch)

    prepare_evaluator(author / "sd35", assets / "sd35-evaluator-npu")

    phase7 = deps / "phase7"
    phase7.mkdir(exist_ok=True)
    for entry in json.loads((setup / "reward-sources.json").read_text()):
        repo, commit = entry["repo"], entry["commit"]
        download(
            f"https://codeload.github.com/{repo}/tar.gz/{commit}",
            phase7 / f"{repo.split('/')[-1]}-{commit}.tar.gz",
            entry["archive_sha256"],
        )
    evaluator = assets / "agd/evaluator.py"
    evaluator.parent.mkdir(exist_ok=True)
    download(
        "https://raw.githubusercontent.com/cristianpjensen/adapter-guidance-distillation/"
        "0b79f080df4d356745dcb783ae7559feaddc05f6/agd/eval/evaluator.py",
        evaluator,
        "bc7e3ffe2213d7cda336f1915287562420a60d34a166731dc7d7b6ae2745d917",
    )
    print(
        f"Verified verl, GuidanceNFT, patched DiffusionNFT, AGD and five reward source archives in {deps} and {assets}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dependencies", type=Path)
    parser.add_argument("assets", type=Path)
    args = parser.parse_args()
    for directory in (args.dependencies, args.assets):
        directory.mkdir(parents=True, exist_ok=True)
    with (args.dependencies / ".sd35-sources.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(args.dependencies.resolve(), args.assets.resolve())
