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

"""Fetch pinned SD3.5/GuidanceNFT inputs and the original COCO 2017 archives."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlparse

OFFICIAL = "https://huggingface.co"
MIRROR = "https://hf-mirror.com"
BASE = "b940f670f0eda2d07fbb75229e779da1ad11eb80"
COMPONENTS = {
    "scheduler",
    "vae",
    "transformer",
    "text_encoder",
    "text_encoder_2",
    "text_encoder_3",
    "tokenizer",
    "tokenizer_2",
    "tokenizer_3",
}
TOKENIZER = {
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
}
LAION = "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
# Fixed by GuidanceNFT sd35/baselines/diffusion_nft/scripts/assets_env.sh.
SNAPSHOTS = [
    ("stabilityai/stable-diffusion-3.5-medium", BASE, "sd35-medium", None),
    (
        "openai/clip-vit-large-patch14",
        "32bd64288804d66eefd0ccbe215aa642df71cc41",
        "clip",
        TOKENIZER | {"model.safetensors"},
    ),
    (
        "yuvalkirstain/PickScore_v1",
        "a4e4367c6dfa7288a00c550414478f865b875800",
        "pickscore",
        {"config.json", "model.safetensors"},
    ),
    ("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", LAION, "pick-processor", TOKENIZER),
    (
        "google-bert/bert-base-uncased",
        "86b5e0934494bd15c9632b12f734a8a67f723594",
        "bert-tokenizer",
        {"config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt"},
    ),
    (
        "THUDM/ImageReward",
        "5736be03b2652728fb87788c9797b0570450ab72",
        "reward_ckpts",
        {"med_config.json", "ImageReward.pt"},
    ),
]
COCO = {  # tensorflow/datasets, tensorflow_datasets/url_checksums/coco.txt
    "train2017": ("zips", "69a8bb58ea5f8f99d24875f21416de2e9ded3178e903f1f7603e283b9e06d929"),
    "val2017": ("zips", "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05"),
    "annotations_trainval2017": ("annotations", "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"),
}
COCO_BYTES = {"train2017": 19336861798, "val2017": 815585330, "annotations_trainval2017": 252907541}
OCR = {
    "det": "PP-OCRv3/english/en_PP-OCRv3_det_infer",
    "rec-en": "PP-OCRv4/english/en_PP-OCRv4_rec_infer",
    "cls": "dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer",
}
DETECTOR = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco_20220504_001756-743b7d99.pth"
AESTHETIC = "sac+logos+ava1-l14-linearMSE.pth"
OPENAI_CLIP = "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"


@dataclass(frozen=True)
class Asset:
    name: str
    urls: tuple
    checksum: str = ""
    size: int | None = None


def hub_urls(endpoint, repo, revision, name):
    return tuple(f"{site}/{repo}/resolve/{revision}/{quote(name)}" for site in dict.fromkeys([endpoint, OFFICIAL]))


def public_files(endpoint):
    for name, (group, checksum) in COCO.items():
        key = f"{group}/{name}.zip"
        urls = (
            f"{endpoint}/datasets/ShantyCam/coco2017/resolve/a2dc5600835284ba0147fcd62834f3a51ee4e49f/{name}.zip",
            f"https://s3.amazonaws.com/images.cocodataset.org/{key}",
        )
        yield Asset(f"archives/{name}.zip", urls, checksum, COCO_BYTES[name])
    yield Asset(
        "agd/evaluator.py",
        (
            "https://raw.githubusercontent.com/cristianpjensen/adapter-guidance-distillation/"
            "0b79f080df4d356745dcb783ae7559feaddc05f6/agd/eval/evaluator.py",
        ),
        "bc7e3ffe2213d7cda336f1915287562420a60d34a166731dc7d7b6ae2745d917",
    )
    yield Asset(
        "inception.pb",
        (
            "https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/classify_image_graph_def.pb",
            f"{endpoint}/PeiliangCai/DiT-with-eval/resolve/main/classify_image_graph_def.pb",
        ),
        "009d6814d1bc560d4e7b236e170e9b2d5ca6f4b57bd8037f6db05776204415c6",
        95673916,
    )
    yield Asset(
        f"reward_ckpts/{AESTHETIC}",
        (
            "https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/"
            f"fe88a163f4661b4ddabba0751ff645e2e620746e/{quote(AESTHETIC)}",
        ),
        "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0",
    )
    yield Asset(
        f"reward_ckpts/{DETECTOR}",
        (
            f"https://download.openmmlab.com/mmdetection/v2.0/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco/{DETECTOR}",
        ),
        "743b7d99015f1224c6d57fd4b14d04b15cc8ec72ae7ee7831e7c71d8873b7a54",
    )
    yield Asset(
        "reward_ckpts/ViT-L-14.pt",
        tuple(
            f"https://{host}/clip/models/{OPENAI_CLIP}/ViT-L-14.pt"
            for host in ("openaipublic.blob.core.windows.net", "openaipublic.azureedge.net")
        ),
        OPENAI_CLIP,
    )
    for repo, rev, name, checksum in [
        (
            "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
            LAION,
            "open_clip_pytorch_model.bin",
            "9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4",
        ),
        (
            "xswu/HPSv2",
            "697403c78157020a1ae59d23f111aa58ced35b0a",
            "HPS_v2.1_compressed.pt",
            "c57a38fb4a2f7e7c15bf00da2ea377cdf165448b4dd1052a484c215a998c9837",
        ),
    ]:
        yield Asset(f"reward_ckpts/{name}", hub_urls(endpoint, repo, rev, name), checksum)
    for name, key in OCR.items():
        yield Asset(f"archives/ocr-{name}.tar", (f"https://paddleocr.bj.bcebos.com/{key}.tar",))


def curl(url, flags, direct, token=None, mirror_auth=False):
    cmd = [
        "curl",
        "-q",
        "--silent",
        "--show-error",
        "--fail",
        "--location",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "10",
        "--speed-time",
        "90",
        "--speed-limit",
        "1024",
        "--retry",
        "3",
    ]
    # The host's proxy reaches the official Hub for license verification.
    if direct and urlparse(url).hostname != "huggingface.co":
        cmd.extend(["--noproxy", "*"])
    headers = None
    host = urlparse(url).hostname
    if token and (host == "huggingface.co" or (mirror_auth and host == "hf-mirror.com")):
        if not all(32 <= ord(char) < 127 for char in token):
            raise ValueError("invalid token format")
        cmd.extend(["--header", "@-"])
        headers = f"Authorization: Bearer {token}\n".encode()
    result = subprocess.run([*cmd, *flags, url], input=headers, capture_output=True)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, ["curl", url], stderr=result.stderr)
    return result.stdout


def fetch_ranges(url, partial, size, direct, workers):
    """Append verified ranges in order; an existing prefix is reused across restarts."""
    prefix = partial.stat().st_size if partial.exists() else 0
    if prefix == size:
        return
    if prefix > size:
        raise ValueError(f"partial archive is longer than its published size: {partial}")
    chunks = partial.with_suffix(".ranges")
    chunks.mkdir(exist_ok=True)
    block = 64 << 20

    def get(start):
        end = min(start + block, size) - 1
        chunk = chunks / f"{start}-{end}"
        expected = end - start + 1
        if chunk.is_file() and chunk.stat().st_size == expected:
            return chunk
        tmp = chunk.with_suffix(".part")
        result = curl(
            url,
            [
                "--range",
                f"{start}-{end}",
                "--max-filesize",
                str(expected),
                "--output",
                str(tmp),
                "--write-out",
                "%{http_code} %header{content-range}",
            ],
            direct,
        )
        if result.decode().strip().lower() != f"206 bytes {start}-{end}/{size}" or tmp.stat().st_size != expected:
            raise ValueError(f"incorrect HTTP byte range {start}-{end} from {url}")
        tmp.replace(chunk)
        return chunk

    with ThreadPoolExecutor(max_workers=workers) as pool, partial.open("ab") as out:
        for batch in range(prefix, size, workers * block):
            for chunk in pool.map(get, range(batch, min(batch + workers * block, size), block)):
                with chunk.open("rb") as src:
                    shutil.copyfileobj(src, out, 1 << 20)
                out.flush()
                chunk.unlink()


def hashes(path, expected):
    sha256 = hashlib.sha256()
    blob = hashlib.sha1() if len(expected) == 40 else None
    if blob:
        blob.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha256.update(chunk)
            if blob:
                blob.update(chunk)
    return sha256.hexdigest(), blob.hexdigest() if blob else sha256.hexdigest()


def snapshot_files(args, spec, token):
    repo, rev, folder, names = spec
    gated = repo.startswith("stabilityai/")
    if gated and not token:
        raise ValueError("SD3.5 requires a license-approved Hugging Face login on this host")
    sites = [OFFICIAL] if gated else list(dict.fromkeys([args.endpoint, OFFICIAL]))
    for site in sites:
        try:
            meta = json.loads(
                curl(f"{site}/api/models/{repo}/revision/{rev}?blobs=true", [], args.direct, token if gated else None)
            )
            if meta["sha"] != rev:
                raise ValueError(f"snapshot revision mismatch for {repo}")
            break
        except (subprocess.CalledProcessError, ValueError, KeyError):
            if site == sites[-1]:
                raise
    assets = []
    for entry in meta["siblings"]:
        name = entry["rfilename"]
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("unsafe repository path")
        if names is None:
            if name != "model_index.json" and (path.parts[0] not in COMPONENTS or ".fp16." in name):
                continue
        elif name not in names:
            continue
        checksum = (entry.get("lfs") or {}).get("sha256") or entry["blobId"]
        if not re.fullmatch(r"(?:[a-f0-9]{40}|[a-f0-9]{64})", checksum):
            raise ValueError(f"missing checksum for {repo}/{name}")
        urls = hub_urls(sites[0], repo, rev, name)
        if gated and args.mirror_auth:
            urls = (f"{MIRROR}/{repo}/resolve/{rev}/{quote(name)}?download=true", *urls)
        assets.append(Asset(f"{folder}/{name}", urls, checksum, entry["size"]))
    found = {item.name.removeprefix(folder + "/") for item in assets}
    if names is None:
        if "model_index.json" not in found or not COMPONENTS.issubset({p.split("/")[0] for p in found}):
            raise ValueError("incomplete base snapshot metadata")
    elif names - found - {"special_tokens_map.json"}:
        raise ValueError(f"incomplete snapshot {repo}: {names - found}")
    return assets


def fetch(asset, args, token, receipts):
    dest = args.root / asset.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    existing = dest.is_file()
    expected = asset.checksum or receipts.get(asset.name, {}).get("sha256", "")
    if existing and not expected:
        raise ValueError(f"existing file has no source checksum or download receipt: {dest}")
    verified_partial = None
    if not existing and expected and partial.is_file() and (asset.size is None or partial.stat().st_size == asset.size):
        candidate = hashes(partial, expected)
        if candidate[1] == expected:
            verified_partial = candidate
    if not existing and verified_partial is None:
        for url in asset.urls:
            try:
                if asset.name.endswith(".zip") and args.range_workers > 1:
                    fetch_ranges(url, partial, asset.size, args.direct, args.range_workers)
                else:
                    curl(
                        url,
                        ["--continue-at", "-", "--output", str(partial)],
                        args.direct,
                        token if asset.name.startswith("sd35-medium/") else None,
                        args.mirror_auth,
                    )
                break
            except (ValueError, subprocess.CalledProcessError):
                if url == asset.urls[-1]:
                    raise
    path = dest if existing else partial
    sha, actual = verified_partial or hashes(path, expected)
    if (
        not path.stat().st_size
        or (asset.size is not None and path.stat().st_size != asset.size)
        or (expected and actual != expected)
    ):
        raise ValueError(f"size or checksum mismatch: {path}")
    if (
        asset.name == "sd35-medium/model_index.json"
        and sha != "b5e97ca0d3c0cd9a1e3ed91a71bbdd489de7941b23fe038b3aaa9acf36fd1543"
    ):
        raise ValueError("base model index differs from GuidanceNFT")
    if not existing:
        partial.replace(dest)
    return {"sha256": sha, "bytes": dest.stat().st_size, "urls": asset.urls}


def unpack(root, asset):
    path = root / asset.name
    if path.suffix == ".zip":
        split = path.stem
        folder = "annotations" if split.startswith("annotations") else split
        dest = root / "coco2017" / folder
        with zipfile.ZipFile(path) as archive:

            def members():
                for entry in archive.infolist():
                    name = PurePosixPath(entry.filename)
                    if name.parent.as_posix() != folder or entry.is_dir():
                        continue
                    if folder == "annotations" and name.name not in {
                        "captions_train2017.json",
                        "captions_val2017.json",
                    }:
                        continue
                    if folder != "annotations" and not re.fullmatch(r"[0-9]{12}\.jpg", name.name):
                        continue
                    yield name.name, entry

            extract(dest, archive.open, members(), {"train2017": 118287, "val2017": 5000, "annotations": 2}[folder])
    if path.suffix == ".tar":
        dest = root / "ocr" / path.stem.removeprefix("ocr-")
        with tarfile.open(path) as archive:
            entries = [
                (PurePosixPath(e.name).name, e)
                for e in archive.getmembers()
                if e.isfile() and PurePosixPath(e.name).name in {"inference.pdmodel", "inference.pdiparams"}
            ]
            extract(dest, archive.extractfile, entries, 2)


def extract(dest, reader, entries, count):
    dest.parent.mkdir(parents=True, exist_ok=True)
    entries = dict(entries)
    if len(entries) != count:
        raise ValueError(f"unexpected number of members for {dest}")
    if dest.exists():
        if all(
            (dest / name).is_file()
            and (dest / name).stat().st_size == (e.file_size if isinstance(e, zipfile.ZipInfo) else e.size)
            for name, e in entries.items()
        ):
            return
        raise ValueError(f"existing extraction is incomplete: {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "files"
        stage.mkdir()
        for name, entry in entries.items():
            with reader(entry) as src, (stage / name).open("xb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
        stage.rename(dest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[4] / "assets")
    cli.add_argument("--endpoint", choices=[MIRROR, OFFICIAL], default=MIRROR)
    cli.add_argument("--direct", action="store_true", help="ignore shell proxy settings for these downloads")
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--base-only", action="store_true", help="download only the pinned SD3.5 Diffusers snapshot")
    cli.add_argument(
        "--mirror-auth",
        action="store_true",
        help="authorize sending the Hub credential to hf-mirror.com for the base model",
    )
    cli.add_argument("--range-workers", type=int, default=4, help="parallel byte ranges per COCO archive")
    args = cli.parse_args()
    if min(args.jobs, args.range_workers) < 1:
        cli.error("worker counts must be positive")
    args.root = args.root.resolve()
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / ".download.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = args.root / "downloads.json"
    receipts = json.loads(receipt.read_text()) if receipt.exists() else {}
    token = os.environ.get("HF_TOKEN")
    token_path = Path(
        os.environ.get("HF_TOKEN_PATH", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token")
    )
    if not token and token_path.is_file():
        token = token_path.read_text().strip()
    errors = []
    with ThreadPoolExecutor(max_workers=args.jobs) as downloads, ThreadPoolExecutor(max_workers=4) as metadata:
        pending = {}

        def submit(asset):
            pending[downloads.submit(fetch, asset, args, token, receipts.copy())] = asset

        if not args.base_only:
            for asset in public_files(args.endpoint):
                submit(asset)
        specs = SNAPSHOTS[:1] if args.base_only else SNAPSHOTS
        catalogs = {metadata.submit(snapshot_files, args, spec, token): spec[0] for spec in specs}
        for future in as_completed(catalogs):
            try:
                for asset in future.result():
                    submit(asset)
            except Exception as exc:
                errors.append(f"{catalogs[future]}: {exc}")
        for future in as_completed(pending):
            asset = pending[future]
            try:
                record = future.result()
                receipts[asset.name] = record
                tmp = receipt.with_suffix(".tmp")
                tmp.write_text(json.dumps(receipts, indent=2, sort_keys=True) + "\n")
                tmp.replace(receipt)
                unpack(args.root, asset)
                print(f"{asset.name}  {record['bytes']} bytes  {record['sha256']}", flush=True)
            except Exception as exc:
                errors.append(f"{asset.name}: {exc}")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
