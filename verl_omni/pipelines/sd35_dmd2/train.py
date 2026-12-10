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

"""Four-step SD3.5 flow DMD2, optionally followed by joint PickScore optimization."""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers import FlowMatchEulerDiscreteScheduler
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision.transforms.functional import pil_to_tensor

from verl_omni.pipelines.sd35_dmdr.preference import Preference
from verl_omni.pipelines.sd35_dmdr.train import Generator, adapter, evaluate, prompt_samples, update, velocity
from verl_omni.trainer.diffusion.distillation.utils import (
    dmd_gradient,
    dmd_surrogate_loss,
    fake_score_loss,
    standard_cfg,
    velocity_to_x0,
)


class Critic(nn.Module):
    """Score estimator with a patch discrimination head on its final hidden image tokens."""

    def __init__(self, score):
        super().__init__()
        self.score = score
        width = score.get_base_model().proj_out.in_features
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, 1))

    def forward(self, latent, sigma, cond):
        features = []
        layer = self.score.get_base_model().norm_out
        hook = layer.register_forward_hook(lambda _, inputs, output: features.append(output))
        try:
            pred = velocity(self.score, latent, sigma, cond)
        finally:
            hook.remove()
        logits = self.head(features[0].float()).mean(dim=1).flatten()
        return pred, logits


@torch.no_grad()
def encode_photo(vae, path, device):
    with Image.open(path) as image:
        image = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (512, 512), method=Image.Resampling.BICUBIC)
        pixels = pil_to_tensor(image).unsqueeze(0).to(device=device, dtype=torch.bfloat16) / 127.5 - 1
    z = vae.encode(pixels).latent_dist.sample()
    return (z - vae.config.shift_factor) * vae.config.scaling_factor


def train(args):
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl")
    world = dist.get_world_size()
    torch.manual_seed(42)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.base, subfolder="scheduler")
    scheduler.set_timesteps(4)
    sigmas = scheduler.sigmas.tolist()
    gen = DDP(Generator(adapter(args.initial, device), sigmas), device_ids=[rank])
    critic = DDP(Critic(adapter(args.base, device)).to(device), device_ids=[rank])
    go = torch.optim.AdamW([p for p in gen.parameters() if p.requires_grad], lr=3e-5)
    co = torch.optim.AdamW([p for p in critic.parameters() if p.requires_grad], lr=2e-5)
    pref = Preference(str(args.base), str(args.reward), str(args.processor)).to(device)
    keys = ("prompt_embeds", "pooled_prompt_embeds")
    empty = load_file(str(args.empty))
    negative = tuple(empty[k].to(device, torch.bfloat16) for k in keys)
    train_samples = prompt_samples(args.trajectories)
    val_samples = prompt_samples(args.trajectories.parent / "val")[:64]
    paths = {}
    for shard in {r[0] for r in train_samples}:
        rows = json.loads(shard.with_name("index.json").read_text())["rows"]
        paths[shard] = [args.coco / row["image_path"] for row in rows]
    configuration = dict(
        world_size=world,
        sigmas=sigmas,
        critic_steps=args.critic_steps,
        distill_steps=args.distill_steps,
        gan_weight=args.gan_weight,
        reward_weight=args.reward_weight,
        initial=str(args.initial),
        teacher=str(args.base),
    )
    checkpoint = args.output / "resume.pt"
    nft = None
    saved_nft = None
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["configuration"] != configuration:
            raise ValueError("DMD2 resume configuration differs from checkpoint")
        set_peft_model_state_dict(gen.module.net, state["generator"])
        set_peft_model_state_dict(critic.module.score, state["score"])
        critic.module.head.load_state_dict(state["head"])
        go.load_state_dict(state["go"])
        co.load_state_dict(state["co"])
        start = state["step"]
        saved_nft = state.get("nft")
        if args.joint_loss == "diffusion_nft" and start > args.distill_steps and saved_nft is None:
            raise ValueError("Missing old and reference policies for NFT resume")
        del state
    if start == 0:
        evaluate(0, val_samples, gen.module, pref, device, keys)
    total = args.distill_steps + args.joint_steps
    for step in range(start, total):
        torch.manual_seed(42 + step * world + rank)
        joint = step >= args.distill_steps
        use_nft = step >= args.distill_steps and args.joint_loss == "diffusion_nft"
        nft_metrics = {}
        if use_nft and nft is None:
            from verl_omni.pipelines.sd35_diffusion_nft.joint import JointNFT

            nft = JointNFT(gen.module, saved_nft)
            saved_nft = None
        for phase in range(args.critic_steps + 1):
            ordinal = (step * (args.critic_steps + 1) + phase) * world + rank
            shard, i, caption = train_samples[ordinal % len(train_samples)]
            with safe_open(str(shard), framework="pt") as store:
                cond = tuple(store.get_slice(k)[i : i + 1].to(device, torch.bfloat16) for k in keys)
            z = torch.randn(1, 16, 64, 64, device=device, dtype=torch.bfloat16)
            index = random.Random(42 + ordinal).randrange(4)
            sigma = torch.rand(1, device=device) * 0.96 + 0.02
            noise = torch.randn_like(z)
            if phase < args.critic_steps:
                with torch.no_grad():
                    clean, _ = gen.module(z, cond, index, False)
                    photo = encode_photo(pref.vae, paths[shard][i], device)
                    examples = torch.cat([clean, photo]).float()
                    noisy = (1 - sigma) * examples + sigma * torch.cat([noise, torch.randn_like(photo)]).float()
                pred, logits = critic(noisy, sigma, tuple(torch.cat([c, c]) for c in cond))
                score_loss, _ = fake_score_loss(pred[:1], noise, clean, None)
                disc_loss = F.softplus(logits[0]) + F.softplus(-logits[1])
                update(score_loss + disc_loss, critic, co)
                continue
            clean, _ = gen(z, cond, index, False)
            noisy = (1 - sigma) * clean.float() + sigma * noise.float()
            with torch.no_grad():
                score = critic.module.score
                fake_x0 = velocity_to_x0(noisy, velocity(score, noisy, sigma, cond), sigma)
                with score.disable_adapter():
                    positive = velocity(score, noisy, sigma, cond)
                    uncond = velocity(score, noisy, sigma, negative)
                teacher_x0 = velocity_to_x0(noisy, standard_cfg(positive, uncond, 3), sigma)
                gradient, _, bad = dmd_gradient(fake_x0, teacher_x0, clean)
                if bad:
                    raise FloatingPointError("Nonfinite distribution matching gradient")
            dm_loss, _ = dmd_surrogate_loss(clean, gradient)
            # Differentiate the discriminator only with respect to its input during generator updates.
            probe = noisy.detach().requires_grad_()
            _, logits = critic.module(probe, sigma, cond)
            gan_loss = F.softplus(-logits).mean()
            (direction,) = torch.autograd.grad(gan_loss, probe)
            gan = gan_loss.detach() + ((noisy - noisy.detach()) * direction.detach()).sum()
            objective = dm_loss + args.gan_weight * gan
            if use_nft:
                joint_step = step + 1 - args.distill_steps
                sample = train_samples[(joint_step - 1) % len(train_samples)]
                norm, reward, objective, nft_metrics = nft.update(
                    gen, go, objective, pref, sample, keys, joint_step, args.reward_weight
                )
            else:
                with torch.set_grad_enabled(joint):
                    reward = pref(clean, caption)
                if joint:
                    objective = objective - args.reward_weight * reward
                norm = update(objective, gen, go)
            metrics = torch.stack(
                [v.detach().float() for v in (dm_loss, gan_loss, score_loss, disc_loss, reward * 26, objective)]
            )
            dist.all_reduce(metrics)
            metrics /= world
        finished = step + 1
        if rank == 0:
            row = dict(
                zip(
                    ("dmd_loss", "generator_gan_loss", "score_loss", "discriminator_loss", "pickscore", "objective"),
                    metrics.tolist(),
                    strict=True,
                )
            )
            print(
                json.dumps(
                    dict(step=finished, stage="joint" if joint else "dmd2", grad_norm=norm, **row, **nft_metrics)
                ),
                flush=True,
            )
        if (
            finished in (args.distill_steps, total)
            or (joint and (finished - args.distill_steps) % 10 == 0)
            or (not joint and finished % 100 == 0)
        ):
            evaluate(finished, val_samples, gen.module, pref, device, keys)
        if rank == 0 and (finished % 50 == 0 or finished in (args.distill_steps, total)):
            tmp = checkpoint.with_suffix(".partial")
            torch.save(
                dict(
                    configuration=configuration,
                    step=finished,
                    generator=get_peft_model_state_dict(gen.module.net),
                    score=get_peft_model_state_dict(critic.module.score),
                    head=critic.module.head.state_dict(),
                    nft=nft.state_dict() if nft is not None else None,
                    go=go.state_dict(),
                    co=co.state_dict(),
                ),
                tmp,
            )
            tmp.replace(checkpoint)
            if finished == args.distill_steps:
                boundary = args.output / f"distill-step-{finished:04d}.pt"
                if not boundary.exists():
                    os.link(checkpoint, boundary)
    if rank == 0:
        staging = args.output / "model.partial"
        shutil.copytree(
            args.initial, staging, dirs_exist_ok=True, ignore=shutil.ignore_patterns("transformer", "provenance.json")
        )
        gen.module.net.merge_and_unload(safe_merge=True).save_pretrained(staging / "transformer")
        (staging / "provenance.json").write_text(
            json.dumps(
                dict(
                    **configuration,
                    joint_steps=args.joint_steps,
                    algorithm="DMD2",
                    joint_loss=args.joint_loss,
                    reward="PickScore",
                    teacher_cfg=3,
                    inference_cfg=1,
                    inference_steps=4,
                ),
                indent=2,
            )
        )
        staging.rename(args.output / "model")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("base", "initial", "trajectories", "coco", "reward", "processor", "empty", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--distill-steps", type=int, default=200)
    parser.add_argument("--joint-steps", type=int, default=1000)
    parser.add_argument("--critic-steps", type=int, default=10)
    parser.add_argument("--gan-weight", type=float, default=0.01)
    parser.add_argument("--joint-loss", choices=("diffusion_nft", "refl"), default="diffusion_nft")
    parser.add_argument("--reward-weight", type=float, default=1.0)
    train(parser.parse_args())
