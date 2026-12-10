"""On-policy distribution matching for a few-step SD3.5 conditional generator."""

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import torch
import torch.distributed as dist
from diffusers import FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP

from verl_omni.pipelines.sd35_cfg_distillation.distill_lora import linear_targets
from verl_omni.pipelines.sd35_diffusion_nft.nft_solver import dpm2_step
from verl_omni.trainer.diffusion.distillation.utils import (
    dmd_gradient,
    dmd_surrogate_loss,
    fake_score_loss,
    standard_cfg,
    velocity_to_x0,
)


def adapter(path, device):
    model = SD3Transformer2DModel.from_pretrained(
        str(path), subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    model.requires_grad_(False)
    config = LoraConfig(r=32, lora_alpha=64, target_modules=list(linear_targets(model)))
    model.enable_gradient_checkpointing()
    return get_peft_model(model, config).to(device)


def velocity(net, state, sigma, condition):
    seq, pool = condition
    return net(
        hidden_states=state.to(torch.bfloat16),
        timestep=(sigma * 1000).reshape(-1).expand(len(state)).to(torch.bfloat16),
        encoder_hidden_states=seq,
        pooled_projections=pool,
        return_dict=False,
    )[0]


class Generator(torch.nn.Module):
    def __init__(self, net, sigmas):
        super().__init__()
        self.net = net
        self.sigmas = sigmas

    def forward(self, state, condition):
        previous = None
        for index, sigma in enumerate(self.sigmas[:-1]):
            pred = velocity(self.net, state, state.new_tensor(sigma), condition)
            state, previous = dpm2_step(state.float(), pred.float(), self.sigmas, index, previous)
            state = state.to(torch.bfloat16)
        return state


def update(loss, module, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in module.parameters() if p.requires_grad], 1, error_if_nonfinite=True
    )
    optimizer.step()
    return norm.item()


def main(args):
    import torch_npu  # noqa: F401

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    device = torch.device("npu", rank)
    dist.init_process_group("hccl")
    torch.manual_seed(42)
    schedule = FlowMatchEulerDiscreteScheduler.from_pretrained(str(args.base), subfolder="scheduler")
    schedule.set_timesteps(args.inference_steps)
    gen = DDP(Generator(adapter(args.initial, device), schedule.sigmas.tolist()), device_ids=[rank])
    fake = DDP(adapter(args.base, device), device_ids=[rank])
    go = torch.optim.AdamW([p for p in gen.parameters() if p.requires_grad], lr=3e-5)
    fo = torch.optim.AdamW([p for p in fake.parameters() if p.requires_grad], lr=2e-5)
    empty = load_file(str(args.empty))
    condition_keys = ("prompt_embeds", "pooled_prompt_embeds")
    negative = tuple(empty[k].to(device, torch.bfloat16) for k in condition_keys)
    samples = []
    for shard in sorted(args.trajectories.glob("shard-*/data.safetensors")):
        with safe_open(str(shard), framework="pt") as store:
            samples.extend((shard, i) for i in range(store.get_slice("prompt_embeds").get_shape()[0]))
    if not samples:
        raise ValueError("Missing training conditions")
    random.Random(42).shuffle(samples)
    torch.manual_seed(42 + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "resume.pt"
    start = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["world_size"] != dist.get_world_size() or state["sigmas"] != schedule.sigmas.tolist():
            raise ValueError("DMD resume requires matching world size and sampling schedule")
        set_peft_model_state_dict(gen.module.net, state["generator"])
        set_peft_model_state_dict(fake.module, state["fake"])
        go.load_state_dict(state["go"])
        fo.load_state_dict(state["fo"])
        start = state["step"]
        del state
    for step in range(start, args.updates):
        torch.manual_seed(42 + step * dist.get_world_size() + rank)
        for phase in range(3):
            ordinal = (3 * step + phase) * dist.get_world_size() + rank
            shard, i = samples[ordinal % len(samples)]
            with safe_open(str(shard), framework="pt") as store:
                cond = tuple(store.get_slice(k)[i : i + 1].to(device, torch.bfloat16) for k in condition_keys)
            initial = torch.randn(1, 16, 64, 64, device=device, dtype=torch.bfloat16)
            if phase < 2:
                with torch.no_grad():
                    clean = gen.module(initial, cond)
            else:
                clean = gen(initial, cond)
            noise = torch.randn_like(clean)
            sigma = torch.rand(1, device=device).mul_(0.96).add_(0.02)
            noisy = (1 - sigma) * clean.detach().float() + sigma * noise.float()
            if phase < 2:
                pred = velocity(fake, noisy, sigma, cond)
                critic_loss, _ = fake_score_loss(pred, noise, clean, None)
                update(critic_loss, fake, fo)
                continue
            with torch.no_grad():
                fake_x0 = velocity_to_x0(noisy, velocity(fake.module, noisy, sigma, cond), sigma)
                with fake.module.disable_adapter():
                    conditioned = velocity(fake.module, noisy, sigma, cond)
                    unconditioned = velocity(fake.module, noisy, sigma, negative)
                teacher_x0 = velocity_to_x0(noisy, standard_cfg(conditioned, unconditioned, 3.0), sigma)
                grad, _, bad = dmd_gradient(fake_x0, teacher_x0, clean)
                if bad:
                    raise FloatingPointError("Nonfinite distribution-matching gradient")
            loss, _ = dmd_surrogate_loss(clean, grad)
            norm = update(loss, gen, go)
        if rank == 0:
            print(
                json.dumps(dict(step=step + 1, dmd_loss=loss.item(), fake_loss=critic_loss.item(), grad_norm=norm)),
                flush=True,
            )
        if rank == 0 and ((step + 1) % 50 == 0 or step + 1 == args.updates):
            tmp = checkpoint.with_suffix(".part")
            torch.save(
                dict(
                    step=step + 1,
                    world_size=dist.get_world_size(),
                    sigmas=schedule.sigmas.tolist(),
                    generator=get_peft_model_state_dict(gen.module.net),
                    fake=get_peft_model_state_dict(fake.module),
                    go=go.state_dict(),
                    fo=fo.state_dict(),
                ),
                tmp,
            )
            tmp.replace(checkpoint)
    if rank == 0:
        final = args.output / "model"
        staging = args.output / "model.partial"
        shutil.copytree(
            args.initial, staging, dirs_exist_ok=True, ignore=shutil.ignore_patterns("transformer", "provenance.json")
        )
        gen.module.net.merge_and_unload(safe_merge=True).save_pretrained(staging / "transformer")
        (staging / "provenance.json").write_text(
            json.dumps(
                dict(
                    initial=str(args.initial),
                    teacher=str(args.base),
                    teacher_cfg=3,
                    inference_cfg=1,
                    inference_steps=args.inference_steps,
                    student_updates=args.updates,
                    fake_updates=2 * args.updates,
                    sigmas=schedule.sigmas.tolist(),
                ),
                indent=2,
            )
        )
        staging.rename(final)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("base", "initial", "empty", "trajectories", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--inference-steps", type=int, default=4)
    main(parser.parse_args())
