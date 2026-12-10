"""SD3.5 DMDR with reward-tilted cold start and joint ReFL updates."""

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
from peft.helpers import rescale_adapter_scale
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP

from verl_omni.pipelines.sd35_cfg_distillation.distill_lora import linear_targets
from verl_omni.pipelines.sd35_diffusion_nft.nft_solver import dpm2_step
from verl_omni.pipelines.sd35_dmdr.preference import Preference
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

    def forward(self, state, condition, selected, full_trajectory, nft_sigma=None):
        if nft_sigma is not None:
            return velocity(self.net, state, nft_sigma, condition)
        previous = None
        # Backward simulation supplies the state for a randomly selected denoiser call.
        for index, sigma in enumerate(self.sigmas[:-1]):
            with torch.set_grad_enabled(torch.is_grad_enabled() and index == selected):
                pred = velocity(self.net, state, torch.tensor(sigma, device=state.device), condition)
                if index == selected:
                    estimate = state.float() - sigma * pred.float()
                    if not full_trajectory:
                        return estimate.to(torch.bfloat16), None
            with torch.no_grad():
                state, previous = dpm2_step(state.float(), pred.float(), self.sigmas, index, previous)
                state = state.to(torch.bfloat16)
        return estimate.to(torch.bfloat16), state


def update(loss, module, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in module.parameters() if p.requires_grad], 1, error_if_nonfinite=True
    )
    optimizer.step()
    return norm.item()


def prompt_samples(directory):
    samples = []
    for shard in sorted(directory.glob("shard-*/data.safetensors")):
        with safe_open(str(shard), framework="pt") as store:
            rows = json.loads(shard.with_name("index.json").read_text())["rows"]
            if len(rows) != store.get_slice("prompt_embeds").get_shape()[0]:
                raise ValueError(f"Prompt count mismatch in {shard}")
            samples.extend((shard, i, row["prompt"]) for i, row in enumerate(rows))
    if not samples:
        raise ValueError("Missing prompt conditions")
    random.Random(42).shuffle(samples)
    return samples


@torch.no_grad()
def evaluate(step, samples, gen, preference, device, keys):
    rank = dist.get_rank()
    total = torch.zeros((), device=device)
    for ordinal in range(rank, len(samples), dist.get_world_size()):
        shard, i, caption = samples[ordinal]
        with safe_open(str(shard), framework="pt") as store:
            cond = tuple(store.get_slice(k)[i : i + 1].to(device, torch.bfloat16) for k in keys)
        torch.manual_seed(100000 + ordinal)
        initial = torch.randn(1, 16, 64, 64, device=device, dtype=torch.bfloat16)
        _, latent = gen(initial, cond, 0, True)
        total += preference(latent, caption) * 26
    dist.all_reduce(total)
    if rank == 0:
        print(
            json.dumps(dict(validation_step=step, prompts=len(samples), pickscore=total.item() / len(samples))),
            flush=True,
        )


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
    preference = Preference(str(args.base), str(args.reward), str(args.processor)).to(device)
    updates = args.cold_steps + args.joint_steps
    empty = load_file(str(args.empty))
    condition_keys = ("prompt_embeds", "pooled_prompt_embeds")
    negative = tuple(empty[k].to(device, torch.bfloat16) for k in condition_keys)
    samples = prompt_samples(args.trajectories)
    validation = prompt_samples(args.trajectories.parent / "val")[:64]
    torch.manual_seed(42 + rank)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "resume.pt"
    nft = None
    saved_nft = None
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
        saved_nft = state.get("nft")
        if args.joint_loss == "diffusion_nft" and start > args.cold_steps and saved_nft is None:
            raise ValueError("Missing old and reference policies for NFT resume")
        del state
    if start == 0:
        evaluate(0, validation, gen.module, preference, device, condition_keys)
    for step in range(start, updates):
        torch.manual_seed(42 + step * dist.get_world_size() + rank)
        cold = step < args.cold_steps
        remaining = max(0.0, 1 - step / max(args.cold_steps - 1, 1)) if cold else 0.0
        use_nft = step >= args.cold_steps and args.joint_loss == "diffusion_nft"
        nft_metrics = {}
        if use_nft and nft is None:
            from verl_omni.pipelines.sd35_diffusion_nft.joint import JointNFT

            nft = JointNFT(gen.module, saved_nft)
            saved_nft = None
        for phase in range(3):
            ordinal = (3 * step + phase) * dist.get_world_size() + rank
            shard, i, prompt = samples[ordinal % len(samples)]
            with safe_open(str(shard), framework="pt") as store:
                cond = tuple(store.get_slice(k)[i : i + 1].to(device, torch.bfloat16) for k in condition_keys)
            initial = torch.randn(1, 16, 64, 64, device=device, dtype=torch.bfloat16)
            selected = random.Random(42 + ordinal).randrange(args.inference_steps)
            if phase < 2:
                with torch.no_grad():
                    clean, _ = gen.module(initial, cond, selected, False)
            else:
                clean, final_latent = gen(initial, cond, selected, cold)
            noise = torch.randn_like(clean)
            sigma = torch.rand(1, device=device).mul_(0.96).add_(0.02)
            if phase == 2 and cold:
                sigma = sigma + 0.5 * remaining * (0.98 - sigma)
            noisy = (1 - sigma) * clean.detach().float() + sigma * noise.float()
            if phase < 2:
                pred = velocity(fake, noisy, sigma, cond)
                critic_loss, _ = fake_score_loss(pred, noise, clean, None)
                update(critic_loss, fake, fo)
                continue
            with torch.no_grad():
                fake_x0 = velocity_to_x0(noisy, velocity(fake.module, noisy, sigma, cond), sigma)
                # DynaDG shares the critic LoRA at a declining scale in the teacher branch.
                with rescale_adapter_scale(fake.module, 0.5 * remaining):
                    conditioned = velocity(fake.module, noisy, sigma, cond)
                    unconditioned = velocity(fake.module, noisy, sigma, negative)
                teacher_x0 = velocity_to_x0(noisy, standard_cfg(conditioned, unconditioned, 3.0), sigma)
                grad, _, bad = dmd_gradient(fake_x0, teacher_x0, clean)
                if bad:
                    raise FloatingPointError("Nonfinite distribution-matching gradient")
            loss, _ = dmd_surrogate_loss(clean, grad)
            if use_nft:
                joint_step = step + 1 - args.cold_steps
                sample = samples[(joint_step - 1) % len(samples)]
                norm, reward, objective, nft_metrics = nft.update(
                    gen, go, loss, preference, sample, condition_keys, joint_step, args.reward_weight
                )
            else:
                with torch.set_grad_enabled(not cold):
                    reward = preference(final_latent if cold else clean, prompt)
                if cold:
                    beta = reward.detach().clone()
                    dist.all_reduce(beta, op=dist.ReduceOp.MAX)
                    objective = (reward.detach() / beta.clamp_min(1e-6)).exp() * loss
                else:
                    objective = loss - args.reward_weight * reward
                norm = update(objective, gen, go)
            metrics = torch.stack([loss.detach(), critic_loss.detach(), reward.detach(), objective.detach()]).float()
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            metrics /= dist.get_world_size()
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        step=step + 1,
                        stage="cold" if cold else "joint",
                        dmd_loss=metrics[0].item(),
                        fake_loss=metrics[1].item(),
                        pickscore=26 * metrics[2].item(),
                        objective=metrics[3].item(),
                        grad_norm=norm,
                        **nft_metrics,
                    )
                ),
                flush=True,
            )
        finished = step + 1
        if (
            finished in (args.cold_steps, updates)
            or (cold and finished % 100 == 0)
            or (not cold and (finished - args.cold_steps) % 10 == 0)
        ):
            evaluate(finished, validation, gen.module, preference, device, condition_keys)
        if rank == 0 and ((step + 1) % 50 == 0 or step + 1 in (args.cold_steps, updates)):
            tmp = checkpoint.with_suffix(".part")
            torch.save(
                dict(
                    step=step + 1,
                    world_size=dist.get_world_size(),
                    sigmas=schedule.sigmas.tolist(),
                    generator=get_peft_model_state_dict(gen.module.net),
                    fake=get_peft_model_state_dict(fake.module),
                    nft=nft.state_dict() if nft is not None else None,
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
                    cold_steps=args.cold_steps,
                    joint_steps=args.joint_steps,
                    joint_loss=args.joint_loss,
                    reward="PickScore",
                    reward_weight=args.reward_weight,
                    fake_updates=2 * updates,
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
    for name in ("base", "initial", "empty", "trajectories", "output", "reward", "processor"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--cold-steps", type=int, required=True)
    parser.add_argument("--joint-steps", type=int, required=True)
    parser.add_argument("--joint-loss", choices=("diffusion_nft", "refl"), default="diffusion_nft")
    parser.add_argument("--reward-weight", type=float, default=1.0)
    parser.add_argument("--inference-steps", type=int, default=4)
    main(parser.parse_args())
