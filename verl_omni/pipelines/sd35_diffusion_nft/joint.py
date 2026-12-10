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

"""Online grouped DiffusionNFT updates alongside a differentiable distillation loss."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors import safe_open

from verl_omni.trainer.diffusion.diffusion_algos import DiffusionNFTLoss
from verl_omni.trainer.diffusion.diffusion_trainer_utils import old_policy_decay
from verl_omni.workers.config.diffusion.actor import DiffusionLossConfig


class JointNFT:
    def __init__(self, generator, state=None):
        self.old = deepcopy(generator).eval().requires_grad_(False)
        self.reference = deepcopy(generator).eval().requires_grad_(False)
        if state is not None:
            set_peft_model_state_dict(self.old.net, state["old"])
            set_peft_model_state_dict(self.reference.net, state["reference"])
        self.config = SimpleNamespace(
            diffusion_loss=DiffusionLossConfig(
                loss_mode="diffusion_nft", mix_beta=0.1, adv_clip_max=5.0, ref_kl_coef=1e-4
            )
        )
        self.group_size = 24
        if self.group_size % dist.get_world_size():
            raise ValueError("The rollout group must be divisible across ranks")

    def state_dict(self):
        return {
            "old": get_peft_model_state_dict(self.old.net),
            "reference": get_peft_model_state_dict(self.reference.net),
        }

    @torch.no_grad()
    def refresh(self, current, joint_step):
        old = get_peft_model_state_dict(self.old.net)
        weights = get_peft_model_state_dict(current.net)
        decay = old_policy_decay(joint_step, "linear_to_0_5")
        for key, target in old.items():
            target.lerp_(weights[key].detach(), 1 - decay)

    def update(self, generator, optimizer, distill_loss, preference, sample, keys, joint_step, weight):
        from verl_omni.pipelines.sd35_dmdr.train import velocity

        device = distill_loss.device
        world = dist.get_world_size()
        local = self.group_size // world
        shard, index, caption = sample  # identical prompt on every rank; independent rank-specific noise
        with safe_open(str(shard), framework="pt") as store:
            cond = tuple(store.get_slice(k)[index : index + 1].to(device, torch.bfloat16) for k in keys)
        cond_batch = tuple(c.expand(local, -1, *c.shape[2:]).contiguous() for c in cond)
        optimizer.zero_grad(set_to_none=True)
        distill_loss.backward()
        with torch.no_grad():
            z = torch.randn(local, 16, 64, 64, device=device, dtype=torch.bfloat16)
            _, clean = self.old(z, cond_batch, 0, True)
            scores = torch.stack([preference(x[None], caption) for x in clean]).float()
            gathered = [torch.empty_like(scores) for _ in range(world)]
            dist.all_gather(gathered, scores)
            rewards = torch.cat(gathered)
            adv = DiffusionNFTLoss._compute_group_advantages(rewards, np.zeros(self.group_size, dtype=int), True, False)
            prob = DiffusionNFTLoss._advantage_to_reward_prob(adv, 5.0, "continuous").chunk(world)[dist.get_rank()]
            times = torch.tensor(self.old.sigmas[:-1], device=device).mul(1000).expand(local, -1)
            times = DiffusionNFTLoss._select_train_timesteps(times, 0.99)
        losses = []
        for timestep in times.T:
            t = timestep.float() / 1000
            scale = t.view(-1, 1, 1, 1)
            x0 = clean.float()
            xt = (1 - scale) * x0 + scale * torch.randn_like(x0)
            with torch.no_grad():
                old = velocity(self.old.net, xt, t, cond_batch).float()
                ref = velocity(self.reference.net, xt, t, cond_batch).float()
            pred = generator(xt, cond_batch, None, False, nft_sigma=t).float()
            loss, _ = DiffusionNFTLoss.compute_loss(
                forward_prediction=pred,
                old_prediction=old,
                ref_forward_prediction=ref,
                x0=x0,
                xt=xt,
                t_expanded=scale,
                reward_prob=prob,
                config=self.config,
            )
            (weight * loss / times.shape[1]).backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(
            [p for p in generator.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        self.refresh(generator.module, joint_step)
        nft_loss = torch.stack(losses).mean()
        stats = torch.stack([nft_loss, rewards.std()])
        dist.all_reduce(stats)
        stats /= world
        return (
            norm.item(),
            rewards.mean(),
            distill_loss.detach() + weight * nft_loss,
            {"nft_loss": stats[0].item(), "group_reward_std": stats[1].item(), "group_size": self.group_size},
        )
