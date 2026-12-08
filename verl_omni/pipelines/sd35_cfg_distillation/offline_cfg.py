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

"""Deterministic Euler path shared by search, collection and COCO evaluation."""

import time

import torch

from verl_omni.pipelines.diffusion_rollout_output import rollout_output


def run_euler(pipe, latents, timesteps, prompt, pooled, negative, neg_pooled, scale, mode):
    if len(timesteps) != 40 or len(pipe.scheduler.sigmas) != 41:
        raise ValueError("offline CFG requires exactly 40 scheduler updates")
    if pipe.od_config.dtype != torch.bfloat16 or mode not in ("image", "train", "val"):
        raise ValueError("invalid offline CFG request")
    if pipe.scheduler.config.get("stochastic_sampling", False):
        raise ValueError("stochastic scheduler incompatible with offline CFG")
    pipe.scheduler.set_begin_index(0)
    state_rows, guided_rows, conditional_rows = [], [], []
    if mode == "image":
        torch.npu.synchronize()
        denoise_start = time.perf_counter()
    nfe = 0
    for t in timesteps:
        x = latents.to(pipe.od_config.dtype)
        inputs = dict(
            hidden_states=x,
            timestep=t.expand(len(x)).to(x),
            encoder_hidden_states=prompt,
            pooled_projections=pooled,
            return_dict=False,
        )
        cond = pipe.predict_noise(**inputs)
        nfe += 1
        guided = cond
        if scale > 1:
            inputs.update(encoder_hidden_states=negative, pooled_projections=neg_pooled)
            uncond = pipe.predict_noise(**inputs)
            nfe += 1
            guided = pipe.combine_cfg_noise(cond, uncond, scale, False)
        if mode != "image":
            state_rows.append(x.detach().to(device="cpu", dtype=torch.bfloat16, copy=True))
            guided_rows.append(guided.detach().to(device="cpu", dtype=torch.bfloat16, copy=True))
            if mode == "val":
                conditional_rows.append(cond.detach().to(device="cpu", dtype=torch.bfloat16, copy=True))
        latents = pipe.scheduler.step(guided, t, latents, return_dict=False)[0]
    observed = dict(
        applied_cfg=torch.full((len(latents),), float(scale), dtype=torch.float32),
        nfe=torch.full((len(latents),), nfe, dtype=torch.int64),
    )
    if mode == "image":
        torch.npu.synchronize()
        denoise_seconds = time.perf_counter() - denoise_start
        timing = torch.full((len(latents),), denoise_seconds, dtype=torch.float64)
        return rollout_output(
            media=pipe._decode_latents(latents, "image"), rl=dict(observed, denoise_seconds=timing), to_cpu=True
        )
    size = len(latents)
    final = latents.detach().to(device="cpu", dtype=torch.bfloat16)
    fields = dict(
        observed,
        teacher_noise_pred=torch.stack(guided_rows, dim=1),
        sigmas=pipe.scheduler.sigmas.float().cpu().expand(size, -1),
        final_latent=final,
    )
    if conditional_rows:
        fields["conditional_noise_pred"] = torch.stack(conditional_rows, dim=1)
    return rollout_output(
        media=final,
        trajectory_latents=torch.stack(state_rows, dim=1),
        trajectory_timesteps=timesteps.float().cpu().expand(size, -1),
        prompt_embeddings=dict(prompt_embeds=prompt.cpu(), pooled_prompt_embeds=pooled.cpu()),
        rl=fields,
        to_cpu=True,
    )
