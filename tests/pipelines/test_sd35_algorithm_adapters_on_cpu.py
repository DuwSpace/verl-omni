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

from types import SimpleNamespace

import pytest
import torch

from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb


@pytest.mark.parametrize(
    "algorithm,package",
    [
        ("flow_grpo", "sd3_flow_grpo"),
        ("offline_cfg", "sd35_cfg_distillation"),
        ("diffusion_nft", "sd35_diffusion_nft"),
    ],
)
def test_training_and_rollout_dispatch_by_architecture_and_algorithm(algorithm, package):
    architecture = "StableDiffusion3Pipeline"
    train = DiffusionModelBase.get_class_by_name(architecture, algorithm)
    rollout = VllmOmniPipelineBase.get_class(architecture, algorithm)
    assert train.__module__ == f"verl_omni.pipelines.{package}.diffusers_training_adapter"
    assert VllmOmniPipelineBase.get_pipeline_path(architecture, algorithm) == (
        f"verl_omni.pipelines.{package}.vllm_omni_rollout_adapter.{rollout.__name__}"
    )


def test_offline_adapter_builds_conditional_dit_input():
    adapter = DiffusionModelBase.get_class_by_name("StableDiffusion3Pipeline", "offline_cfg")
    states = torch.ones(2, 1, 3, dtype=torch.bfloat16)
    times = torch.tensor([[42.0], [55.0]])
    prompt, pooled = torch.ones(2, 3, 4), torch.zeros(2, 4)
    inputs, negative = adapter.prepare_model_inputs(
        None, None, states, times, prompt, None, None, None, {"pooled_prompt_embeds": pooled}, 0
    )
    torch.testing.assert_close(inputs["hidden_states"], states[:, 0])
    torch.testing.assert_close(inputs["timestep"], times[:, 0].to(states))
    assert inputs["pooled_projections"] is pooled
    assert inputs["encoder_hidden_states"] is prompt and negative is None


def test_nft_conditional_guidance_is_local_to_the_nft_rollout():
    nft = VllmOmniPipelineBase.get_class("StableDiffusion3Pipeline", "diffusion_nft")
    params = SimpleNamespace(guidance_scale_provided=True, guidance_scale=3.0)
    batch = SimpleNamespace(requests=[SimpleNamespace(request_id="real")], sampling_params_list=[params])
    assert StableDiffusion3PipelineWithLogProb._guidance_scale_for_request(None, batch, 2.0) == 3.0
    assert nft._guidance_scale_for_request(None, batch, 2.0) == 3.0
    params.guidance_scale_provided = False
    assert nft._guidance_scale_for_request(None, batch, 2.0) == 1.0


@pytest.mark.parametrize("scale,expected", [(1.0, 2.0), (3.0, 4.0)])
def test_sd35_nft_rollout_and_training_apply_same_guidance(scale, expected):
    """Train from the embeddings emitted by a single DPM update with known velocities."""
    rollout = VllmOmniPipelineBase.get_class("StableDiffusion3Pipeline", "diffusion_nft")
    adapter = DiffusionModelBase.get_class_by_name("StableDiffusion3Pipeline", "diffusion_nft")
    state = torch.zeros(2, 1, 1, 1)
    step = torch.tensor([1000.0])
    mask = torch.ones(2, 1)
    positive, negative = torch.full_like(state, 2.0), torch.ones_like(state)
    pipe = SimpleNamespace(
        scheduler=SimpleNamespace(sigmas=torch.tensor([1.0, 0.0])),
        _model_dtype=lambda: torch.float32,
        predict_noise=lambda **inputs: inputs["encoder_hidden_states"],
        combine_cfg_noise=lambda pos, neg, weight, rescale: neg + weight * (pos - neg),
        _decode_latents=lambda latents, _: latents,
    )
    cfg = SimpleNamespace(pipeline=SimpleNamespace(guidance_scale=scale))
    result = rollout.sample_nft(
        pipe,
        state,
        step,
        positive,
        mask,
        mask,
        "latent",
        guidance_scale=scale,
        negative=negative if scale > 1 else None,
        negative_pooled=mask if scale > 1 else None,
        negative_mask=mask if scale > 1 else None,
    )
    metadata = result.output["metadata"]
    torch.testing.assert_close(metadata["rl"]["latents_clean"], torch.full_like(state, -expected))
    embeds = metadata["prompt_embeddings"]
    pos, neg = adapter.prepare_model_inputs(
        None,
        cfg,
        state,
        step,
        embeds["prompt_embeds"],
        mask,
        embeds.get("negative_prompt_embeds"),
        embeds.get("negative_prompt_embeds_mask"),
        embeds,
        0,
    )
    assert (neg is None) == (scale == 1)
    gain = torch.tensor(1.0, requires_grad=True)

    def model(**inputs):
        return (gain * inputs["encoder_hidden_states"],)

    velocity = adapter.forward(model, cfg, pos, neg)
    torch.testing.assert_close(velocity, torch.full_like(state, expected))
    velocity.mean().backward()
    assert gain.grad.item() == expected
