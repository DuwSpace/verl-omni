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

from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.pipelines.sd3_flow_grpo.diffusers_training_adapter import StableDiffusion3FlowGRPO


@DiffusionModelBase.register("StableDiffusion3Pipeline", algorithm="diffusion_nft")
class StableDiffusion3DiffusionNFTTraining(StableDiffusion3FlowGRPO):
    """Evaluate the native NFT engine's already noised state at its sampled time."""

    @classmethod
    def prepare_model_inputs(
        cls,
        module,
        model_config,
        latents,
        timesteps,
        prompt_embeds,
        prompt_embeds_mask,
        negative_prompt_embeds,
        negative_prompt_embeds_mask,
        micro_batch,
        step,
    ):
        if model_config.pipeline.guidance_scale != 1.0 or negative_prompt_embeds is not None:
            raise ValueError("Distilled SD3 DiffusionNFT requires conditional-only sampling")
        return cls.build_transformer_inputs(
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=micro_batch["pooled_prompt_embeds"],
        ), None

    @classmethod
    def forward(cls, module, model_config, model_inputs, negative_model_inputs=None):
        return module(**model_inputs)[0]
