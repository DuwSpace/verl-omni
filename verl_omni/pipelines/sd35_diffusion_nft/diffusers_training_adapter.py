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
        inputs = cls.build_transformer_inputs(
            latents=latents,
            timesteps=timesteps,
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=micro_batch["pooled_prompt_embeds"],
        )
        negative_inputs = None
        if model_config.pipeline.guidance_scale > 1:
            if negative_prompt_embeds is None or micro_batch.get("negative_pooled_prompt_embeds") is None:
                raise ValueError("SD3 DiffusionNFT CFG requires negative sequence and pooled embeddings from rollout")
            negative_inputs = cls.build_transformer_inputs(
                latents=latents,
                timesteps=timesteps,
                prompt_embeds=negative_prompt_embeds,
                pooled_prompt_embeds=micro_batch["negative_pooled_prompt_embeds"],
            )
        return inputs, negative_inputs

    @classmethod
    def forward(cls, module, model_config, model_inputs, negative_model_inputs=None):
        conditional = module(**model_inputs)[0]
        if model_config.pipeline.guidance_scale > 1:
            if negative_model_inputs is None:
                raise ValueError("SD3 DiffusionNFT CFG requires unconditional inputs")
            unconditional = module(**negative_model_inputs)[0]
            return unconditional + model_config.pipeline.guidance_scale * (conditional - unconditional)
        return conditional
