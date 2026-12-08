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


@DiffusionModelBase.register("StableDiffusion3Pipeline", algorithm="offline_cfg")
class StableDiffusion3OfflineCFGTraining(StableDiffusion3FlowGRPO):
    """Offline states already contain the timestep and velocity target."""

    @staticmethod
    def lora_targets(module):
        """Return SD3 linear layers in attention, AdaLN and feed-forward blocks."""
        from .distill_lora import linear_targets

        return linear_targets(module)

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
        """Build one conditional DiT input per saved Euler state."""
        state = latents[:, step]
        return cls.build_transformer_inputs(
            latents=state,
            timesteps=timesteps[:, step].to(state),
            prompt_embeds=prompt_embeds,
            pooled_prompt_embeds=micro_batch["pooled_prompt_embeds"],
        ), None
