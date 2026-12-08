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

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.sd3.pipeline_sd3 import StableDiffusion3Pipeline
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID

from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb


@VllmOmniPipelineBase.register("StableDiffusion3Pipeline", algorithm="offline_cfg")
class StableDiffusion3OfflineCFG(StableDiffusion3PipelineWithLogProb):
    """Single-replica deterministic rollout. Select explicitly through model.algorithm."""

    def __init__(self, *, od_config, prefix=""):
        from diffusers import FlowMatchEulerDiscreteScheduler

        StableDiffusion3Pipeline.__init__(self, od_config=od_config, prefix=prefix)
        if not isinstance(self.scheduler, FlowMatchEulerDiscreteScheduler):
            raise TypeError("unexpected SD3 scheduler")

    def _sample_prepared(
        self,
        *,
        request_batch,
        latents,
        timesteps,
        prompt_embeds,
        pooled_prompt_embeds,
        negative_prompt_embeds,
        negative_pooled_prompt_embeds,
        guidance_scale,
        output_type,
        **kwargs,
    ):
        from .offline_cfg import run_euler

        if request_batch.requests[0].request_id == DUMMY_DIFFUSION_REQUEST_ID:
            return DiffusionOutput(output=self._decode_latents(latents, output_type), to_cpu=True)
        modes = {(p.extra_args or {}).get("offline_cfg_mode", "image") for p in request_batch.sampling_params_list}
        if len(modes) != 1:
            raise ValueError("packed offline CFG requests must share one output mode")
        return run_euler(
            self,
            latents,
            timesteps,
            prompt_embeds,
            pooled_prompt_embeds,
            negative_prompt_embeds,
            negative_pooled_prompt_embeds,
            guidance_scale,
            modes.pop(),
        )
