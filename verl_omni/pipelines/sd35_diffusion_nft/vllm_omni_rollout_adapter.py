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

from verl_omni.pipelines.diffusion_rollout_output import rollout_output
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb


@VllmOmniPipelineBase.register("StableDiffusion3Pipeline", algorithm="diffusion_nft")
class StableDiffusion3DiffusionNFT(StableDiffusion3PipelineWithLogProb):
    """DPM-Solver++(2M) rollout with the SD3 checkpoint's flow schedule."""

    supports_request_batch = True

    def __init__(self, *, od_config, prefix=""):
        StableDiffusion3Pipeline.__init__(self, od_config=od_config, prefix=prefix)

    def _guidance_scale_for_request(self, request_batch, default):
        sampling = request_batch.sampling_params_list[0]
        if request_batch.requests[0].request_id == DUMMY_DIFFUSION_REQUEST_ID or not sampling.guidance_scale_provided:
            return 1.0
        return sampling.guidance_scale

    def _sample_prepared(
        self,
        *,
        request_batch,
        latents,
        timesteps,
        prompt_embeds,
        pooled_prompt_embeds,
        prompt_embeds_mask,
        output_type,
        guidance_scale,
        negative_prompt_embeds,
        negative_pooled_prompt_embeds,
        negative_prompt_embeds_mask,
        **kwargs,
    ):
        if request_batch.requests[0].request_id == DUMMY_DIFFUSION_REQUEST_ID:
            return DiffusionOutput(output=self._decode_latents(latents, output_type), to_cpu=True)
        return self.sample_nft(
            latents,
            timesteps,
            prompt_embeds,
            pooled_prompt_embeds,
            prompt_embeds_mask,
            output_type,
            guidance_scale=guidance_scale,
            negative=negative_prompt_embeds,
            negative_pooled=negative_pooled_prompt_embeds,
            negative_mask=negative_prompt_embeds_mask,
        )

    def sample_nft(
        self,
        latents,
        timesteps,
        prompt,
        pooled,
        mask,
        output_type,
        *,
        guidance_scale=1.0,
        negative=None,
        negative_pooled=None,
        negative_mask=None,
    ):
        from .nft_solver import dpm2_step

        sigmas = self.scheduler.sigmas.detach().float().cpu().tolist()
        dtype = self._model_dtype()
        state = latents.to(dtype)
        embeddings = {"prompt_embeds": prompt, "pooled_prompt_embeds": pooled, "prompt_embeds_mask": mask}
        if guidance_scale > 1:
            if negative is None or negative_pooled is None:
                raise ValueError("SD3 DiffusionNFT CFG requires unconditional embeddings")
            embeddings.update(
                negative_prompt_embeds=negative,
                negative_pooled_prompt_embeds=negative_pooled,
                negative_prompt_embeds_mask=negative_mask,
            )
        previous_x0 = None
        for index, timestep in enumerate(timesteps):
            inputs = dict(
                hidden_states=state,
                timestep=timestep.expand(len(state)).to(state),
                encoder_hidden_states=prompt,
                pooled_projections=pooled,
                return_dict=False,
            )
            velocity = self.predict_noise(**inputs)
            if guidance_scale > 1:
                inputs.update(encoder_hidden_states=negative, pooled_projections=negative_pooled)
                unconditional = self.predict_noise(**inputs)
                velocity = self.combine_cfg_noise(velocity, unconditional, guidance_scale, False)
            state, previous_x0 = dpm2_step(state.float(), velocity.float(), sigmas, index, previous_x0)
            state = state.to(dtype)
        return rollout_output(
            media=self._decode_latents(state, output_type),
            prompt_embeddings=embeddings,
            rl={"latents_clean": state.float(), "train_timesteps": timesteps.expand(len(state), -1)},
            to_cpu=True,
        )
