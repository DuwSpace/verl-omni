"""Differentiable PickScore for square SD3 images. Frozen weights preserve the latent gradient."""

import torch
from diffusers import AutoencoderKL
from torch.nn import functional as F
from transformers import CLIPModel, CLIPProcessor

from verl_omni.utils.reward_score.pickscore_reward import _feature_tensor, _pairwise_pickscore


class Preference(torch.nn.Module):
    def __init__(self, base, weights, processor):
        super().__init__()
        self.vae = AutoencoderKL.from_pretrained(base, subfolder="vae", torch_dtype=torch.bfloat16)
        self.model = CLIPModel.from_pretrained(weights, torch_dtype=torch.bfloat16)
        self.processor = CLIPProcessor.from_pretrained(processor)
        image = self.processor.image_processor
        self.size = image.crop_size["height"]
        self.register_buffer("mean", torch.tensor(image.image_mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(image.image_std).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    def forward(self, latent, caption):
        z = latent / self.vae.config.scaling_factor + self.vae.config.shift_factor
        image = self.vae.decode(z, return_dict=False)[0].float().mul(0.5).add(0.5).clamp(0, 1)
        image = F.interpolate(image, size=(self.size, self.size), mode="bicubic", align_corners=False, antialias=True)
        pixels = ((image.clamp(0, 1) - self.mean) / self.std).to(torch.bfloat16)
        with torch.no_grad():
            tokens = self.processor.tokenizer(caption, truncation=True, max_length=77, return_tensors="pt")
            text = _feature_tensor(self.model.get_text_features(**tokens.to(latent.device)))
        visual = _feature_tensor(self.model.get_image_features(pixel_values=pixels))
        return _pairwise_pickscore(text.float(), visual.float(), self.model.logit_scale.float().exp()).mean()
