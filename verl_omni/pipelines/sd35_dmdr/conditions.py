"""Prepare the frozen SD3 negative condition once, outside the distributed training job."""

import argparse
from pathlib import Path


def prepare(base: Path, output: Path):
    import torch
    from diffusers import StableDiffusion3Pipeline
    from safetensors.torch import save_file

    pipe = StableDiffusion3Pipeline.from_pretrained(
        str(base), transformer=None, vae=None, torch_dtype=torch.bfloat16, local_files_only=True
    )
    with torch.inference_mode():
        embeddings, _, pooled, _ = pipe.encode_prompt(
            prompt="",
            prompt_2="",
            prompt_3="",
            device=torch.device("cpu"),
            do_classifier_free_guidance=False,
            max_sequence_length=256,
        )
    assert embeddings.shape == (1, 333, 4096) and pooled.shape == (1, 2048)
    tmp = output.with_suffix(".part")
    save_file({"prompt_embeds": embeddings.contiguous(), "pooled_prompt_embeds": pooled.contiguous()}, str(tmp))
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.base, args.output)
