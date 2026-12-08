"""One small adapter per diffusion pipeline family.

An adapter says which pipeline module gets the LoRA (``unet`` for SD 1.x/2.x
and SDXL, ``transformer`` for SD3), how prompts become the denoiser's
conditioning, how pixels become latents, and which objective trains it:
``ddpm`` (epsilon or v-prediction, read from the scheduler config) or
``flow`` (rectified flow matching). LoRA weights are saved and loaded with the
pipeline's own ``save_lora_weights`` / ``load_lora_weights``.

The registry is keyed by the pipeline class name in ``model_index.json``;
``image_family:`` in the config overrides it. Families not implemented yet
raise NotImplementedError naming what is missing.

Heavy imports happen inside functions: importing this module needs nothing.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional, Protocol, Sequence, Tuple


class PipelineAdapter(Protocol):
    denoiser: str                  # pipeline attribute that gets the LoRA
    objective: str                 # "ddpm" or "flow"
    lora_targets: Tuple[str, ...]  # default LoRA target modules

    def encode(self, pipe, prompts: Sequence[str], size: int) -> Dict[str, object]: ...

    def to_latents(self, pipe, pixels): ...

    def predict(self, pipe, noisy, timesteps, cond: Dict[str, object]): ...


class UNetAdapter:
    """Stable Diffusion 1.x / 2.x: CLIP text embeddings into a UNet."""

    denoiser = "unet"
    objective = "ddpm"
    lora_targets: Tuple[str, ...] = ("to_k", "to_q", "to_v", "to_out.0")

    def encode(self, pipe, prompts, size):
        emb = pipe.encode_prompt(list(prompts), pipe.device, 1, False)[0]
        return {"encoder_hidden_states": emb}

    def to_latents(self, pipe, pixels):
        vae = pipe.vae
        lat = vae.encode(pixels.to(vae.device, vae.dtype)).latent_dist.sample()
        shift = getattr(vae.config, "shift_factor", None) or 0.0
        return (lat.float() - shift) * vae.config.scaling_factor

    def predict(self, pipe, noisy, timesteps, cond):
        return pipe.unet(noisy, timesteps, return_dict=False, **cond)[0]


class SDXLAdapter(UNetAdapter):
    """SDXL: two text encoders, pooled embeddings and size ids as extra conditioning."""

    def encode(self, pipe, prompts, size):
        emb, _, pooled, _ = pipe.encode_prompt(
            prompt=list(prompts), device=pipe.device, num_images_per_prompt=1,
            do_classifier_free_guidance=False)
        import torch
        ids = torch.tensor([[size, size, 0, 0, size, size]], dtype=emb.dtype,
                           device=emb.device).repeat(len(prompts), 1)
        return {"encoder_hidden_states": emb, "text_embeds": pooled, "time_ids": ids}

    def predict(self, pipe, noisy, timesteps, cond):
        cond = dict(cond)
        added = {"text_embeds": cond.pop("text_embeds"), "time_ids": cond.pop("time_ids")}
        return pipe.unet(noisy, timesteps, added_cond_kwargs=added, return_dict=False,
                         **cond)[0]


class FlowTransformerAdapter(UNetAdapter):
    """SD3 / SD3.5: an MMDiT transformer trained by flow matching."""

    denoiser = "transformer"
    objective = "flow"
    timestep_scale = 1000.0  # the pipeline passes sigma * 1000 as the timestep

    def encode(self, pipe, prompts, size):
        emb, _, pooled, _ = pipe.encode_prompt(
            prompt=list(prompts), prompt_2=None, prompt_3=None, device=pipe.device,
            num_images_per_prompt=1, do_classifier_free_guidance=False)
        return {"encoder_hidden_states": emb, "pooled_projections": pooled}

    def predict(self, pipe, noisy, timesteps, cond):
        return pipe.transformer(hidden_states=noisy, timestep=timesteps,
                                return_dict=False, **cond)[0]


ADAPTERS = {
    "StableDiffusionPipeline": UNetAdapter,
    "StableDiffusionXLPipeline": SDXLAdapter,
    "StableDiffusion3Pipeline": FlowTransformerAdapter,
}

# Families recognised but not implemented: what their adapter still needs.
NOT_IMPLEMENTED = {
    "FluxPipeline": "packed 2x2 latents, image/text position ids and the guidance "
                    "embedding (flow matching with timestep / 1000)",
    "QwenImagePipeline": "Qwen2.5-VL prompt encoding with its attention mask, packed "
                         "latents and the 3D VAE's per-channel latent mean/std",
    "PixArtSigmaPipeline": "T5 prompt encoding with its attention mask and the "
                           "resolution/aspect conditioning",
}

FAMILIES = {
    "sd": "StableDiffusionPipeline", "sd1": "StableDiffusionPipeline",
    "sd2": "StableDiffusionPipeline", "sdxl": "StableDiffusionXLPipeline",
    "sd3": "StableDiffusion3Pipeline", "flux": "FluxPipeline",
    "qwen-image": "QwenImagePipeline", "pixart": "PixArtSigmaPipeline",
}


def adapter_for(class_name: str, family: Optional[str] = None) -> PipelineAdapter:
    """The adapter for a pipeline class (``family`` — a short name or class — wins)."""
    name = str(family or class_name or "")
    name = FAMILIES.get(name.strip().lower().replace("_", "-"), name)
    if name in ADAPTERS:
        return ADAPTERS[name]()
    if name in NOT_IMPLEMENTED:
        raise NotImplementedError(f"task: image does not train {name} yet; its adapter "
                                  f"needs {NOT_IMPLEMENTED[name]}.")
    known = ", ".join(sorted(set(FAMILIES) - {f for f, c in FAMILIES.items()
                                              if c in NOT_IMPLEMENTED}))
    raise ValueError(f"No image adapter for pipeline {name!r}. Set image_family "
                     f"to one of: {known}.")


def pipeline_class_name(model: str) -> str:
    """``_class_name`` from the model's ``model_index.json`` (local folder or hub id)."""
    path = os.path.join(model, "model_index.json")
    if not os.path.isfile(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(model, "model_index.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh).get("_class_name", "")
