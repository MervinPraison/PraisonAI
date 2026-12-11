"""One small adapter per diffusion pipeline family.

An adapter says which pipeline module gets the LoRA (``unet`` for SD 1.x/2.x
and SDXL, ``transformer`` for SD3, Flux, Qwen-Image and PixArt), how prompts
become the denoiser's conditioning, how pixels become latents, and which
objective trains it: ``ddpm`` (epsilon or v-prediction, read from the
scheduler config) or ``flow`` (rectified flow matching, the maths in
``flow_shift`` / ``flow_sigmas`` / ``flow_mix`` below, shared by every flow
family). Families whose transformer reads packed 2x2 latent patches (Flux,
Qwen-Image) pack and unpack inside ``predict``, so the trainer always sees
latents in their VAE shape. LoRA weights are added, switched and saved by the
adapter: through the pipeline's own ``save_lora_weights`` / ``load_lora_weights``
where diffusers has them, else as a plain PEFT folder (PixArt).

The registry is keyed by the pipeline class name in ``model_index.json``;
``image_family:`` in the config overrides it.

Heavy imports happen inside functions: importing this module needs nothing.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Mapping, Optional, Protocol, Sequence, Tuple


class PipelineAdapter(Protocol):
    denoiser: str                  # pipeline attribute that gets the LoRA
    objective: str                 # "ddpm" or "flow"
    lora_targets: Tuple[str, ...]  # default LoRA target modules
    timestep_scale: float          # flow only: the denoiser's timestep = sigma * this
    sample_kwargs: Dict[str, object]  # extra pipeline() arguments for the eval samples
    eval_steps: int                # eval sample steps when eval_inference_steps is not set

    def encode(self, pipe, prompts: Sequence[str], size: int) -> Dict[str, object]: ...

    def to_latents(self, pipe, pixels): ...

    def predict(self, pipe, noisy, timesteps, cond: Dict[str, object]): ...

    def add_lora(self, module, lora_config) -> None: ...

    def set_lora(self, module, enabled: bool) -> None: ...

    def save_lora(self, pipe, out: str, lora_config) -> None: ...


# -- shared maths (pure where it can be) -----------------------------------------
def flow_shift(scheduler_config: Mapping) -> float:
    """The static sigma shift used for training. A scheduler that shifts by image
    size at inference (``use_dynamic_shifting``: Flux, Qwen-Image) trains on
    unshifted sigmas, as diffusers' DreamBooth scripts do."""
    if scheduler_config.get("use_dynamic_shifting"):
        return 1.0
    return float(scheduler_config.get("shift", 1.0) or 1.0)


def shift_sigma(sigma, shift: float):
    """SD3's time shift ``shift * s / (1 + (shift - 1) * s)`` (floats or tensors)."""
    return shift * sigma / (1 + (shift - 1) * sigma)


def flow_sigmas(batch: int, gen, shift: float = 1.0):
    """Logit-normal sigmas in (0, 1), then shifted: one per sample, drawn from ``gen``."""
    import torch
    return shift_sigma(torch.sigmoid(torch.randn(batch, generator=gen)), shift)


def flow_mix(latents, noise, sigmas):
    """(noisy input, velocity target) of rectified flow:
    ``x_t = (1 - s) x0 + s noise`` and the target ``noise - x0``."""
    s = sigmas.view(-1, *[1] * (latents.dim() - 1))
    return (1 - s) * latents + s * noise, noise - latents


def packed_shape(channels: int, height: int, width: int) -> Tuple[int, int]:
    """(tokens, features) of latents packed into 2x2 patches (Flux, Qwen-Image)."""
    if height % 2 or width % 2:
        raise ValueError(f"Latents of {height}x{width} cannot be packed into 2x2 patches; "
                         "use a resolution that is a multiple of 16.")
    return (height // 2) * (width // 2), channels * 4


def pack_latents(x):
    """(B, C, H, W) -> (B, H/2 * W/2, 4C), the layout of diffusers' ``_pack_latents``."""
    b, c, h, w = x.shape
    tokens, feats = packed_shape(c, h, w)
    return x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(
        b, tokens, feats)


def unpack_latents(x, height: int, width: int):
    """The inverse of ``pack_latents`` for latents of ``height`` x ``width``."""
    b, _, feats = x.shape
    c = feats // 4
    return x.reshape(b, height // 2, width // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(
        b, c, height, width)


def learned_sigma(out_channels: int, latent_channels: int) -> bool:
    """True when the denoiser also predicts a variance (PixArt: 2x the latent channels);
    its first half is the noise prediction, the rest is dropped."""
    return out_channels == 2 * latent_channels


def size_condition(size: int) -> Tuple[Tuple[float, float], Tuple[float]]:
    """PixArt-alpha's (resolution, aspect ratio) micro-conditioning for square crops."""
    return (float(size), float(size)), (1.0,)


# -- adapters --------------------------------------------------------------------
class UNetAdapter:
    """Stable Diffusion 1.x / 2.x: CLIP text embeddings into a UNet."""

    denoiser = "unet"
    objective = "ddpm"
    lora_targets: Tuple[str, ...] = ("to_k", "to_q", "to_v", "to_out.0")
    timestep_scale = 1000.0
    sample_kwargs: Dict[str, object] = {}
    eval_steps = 25

    def __init__(self, options: Optional[Mapping] = None):
        self.options = dict(options or {})

    def _seq_kwargs(self) -> Dict[str, int]:
        n = self.options.get("max_sequence_length")
        return {"max_sequence_length": int(n)} if n else {}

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

    # LoRA plumbing through diffusers' PeftAdapterMixin and the pipeline's loader.
    def add_lora(self, module, lora_config):
        module.add_adapter(lora_config)

    def set_lora(self, module, enabled):
        (module.enable_adapters if enabled else module.disable_adapters)()

    def save_lora(self, pipe, out, lora_config):
        from diffusers.utils import convert_state_dict_to_diffusers
        from peft.utils import get_peft_model_state_dict
        from praisonai_train.train.llm.model_compat import accepted_params
        name = self.denoiser
        kw = {f"{name}_lora_layers": convert_state_dict_to_diffusers(
            get_peft_model_state_dict(getattr(pipe, name)))}
        save = type(pipe).save_lora_weights
        if f"{name}_lora_adapter_metadata" in accepted_params(save):  # keeps alpha on reload
            kw[f"{name}_lora_adapter_metadata"] = lora_config.to_dict()
        save(out, safe_serialization=True, **kw)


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


class FluxAdapter(FlowTransformerAdapter):
    """Flux.1: T5 + pooled CLIP text, packed latents with image/text position ids
    and, on guidance-distilled checkpoints (dev), the guidance embedding."""

    timestep_scale = 1.0  # the transformer multiplies by 1000 itself
    lora_targets = ("to_k", "to_q", "to_v", "to_out.0",
                    "add_k_proj", "add_q_proj", "add_v_proj", "to_add_out")

    def encode(self, pipe, prompts, size):
        emb, pooled, _ = pipe.encode_prompt(prompt=list(prompts), prompt_2=None,
                                            device=pipe.device, num_images_per_prompt=1,
                                            **self._seq_kwargs())
        return {"encoder_hidden_states": emb, "pooled_projections": pooled}

    def predict(self, pipe, noisy, timesteps, cond):
        import torch
        from diffusers import FluxPipeline
        b, _, h, w = noisy.shape
        tr, emb = pipe.transformer, cond["encoder_hidden_states"]
        guidance = None
        if tr.config.guidance_embeds:  # diffusers' DreamBooth default for FLUX.1-dev
            guidance = torch.full((b,), float(self.options.get("train_guidance_scale", 3.5)),
                                  device=noisy.device)
        out = tr(hidden_states=pack_latents(noisy), timestep=timesteps, guidance=guidance,
                 txt_ids=torch.zeros(emb.shape[1], 3, device=noisy.device, dtype=noisy.dtype),
                 img_ids=FluxPipeline._prepare_latent_image_ids(b, h // 2, w // 2, noisy.device,
                                                                noisy.dtype),
                 return_dict=False, **cond)[0]
        return unpack_latents(out, h, w)


class QwenImageAdapter(FlowTransformerAdapter):
    """Qwen-Image: Qwen2.5-VL prompt states with their mask, a 3D VAE (one frame)
    normalised by its per-channel latent mean/std, and packed latents."""

    timestep_scale = 1.0

    def encode(self, pipe, prompts, size):
        import torch
        emb, mask = pipe.encode_prompt(prompt=list(prompts), device=pipe.device,
                                       num_images_per_prompt=1, **self._seq_kwargs())
        if mask is None:  # the pipeline drops an all-ones mask; batches need one
            mask = torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device)
        return {"encoder_hidden_states": emb, "encoder_hidden_states_mask": mask}

    def to_latents(self, pipe, pixels):
        import torch
        vae = pipe.vae
        lat = vae.encode(pixels.unsqueeze(2).to(vae.device, vae.dtype)).latent_dist.sample()
        lat = lat.float()
        mean = torch.tensor(vae.config.latents_mean, device=lat.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=lat.device).view(1, -1, 1, 1, 1)
        return (lat - mean) / std

    def predict(self, pipe, noisy, timesteps, cond):
        b, _, _, h, w = noisy.shape  # (B, C, 1 frame, H, W)
        out = pipe.transformer(hidden_states=pack_latents(noisy[:, :, 0]), timestep=timesteps,
                               img_shapes=[(1, h // 2, w // 2)] * b, return_dict=False,
                               **cond)[0]
        return unpack_latents(out, h, w).unsqueeze(2)


def require_pipeline_class(adapter) -> None:
    """Refuse up front when the installed diffusers lacks the pipeline class an adapter
    needs (``pipeline_class``, set only by families newer than the ``[image]`` extra's
    diffusers floor), instead of failing inside ``from_pretrained``."""
    name = getattr(adapter, "pipeline_class", None)
    if not name:
        return
    import diffusers
    if not hasattr(diffusers, name):
        raise RuntimeError(f"{type(adapter).__name__} needs {name}, which is in diffusers>=0.43.0 "
                           f"(installed {getattr(diffusers, '__version__', 'unknown')}). "
                           "Upgrade: pip install -U diffusers")


class QwenImage21Adapter(QwenImageAdapter):
    """Qwen-Image-2.1: a Qwen3-VL prompt encoder, a 16x VAE and a single-stream
    transformer that reads the latents unpatched, one token per latent pixel (so no
    2x2 packing). The transformer also takes ``img_mask``: the encoder's image slots
    (none for text-to-image) followed by one slot per 2x2 group of latent tokens."""

    eval_steps = 40  # the pipeline's own default
    pipeline_class = "QwenImage21Pipeline"

    def encode(self, pipe, prompts, size):
        import torch
        emb, mask, image_pad = pipe.encode_prompt(prompt=list(prompts), device=pipe.device,
                                                  num_images_per_prompt=1)
        if mask is None:  # the pipeline drops an all-ones mask; batches need one
            mask = torch.ones(emb.shape[:2], dtype=torch.long, device=emb.device)
        return {"encoder_hidden_states": emb, "encoder_hidden_states_mask": mask.long(),
                "image_pad_mask": image_pad.long()}

    def to_latents(self, pipe, pixels):
        import torch
        if pixels.shape[1] == 3 and pipe.vae.config.in_channels == 4:
            # the VAE reads RGBA: training photos are opaque, alpha 255 = +1 in [-1, 1]
            pixels = torch.cat([pixels, torch.ones_like(pixels[:, :1])], 1)
        return super().to_latents(pipe, pixels)

    def predict(self, pipe, noisy, timesteps, cond):
        import torch
        b, c, _, h, w = noisy.shape  # (B, C, 1 frame, H, W)
        if h % 2 or w % 2:
            raise ValueError(f"Latents of {h}x{w} do not fit Qwen-Image-2.1; use a resolution "
                             "that is a multiple of 32.")
        cond = dict(cond)
        mask = cond.pop("encoder_hidden_states_mask").bool()
        img_mask = torch.cat([cond.pop("image_pad_mask").bool(),
                              torch.ones(b, h * w // 4, dtype=torch.bool, device=noisy.device)], 1)
        out = pipe.transformer(
            hidden_states=noisy[:, :, 0].reshape(b, c, h * w).transpose(1, 2),
            timestep=timesteps, img_shapes=[[(1, h, w)]] * b, img_mask=img_mask,
            encoder_hidden_states_mask=None if bool(mask.all()) else mask,
            return_dict=False, **cond)[0]
        return out[:, -h * w:].transpose(1, 2).reshape(b, c, 1, h, w)


class ZImageAdapter(FlowTransformerAdapter):
    """Z-Image (Turbo): a Qwen3 text encoder whose per-prompt states have different
    lengths (the pipeline hands the transformer a list), latents in VAE shape, and a
    transformer that takes a list of (C, 1, H, W) latents with ``t = 1 - sigma`` and
    predicts the NEGATIVE velocity, so ``predict`` returns ``-output``. Turbo is
    distilled: the pipeline's own example samples 8 steps with guidance 0."""

    timestep_scale = 1.0
    pipeline_class = "ZImagePipeline"
    eval_steps = 8
    sample_kwargs = {"guidance_scale": 0.0}

    def encode(self, pipe, prompts, size):
        import torch
        embeds = pipe.encode_prompt(prompt=list(prompts), device=pipe.device,
                                    do_classifier_free_guidance=False,
                                    **self._seq_kwargs())[0]
        n = max(e.shape[0] for e in embeds)
        mask = torch.tensor([[1] * e.shape[0] + [0] * (n - e.shape[0]) for e in embeds],
                            device=embeds[0].device)
        pad = [torch.nn.functional.pad(e, (0, 0, 0, n - e.shape[0])) for e in embeds]
        return {"encoder_hidden_states": torch.stack(pad), "encoder_hidden_states_mask": mask}

    def predict(self, pipe, noisy, timesteps, cond):
        import torch
        emb, mask = cond["encoder_hidden_states"], cond["encoder_hidden_states_mask"].bool()
        caps = [e[m] for e, m in zip(emb, mask)]
        out = pipe.transformer(list(noisy.unsqueeze(2).unbind(0)), 1 - timesteps, caps,
                               return_dict=False)[0]
        return -torch.stack([o.float() for o in out]).squeeze(2).to(noisy.dtype)


class PixArtAdapter(UNetAdapter):
    """PixArt-alpha / -sigma: a DiT on T5 states (with their mask), epsilon or v
    prediction, resolution/aspect micro-conditioning when the transformer uses it.
    diffusers has no LoRA loader for PixArt, so the LoRA is plain PEFT: saved as
    ``adapter_config.json`` + ``adapter_model.safetensors`` for
    ``peft.PeftModel.from_pretrained(pipe.transformer, folder)``."""

    denoiser = "transformer"
    sample_kwargs = {"use_resolution_binning": False}  # sample at the trained size

    def encode(self, pipe, prompts, size):
        import torch
        emb, mask, _, _ = pipe.encode_prompt(list(prompts), do_classifier_free_guidance=False,
                                             device=pipe.device, num_images_per_prompt=1,
                                             clean_caption=False, **self._seq_kwargs())
        cond = {"encoder_hidden_states": emb, "encoder_attention_mask": mask}
        if getattr(pipe.transformer, "use_additional_conditions", False):
            res, aspect = size_condition(size)
            n = len(prompts)
            cond["resolution"] = torch.tensor([res] * n, device=emb.device)
            cond["aspect_ratio"] = torch.tensor([aspect] * n, device=emb.device)
        return cond

    def predict(self, pipe, noisy, timesteps, cond):
        cond = dict(cond)
        added = {k: cond.pop(k, None) for k in ("resolution", "aspect_ratio")}
        tr = pipe.transformer
        out = tr(noisy, timestep=timesteps, added_cond_kwargs=added, return_dict=False,
                 **cond)[0]
        if learned_sigma(tr.config.out_channels, noisy.shape[1]):
            out = out.chunk(2, dim=1)[0]
        return out

    def add_lora(self, module, lora_config):
        from peft import inject_adapter_in_model
        inject_adapter_in_model(lora_config, module)

    def set_lora(self, module, enabled):
        from peft.tuners.tuners_utils import BaseTunerLayer
        for layer in module.modules():
            if isinstance(layer, BaseTunerLayer):
                layer.enable_adapters(enabled)

    def save_lora(self, pipe, out, lora_config):
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file
        state = get_peft_model_state_dict(getattr(pipe, self.denoiser))
        save_file({f"base_model.model.{k}": v.detach().contiguous().cpu()
                   for k, v in state.items()}, os.path.join(out, "adapter_model.safetensors"))
        lora_config.save_pretrained(out)


ADAPTERS = {
    "StableDiffusionPipeline": UNetAdapter,
    "StableDiffusionXLPipeline": SDXLAdapter,
    "StableDiffusion3Pipeline": FlowTransformerAdapter,
    "FluxPipeline": FluxAdapter,
    "QwenImagePipeline": QwenImageAdapter,
    "QwenImage21Pipeline": QwenImage21Adapter,
    "ZImagePipeline": ZImageAdapter,
    "PixArtAlphaPipeline": PixArtAdapter,
    "PixArtSigmaPipeline": PixArtAdapter,
}

FAMILIES = {
    "sd": "StableDiffusionPipeline", "sd1": "StableDiffusionPipeline",
    "sd2": "StableDiffusionPipeline", "sdxl": "StableDiffusionXLPipeline",
    "sd3": "StableDiffusion3Pipeline", "flux": "FluxPipeline",
    "qwen-image": "QwenImagePipeline", "qwen": "QwenImagePipeline",
    "qwen-image-2.1": "QwenImage21Pipeline", "qwen-image-21": "QwenImage21Pipeline",
    "z-image": "ZImagePipeline", "zimage": "ZImagePipeline", "z-image-turbo": "ZImagePipeline",
    "pixart": "PixArtSigmaPipeline", "pixart-sigma": "PixArtSigmaPipeline",
    "pixart-alpha": "PixArtAlphaPipeline",
}


def adapter_for(class_name: str, family: Optional[str] = None,
                options: Optional[Mapping] = None) -> PipelineAdapter:
    """The adapter for a pipeline class (``family`` — a short name or class — wins).
    ``options`` is the run config (``max_sequence_length``, ``train_guidance_scale``)."""
    name = str(family or class_name or "")
    name = FAMILIES.get(name.strip().lower().replace("_", "-"), name)
    if name in ADAPTERS:
        return ADAPTERS[name](options)
    raise ValueError(f"No image adapter for pipeline {name!r}. Set image_family "
                     f"to one of: {', '.join(sorted(FAMILIES))}.")


def pipeline_class_name(model: str) -> str:
    """``_class_name`` from the model's ``model_index.json`` (local folder or hub id)."""
    path = os.path.join(model, "model_index.json")
    if not os.path.isfile(path):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(model, "model_index.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh).get("_class_name", "")
