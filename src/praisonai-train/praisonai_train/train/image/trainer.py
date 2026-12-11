"""LoRA fine-tuning of text-to-image diffusion models (``task: image``).

diffusers + peft, a plain PyTorch loop (unsloth has no image generation).
Which module gets the LoRA, how prompts are encoded and which objective trains
it come from a per-family adapter (see ``adapters.py``), chosen from the
pipeline class in ``model_index.json``; ``image_family`` overrides it.

Data: ``dataset`` is a hub id, a json/jsonl/csv/parquet file, or a folder of
images. A folder's captions come from ``metadata.jsonl`` (``file_name`` + a
caption field) or a ``<image>.txt`` next to each image. Columns are found by
alias: image (image, file, path, file_name, image_path) and caption (text,
caption, prompt); ``image_column`` / ``caption_column`` override. Relative
image paths are read from the data file's folder. ``instance_prompt`` is the
caption of every image that has none (DreamBooth-style folders).

Every run scores the base and the tuned model the same way and writes both to
``eval.json`` beside the LoRA: the held-out denoising loss (same latents,
noise and timesteps for both), sample grids (``samples_base.png`` and
``samples_tuned.png``, same prompts and seed) and, when ``eval_clip_model`` is
set, the CLIP score of those samples against their prompts. With
``eval_subject_model`` (a DINOv2 id) it adds ``subject_fidelity``: the mean
DINOv2 cosine of the samples to the instance photos (rows captioned
``instance_prompt``), off when there are none; CLIP can fall while it rises.

Config keys (defaults in DEFAULTS):
  model_name            diffusers pipeline id or folder (``model`` also works)
  dataset               hub id, data file or image folder; ``max_samples`` caps rows
  image_column, caption_column, instance_prompt   see Data above
  image_family          sd | sd1 | sd2 | sdxl | sd3 | flux | qwen-image |
                        qwen-image-2.1 | z-image | pixart (= pixart-sigma) |
                        pixart-alpha (or a pipeline class name)
  max_sequence_length   text tokens for Flux / Qwen-Image / PixArt prompts
                        (default: the pipeline's own)
  train_guidance_scale  Flux guidance-distilled checkpoints (dev): the guidance
                        embedding value while training (default 3.5)
  resolution            square training size in pixels (Flux / Qwen-Image: a
                        multiple of 16, their latents are packed 2x2; Qwen-Image-2.1: 32)
  center_crop           centre crop after resizing (False: random crop)
  random_flip           horizontal flip half of the time (on the cached latent
                        when cache_latents is on)
  cache_latents         encode every image with the VAE once, before training
  train_batch_size, gradient_accumulation_steps, max_steps, learning_rate,
  max_grad_norm, seed
  lora_r, lora_alpha, lora_dropout, lora_target_modules (default: attention
                        to_q/to_k/to_v/to_out.0), peft_kwargs
  gradient_checkpointing   trade compute for memory on the denoiser
  mixed_precision       no | fp16 | bf16 (frozen weights in that dtype + autocast)
  prediction_type       epsilon | v_prediction (default: the scheduler's own)
  device                cuda / mps / cpu (default: the best available)
  eval_size             held-out share (or count) of the rows for the loss
  eval_prompts          sample prompts (default: up to eval_num_prompts held-out
                        captions, else instance_prompt)
  eval_num_prompts, eval_inference_steps, eval_guidance_scale
  eval_clip_model       CLIP id for the CLIP score (off when unset)
  eval_subject_model    DINOv2 id for subject_fidelity (off when unset)
  output_dir, final_model_dir, logging_steps, model_kwargs
  hf_model_name         upload the LoRA folder to this hub repo (hf_private, hf_token)

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import json
import logging
import os
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from praisonai_train.train import _st_common as common
from praisonai_train.train.image import adapters
from praisonai_train.train.tasks import cli

logger = logging.getLogger(__name__)

INSTALL_HINT = "pip install 'praisonai-train[image]'"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "image": ("image", "file", "path", "file_name", "image_path"),
    "caption": ("text", "caption", "prompt"),
}
DEFAULTS = {
    "resolution": 512, "center_crop": True, "random_flip": False, "cache_latents": True,
    "train_batch_size": 1, "gradient_accumulation_steps": 1, "max_steps": 500,
    "learning_rate": 1e-4, "max_grad_norm": 1.0, "seed": 3407,
    "lora_r": 16, "lora_alpha": 16, "lora_dropout": 0.0,
    "gradient_checkpointing": False, "mixed_precision": "no",
    "eval_size": 0.1, "eval_num_prompts": 4,
    "output_dir": "outputs", "logging_steps": 10,
}


# -- data (pure) ---------------------------------------------------------------
def folder_rows(path: str) -> List[dict]:
    """Rows of an image folder: ``metadata.jsonl`` if present, else every image
    (with the text of a same-named ``.txt`` as its caption)."""
    meta = os.path.join(path, "metadata.jsonl")
    if os.path.isfile(meta):
        with open(meta, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        return [{**r, "file_name": os.path.join(path, r["file_name"])}
                if "file_name" in r else r for r in rows]
    rows = []
    for name in sorted(os.listdir(path)):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in IMAGE_EXTS:
            continue
        row = {"image": os.path.join(path, name)}
        side = os.path.join(path, stem + ".txt")
        if os.path.isfile(side):
            with open(side, encoding="utf-8") as fh:
                row["text"] = fh.read().strip()
        rows.append(row)
    if not rows:
        raise ValueError(f"No images ({', '.join(IMAGE_EXTS)}) in {path}.")
    return rows


def resolve_columns(column_names: Sequence[str], config: Optional[Mapping] = None
                    ) -> Dict[str, str]:
    """image -> column, caption -> column (caption optional with instance_prompt)."""
    config = config or {}
    required = ("image",) if config.get("instance_prompt") else ("image", "caption")
    return common.resolve_roles(column_names, COLUMN_ALIASES, required, config,
                                hint="Name them image/text (or file/caption, path/prompt), "
                                     "set instance_prompt for uncaptioned images, or ")


def records(rows: Sequence[Mapping], config: Mapping) -> List[Tuple[object, str]]:
    """(image value, caption) per row; empty captions get ``instance_prompt``."""
    if not rows:
        raise ValueError("The dataset has no rows.")
    columns = sorted({k for r in rows for k in r})
    roles = resolve_columns(columns, config)
    out = []
    for r in rows:
        caption = r.get(roles["caption"]) if "caption" in roles else None
        caption = str(caption).strip() if caption else (config.get("instance_prompt") or "")
        if not caption:
            raise ValueError("A row has no caption; set instance_prompt.")
        out.append((r[roles["image"]], caption))
    return out


def split_indices(n: int, eval_size, seed: int) -> Tuple[List[int], List[int]]:
    """(train, held-out) row indices; eval_size is a share (<1) or a count."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    size = float(eval_size or 0)
    k = int(size) if size >= 1 else int(round(size * n))
    if size > 0 and n > 1:
        k = min(max(k, 1), n - 1)
    else:
        k = 0
    return sorted(order[k:]), sorted(order[:k])


def eval_prompts(config: Mapping, heldout_captions: Sequence[str]) -> List[str]:
    given = config.get("eval_prompts")
    if given:
        return [given] if isinstance(given, str) else [str(p) for p in given]
    pool = list(dict.fromkeys(heldout_captions)) or (
        [config["instance_prompt"]] if config.get("instance_prompt") else [])
    return pool[: int(config.get("eval_num_prompts") or 4)]


# -- images (PIL / torch) ----------------------------------------------------------
def open_image(value, base_dir: str = ""):
    from PIL import Image
    if isinstance(value, Mapping):  # datasets' {"bytes": ..., "path": ...}
        if value.get("bytes"):
            import io
            value = Image.open(io.BytesIO(value["bytes"]))
        else:
            value = value["path"]
    if isinstance(value, str):
        value = Image.open(value if os.path.isabs(value) else os.path.join(base_dir, value))
    return value.convert("RGB")


def to_pixels(img, resolution: int, center_crop: bool, rng: random.Random):
    """Resize the short side to ``resolution``, crop square, scale to [-1, 1] (CHW)."""
    import numpy as np
    import torch
    from PIL import Image
    w, h = img.size
    scale = resolution / min(w, h)
    img = img.resize((max(resolution, round(w * scale)), max(resolution, round(h * scale))),
                     Image.BICUBIC)
    w, h = img.size
    left = (w - resolution) // 2 if center_crop else rng.randint(0, w - resolution)
    top = (h - resolution) // 2 if center_crop else rng.randint(0, h - resolution)
    img = img.crop((left, top, left + resolution, top + resolution))
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def cat_padded(tensors):
    """Concatenate on dim 0, zero-padding dim 1 to the longest: prompt states and
    masks of captions encoded in different batches can differ in length."""
    import torch
    if tensors[0].dim() > 1:
        n = max(t.shape[1] for t in tensors)
        tensors = [torch.nn.functional.pad(t, [0, 0] * (t.dim() - 2) + [0, n - t.shape[1]])
                   for t in tensors]
    return torch.cat(tensors)


def log_step(step: int, loss: float, logging_steps: int) -> None:
    """``step N: loss X`` on step 1 and every ``logging_steps``, flushed at once:
    under nohup stdout is a block-buffered file and a stall watchdog reads it."""
    if step == 1 or step % max(1, int(logging_steps)) == 0:
        print(f"step {step}: loss {loss:.4f}", flush=True)


def make_grid(images):
    from PIL import Image
    cols = min(4, len(images))
    rows = (len(images) + cols - 1) // cols
    w, h = images[0].size
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(images):
        grid.paste(im, ((i % cols) * w, (i // cols) * h))
    return grid


def clip_score(model_name: str, images, prompts: Sequence[str]) -> float:
    """Mean CLIP image-text cosine x 100 (clipped at 0), the usual CLIP score."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(model_name).eval()
    proc = CLIPProcessor.from_pretrained(model_name)
    inputs = proc(text=list(prompts), images=list(images), return_tensors="pt",
                  padding=True, truncation=True)
    with torch.no_grad():
        out = model(**inputs)
    img = torch.nn.functional.normalize(out.image_embeds, dim=-1)
    txt = torch.nn.functional.normalize(out.text_embeds, dim=-1)
    return float((img * txt).sum(-1).clamp(min=0).mean() * 100)


def instance_images(recs, config: Mapping) -> list:
    """The subject photos: images whose caption is ``instance_prompt``."""
    prompt = config.get("instance_prompt")
    return [im for im, cap in recs if prompt and cap == prompt]


def dino_embed(model_name: str, images):
    """DINOv2 image embeddings (the CLS token), one row per image."""
    import torch
    from transformers import AutoImageProcessor, AutoModel
    model = AutoModel.from_pretrained(model_name).eval()
    proc = AutoImageProcessor.from_pretrained(model_name)
    with torch.no_grad():
        out = model(**proc(images=list(images), return_tensors="pt"))
    return out.last_hidden_state[:, 0]


def subject_fidelity(model_name: str, images, references) -> float:
    """Mean DINOv2 cosine of every sample to every instance photo (DreamBooth's DINO score)."""
    import torch
    emb = torch.nn.functional.normalize(
        dino_embed(model_name, list(images) + list(references)).float(), dim=-1)
    gen, ref = emb[: len(images)], emb[len(images):]
    return float((gen @ ref.T).mean())


def sample_scores(config: Mapping, images, prompts: Sequence[str], references) -> dict:
    """CLIP score and subject fidelity of the samples, each only when configured."""
    res = {}
    if config.get("eval_clip_model") and prompts:
        res["clip_score"] = clip_score(config["eval_clip_model"], images, prompts)
    if config.get("eval_subject_model") and references and images:
        res["subject_fidelity"] = subject_fidelity(config["eval_subject_model"],
                                                   images, references)
    return res


class ImageTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: image``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS,
                                         "a text-to-image diffusion")
        if self.config["mixed_precision"] not in ("no", "fp16", "bf16"):
            raise ValueError("mixed_precision must be no, fp16 or bf16.")
        self.pipe = self.adapter = self._ddpm = None

    # -- model ------------------------------------------------------------
    def load_model(self):
        try:
            import torch
            from diffusers import DiffusionPipeline
            from peft import LoraConfig
        except ImportError as exc:
            raise RuntimeError(f"diffusers and peft are needed: {INSTALL_HINT}") from exc
        cfg = self.config
        self.adapter = adapters.adapter_for(
            "" if cfg.get("image_family") else adapters.pipeline_class_name(cfg["model_name"]),
            cfg.get("image_family"), cfg)
        adapters.require_pipeline_class(self.adapter)
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(
            cfg["mixed_precision"], torch.float32)
        pipe = DiffusionPipeline.from_pretrained(cfg["model_name"], torch_dtype=dtype,
                                                 **(cfg.get("model_kwargs") or {}))
        pipe.set_progress_bar_config(disable=True)
        device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else
                                       "mps" if torch.backends.mps.is_available() else "cpu")
        pipe.to(device)
        if dtype is torch.float16 and getattr(pipe.vae.config, "force_upcast", False):
            pipe.vae.to(torch.float32)  # SDXL's VAE overflows in fp16 (bf16 has the range)
        for part in pipe.components.values():
            if isinstance(part, torch.nn.Module):
                part.requires_grad_(False)
        den = getattr(pipe, self.adapter.denoiser)
        lora = common.lora_kwargs(cfg)
        lora.setdefault("target_modules", list(self.adapter.lora_targets))
        lora.setdefault("init_lora_weights", "gaussian")
        self.lora_config = LoraConfig(**lora)
        self.adapter.add_lora(den, self.lora_config)
        for p in den.parameters():
            if p.requires_grad:  # LoRA weights train in fp32
                p.data = p.data.float()
        if cfg["gradient_checkpointing"]:
            den.enable_gradient_checkpointing()
        self.pipe = pipe
        return pipe

    # -- data -------------------------------------------------------------
    def load_dataset(self):
        """(train, held-out) lists of (PIL image, caption)."""
        cfg = self.config
        path = common.local_dataset_path(cfg)
        if path and os.path.isdir(path):
            base = os.path.abspath(path)
            rows = folder_rows(base)
        else:
            ds = common.load_raw_dataset(cfg)
            rows = [dict(r) for r in ds]
            base = os.path.dirname(os.path.abspath(path)) if path else ""
        if cfg.get("max_samples"):
            rows = rows[: int(cfg["max_samples"])]
        recs = [(open_image(v, base), c) for v, c in records(rows, cfg)]
        train, held = split_indices(len(recs), cfg.get("eval_size"), int(cfg["seed"]))
        return [recs[i] for i in train], [recs[i] for i in held]

    def _encode(self, recs, rng):
        """Per row: pixels or cached latents, and the prompt conditioning (encoded once)."""
        import torch
        cfg, pipe, ad = self.config, self.pipe, self.adapter
        res = int(cfg["resolution"])
        crop, bs = bool(cfg["center_crop"]), max(1, int(cfg["train_batch_size"]))
        with torch.no_grad():
            if cfg["cache_latents"]:  # a batch at a time: never every full-size pixel tensor
                pixels = [lat for i in range(0, len(recs), bs) for lat in ad.to_latents(
                    pipe, torch.stack([to_pixels(img, res, crop, rng) for img, _ in recs[i:i + bs]])
                ).unsqueeze(1).cpu()]
            else:
                pixels = [to_pixels(img, res, crop, rng) for img, _ in recs]
            caps = sorted({c for _, c in recs})
            conds: Dict[str, dict] = {}
            for i in range(0, len(caps), bs):
                enc = ad.encode(pipe, caps[i:i + bs], res)
                for j, cap in enumerate(caps[i:i + bs]):
                    conds[cap] = {k: v[j:j + 1].cpu() for k, v in enc.items()}
        return [(px, conds[c]) for px, (_, c) in zip(pixels, recs)]

    def _batch(self, items, flips: Sequence[bool]):
        import torch
        dev = self.pipe.device
        x = []
        for (px, _), flip in zip(items, flips):
            px = px if self.config["cache_latents"] else px.unsqueeze(0)
            x.append(torch.flip(px, dims=[-1]) if flip else px)
        x = torch.cat(x).to(dev)
        if not self.config["cache_latents"]:
            x = self.adapter.to_latents(self.pipe, x)
        cond = {k: cat_padded([c[k] for _, c in items]).to(dev) for k in items[0][1]}
        return x, cond

    # -- objective --------------------------------------------------------
    def denoise_loss(self, latents, cond, gen):
        """MSE of the denoiser against the objective's target (noise drawn from ``gen``)."""
        import torch
        ad, pipe = self.adapter, self.pipe
        b = latents.shape[0]
        noise = torch.randn(latents.shape, generator=gen).to(latents.device)
        if ad.objective == "flow":
            s = adapters.flow_sigmas(b, gen, adapters.flow_shift(pipe.scheduler.config)
                                     ).to(latents.device)
            noisy, target = adapters.flow_mix(latents, noise, s)
            t = s * ad.timestep_scale
        else:
            sched = self._ddpm
            t = torch.randint(0, sched.config.num_train_timesteps, (b,),
                              generator=gen).to(latents.device)
            noisy = sched.add_noise(latents, noise, t)
            kind = self.config.get("prediction_type") or sched.config.prediction_type
            if kind == "epsilon":
                target = noise
            elif kind == "v_prediction":
                target = sched.get_velocity(latents, noise, t)
            else:
                raise ValueError(f"prediction_type {kind!r} is not epsilon or v_prediction.")
        dtype = next(getattr(pipe, ad.denoiser).parameters()).dtype
        pred = ad.predict(pipe, noisy.to(dtype), t, {k: v.to(dtype) if v.is_floating_point()
                                                      else v for k, v in cond.items()})
        return torch.nn.functional.mse_loss(pred.float(), target.float())

    def heldout_loss(self, items) -> Optional[float]:
        """Mean denoising loss over held-out rows; the same noise every call."""
        import torch
        if not items:
            return None
        gen = torch.Generator().manual_seed(int(self.config["seed"]) + 1)
        bs = max(1, int(self.config["train_batch_size"]))
        total = 0.0
        with torch.no_grad(), self._autocast():
            for i in range(0, len(items), bs):
                chunk = items[i:i + bs]
                x, cond = self._batch(chunk, [False] * len(chunk))
                total += float(self.denoise_loss(x, cond, gen)) * len(chunk)
        return total / len(items)

    def _autocast(self):
        import torch
        mp = self.config["mixed_precision"]
        return torch.autocast(self.pipe.device.type, enabled=mp != "no",
                              dtype=torch.bfloat16 if mp == "bf16" else torch.float16)

    def samples(self, prompts: Sequence[str], tag: str, out: str):
        import torch
        if not prompts:
            return []
        cfg = self.config
        kw = {"num_inference_steps": int(cfg.get("eval_inference_steps") or self.adapter.eval_steps),
              "height": int(cfg["resolution"]), "width": int(cfg["resolution"])}
        kw.update(self.adapter.sample_kwargs)
        if cfg.get("eval_guidance_scale") is not None:
            kw["guidance_scale"] = float(cfg["eval_guidance_scale"])
        gens = [torch.Generator().manual_seed(int(cfg["seed"]) + i) for i in range(len(prompts))]
        # autocast like training: an upcast VAE then takes the pipeline's half latents
        with torch.no_grad(), self._autocast():
            images = self.pipe(prompt=list(prompts), generator=gens, **kw).images
        make_grid(images).save(os.path.join(out, f"samples_{tag}.png"))
        return images

    # -- run --------------------------------------------------------------
    def train(self):
        """Run the timeline (see ``timeline.py``): a rerun of the same config
        continues where it stopped; the loop resumes from its last checkpoint
        (LoRA weights, optimizer, scaler and data order every ``save_steps``)."""
        import torch
        from diffusers import DDPMScheduler
        cfg = self.config
        tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        torch.manual_seed(int(cfg["seed"]))
        pipe = self.pipe or self.load_model()
        den = getattr(pipe, self.adapter.denoiser)
        if self.adapter.objective == "ddpm":
            self._ddpm = DDPMScheduler.from_config(pipe.scheduler.config)
        train_recs, held_recs = self.load_dataset()
        if not train_recs:
            raise ValueError("No training rows left after the held-out split.")
        rng = random.Random(int(cfg["seed"]))
        train_items, held_items = self._encode(train_recs, rng), self._encode(held_recs, rng)
        prompts = eval_prompts(cfg, [c for _, c in held_recs])
        subject = instance_images(train_recs + held_recs, cfg)
        out = common.output_dir(cfg)
        os.makedirs(out, exist_ok=True)
        report = {"model": cfg["model_name"], "adapter": type(self.adapter).__name__,
                  "train_rows": len(train_items), "eval_rows": len(held_items),
                  "eval_prompts": prompts, "steps": int(cfg["max_steps"])}

        def evaluate(tag):
            def run():
                den.eval()
                res = {"denoise_loss": self.heldout_loss(held_items)}
                images = self.samples(prompts, tag, out)
                res.update(sample_scores(cfg, images, prompts, subject))
                return {k: v for k, v in res.items() if v is not None}
            return run

        self.adapter.set_lora(den, False)  # base = the model as downloaded
        report["base"] = tl.run("base_eval", evaluate("base"))
        self.adapter.set_lora(den, True)
        params = {n: p for n, p in den.named_parameters() if p.requires_grad}
        report["train"] = tl.run(
            "train", lambda: self._fit(tl, den, params, train_items, rng),
            restore=lambda _: self._restore(tl, params))
        report["tuned"] = tl.run("tuned_eval", evaluate("tuned"))
        tl.run("save", lambda: self.save_lora(out))
        common.write_report(out, report)
        from praisonai_train.train import model_card
        model_card.write(out, {"task": "image", **cfg}, report, common.hub_repo(cfg) or out)
        common.print_report(report, ("denoise_loss", "clip_score", "subject_fidelity"))
        tl.run("report", lambda: report)
        return common.finish(tl, cfg)

    def _fit(self, tl, den, params, train_items, rng) -> dict:
        import torch
        cfg, pipe = self.config, self.pipe
        opt = torch.optim.AdamW(list(params.values()), lr=float(cfg["learning_rate"]))
        fp16_scaler = torch.amp.GradScaler("cuda", enabled=cfg["mixed_precision"] == "fp16"
                                           and pipe.device.type == "cuda")
        accum, bs = max(1, int(cfg["gradient_accumulation_steps"])), max(1, int(cfg["train_batch_size"]))
        gen = torch.Generator().manual_seed(int(cfg["seed"]))
        order: List[int] = []
        first, last = 1, int(cfg["max_steps"])
        state = self._restore(tl, params)
        if state:
            opt.load_state_dict(state["optimizer"])
            fp16_scaler.load_state_dict(state["scaler"])
            gen.set_state(state["generator"])
            rng.setstate(state["rng"])
            order, first = list(state["order"]), int(state["step"]) + 1
        every = int(cfg.get("save_steps") or 200)
        den.train()
        for step in range(first, last + 1):
            for _ in range(accum):
                while len(order) < bs:
                    order += torch.randperm(len(train_items), generator=gen).tolist()
                idx, order = order[:bs], order[bs:]
                flips = [bool(cfg["random_flip"]) and rng.random() < 0.5 for _ in idx]
                x, cond = self._batch([train_items[i] for i in idx], flips)
                with self._autocast():
                    loss = self.denoise_loss(x, cond, gen) / accum
                fp16_scaler.scale(loss).backward()
            fp16_scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(params.values()), float(cfg["max_grad_norm"]))
            fp16_scaler.step(opt)
            fp16_scaler.update()
            opt.zero_grad(set_to_none=True)
            log_step(step, loss.item() * accum, int(cfg["logging_steps"]))
            if step % every == 0 or step == last:
                self._checkpoint(tl, step, {
                    "params": {n: p.detach().cpu() for n, p in params.items()},
                    "optimizer": opt.state_dict(), "scaler": fp16_scaler.state_dict(),
                    "generator": gen.get_state(), "rng": rng.getstate(),
                    "order": order, "step": step})
        den.eval()
        return {"global_step": last}

    def _checkpoint(self, tl, step: int, state: dict) -> None:
        """Write ``checkpoint-<step>/state.pt`` atomically; keep the newest
        ``save_total_limit`` (default 2)."""
        import shutil

        import torch
        final = os.path.join(tl.checkpoint_dir, f"checkpoint-{step}")
        tmp = f"{final}.tmp"
        os.makedirs(tmp, exist_ok=True)
        torch.save(state, os.path.join(tmp, "state.pt"))
        if os.path.isdir(final):
            shutil.rmtree(final)
        os.replace(tmp, final)
        keep = int(self.config.get("save_total_limit") or 2)
        steps = sorted(int(n.rsplit("-", 1)[1]) for n in os.listdir(tl.checkpoint_dir)
                       if n.startswith("checkpoint-") and n.rsplit("-", 1)[1].isdigit())
        for old in steps[:-keep]:
            shutil.rmtree(os.path.join(tl.checkpoint_dir, f"checkpoint-{old}"))

    def _restore(self, tl, params) -> Optional[dict]:
        """Load the last checkpoint's LoRA weights into ``params``; its state, or None."""
        import torch
        ckpt = tl.last_checkpoint()
        if not ckpt:
            return None
        print(f"Resuming training from {ckpt}")
        state = torch.load(os.path.join(ckpt, "state.pt"), map_location="cpu",
                           weights_only=False)
        with torch.no_grad():
            for name, value in state["params"].items():
                params[name].copy_(value.to(params[name].device, params[name].dtype))
        return state

    def save_lora(self, out: str) -> None:
        """LoRA weights in the family's format (see the adapter's ``save_lora``)."""
        self.adapter.save_lora(self.pipe, out, self.lora_config)


main = cli(ImageTrainer, "LoRA fine-tune a text-to-image diffusion model")


if __name__ == "__main__":
    main()
