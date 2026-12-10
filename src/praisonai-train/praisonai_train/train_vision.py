#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This script finetunes a vision language model using Unsloth's fast training framework.
It supports vision tasks by converting raw image-caption samples into a conversation format,
adding vision-specific LoRA adapters, and training using TRL's SFTTrainer with UnslothVisionDataCollator.
"""

import logging
import os
import random

from praisonai_train._hub import (
    clean_local_repo_dir, hf_push_errors, hub_push_kwargs, push_gguf, push_merged,
)
import sys
import yaml
import shutil
import subprocess
import gc  # For garbage collection
import json

from praisonai_train.train import _st_common as common, vision_data, vision_rl
from praisonai_train.train.llm.model_compat import (
    LOADER_KWARGS_ONLY, NEEDS_16BIT_BASE, OTHER_PRECISIONS, accepted_params, chat_template_kwargs, default_load_in_4bit, precision_value,
    derive_response_markers, passthrough_kwargs,
)

logger = logging.getLogger(__name__)

# Defaults of the original image + caption recipe. They stay the defaults so an
# existing config trains exactly as before; every one is now a config key.
DEFAULT_IMAGE_COLUMN = "image"
DEFAULT_CAPTION_COLUMN = "caption"
DEFAULT_INSTRUCTION = (
    "You are an expert radiographer. Describe accurately what you see in this image."
)
DEFAULT_FINAL_MODEL_DIR = "lora_vision_model"

# Fallback Ollama template, used only when neither unsloth's template mapper nor
# the tokenizer/processor provides one for the model being exported.
_LEGACY_OLLAMA_TEMPLATE = """{{- range $index, $_ := .Messages }}<|start_header_id|>{{ .Role }}<|end_header_id|>

{{ .Content }}
{{- if gt (len (slice $.Messages $index)) 1 }}<|eot_id|>
{{- else if ne .Role "assistant" }}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{{ end }}
{{- end }}"""


# Lazy import vision training dependencies to avoid import-time overhead
def _lazy_import_vision_deps():
    """Import heavy vision training dependencies only when needed.

    unsloth is imported FIRST: it patches transformers/trl/peft on import, and a
    transformers or trl imported before it is left unpatched (unsloth warns
    "Unsloth should be imported before transformers").
    """
    # Same floors check as the LLM trainer, before any import or download.
    from praisonai_train.preflight import check, describe
    problems = check()
    if problems:
        raise ImportError(
            "Vision training dependencies are missing or too old.\n" + describe(problems))

    try:
        import unsloth  # noqa: F401  (must precede torch/transformers/trl)
        from unsloth import FastVisionModel, is_bf16_supported
        from unsloth.trainer import UnslothVisionDataCollator
        import torch
        from datasets import load_dataset, concatenate_datasets, Dataset
        from trl import SFTConfig, SFTTrainer
        try:  # only method: grpo needs them
            from trl import GRPOConfig, GRPOTrainer
        except ImportError:
            GRPOConfig = GRPOTrainer = None
        from tqdm import tqdm
        # Make available in global scope for the rest of the module
        globals().update({
            'torch': torch,
            'load_dataset': load_dataset,
            'concatenate_datasets': concatenate_datasets,
            'Dataset': Dataset,
            'FastVisionModel': FastVisionModel,
            'is_bf16_supported': is_bf16_supported,
            'UnslothVisionDataCollator': UnslothVisionDataCollator,
            'SFTConfig': SFTConfig,
            'SFTTrainer': SFTTrainer,
            'GRPOConfig': GRPOConfig,
            'GRPOTrainer': GRPOTrainer,
            'tqdm': tqdm,
        })
    except ImportError as e:
        raise ImportError(f"Vision training dependencies not available. Install with: pip install unsloth torch datasets transformers trl. Error: {e}")

# Load dependencies only if this module is executed directly or if classes are instantiated
if __name__ == '__main__':
    _lazy_import_vision_deps()


def _is_processor(obj):
    """True only for a transformers ``ProcessorMixin`` (lazy import)."""
    try:
        from transformers import ProcessorMixin
    except Exception:  # transformers missing or a stub without it
        return False
    return isinstance(ProcessorMixin, type) and isinstance(obj, ProcessorMixin)


def build_vision_modelfile(tokenizer, base_model_name, output_model):
    """Ollama Modelfile for a fine-tuned vision model, in the model's OWN format.

    Order: unsloth's ``create_ollama_modelfile`` (its template mapper, keyed by
    the base model, plus any ``_ollama_modelfile`` that ``get_chat_template``
    set on the tokenizer/processor), then the tokenizer's ``_ollama_modelfile``
    directly, and only then the old Llama-3.2 template. The old code wrote the
    Llama-3.2 template for EVERY vision model, so a Qwen-VL or Gemma export was
    served with the wrong turn markers.
    """
    candidates = [tokenizer]
    # Look inside only a real transformers processor: other objects (e.g. the
    # Mistral common backend) carry a raw `.tokenizer` that is not one.
    if _is_processor(tokenizer) and getattr(tokenizer, "tokenizer", None) is not None:
        candidates.append(tokenizer.tokenizer)
    try:
        from unsloth.save import create_ollama_modelfile
    except Exception as exc:  # unsloth missing or its import failed
        logger.debug("unsloth create_ollama_modelfile unavailable: %s", exc)
        create_ollama_modelfile = None
    if create_ollama_modelfile is not None:
        for tok in candidates:
            try:
                modelfile = create_ollama_modelfile(tok, base_model_name, output_model)
            except Exception as exc:
                logger.debug("create_ollama_modelfile failed: %s", exc)
                modelfile = None
            if modelfile:
                return modelfile
    for tok in candidates:
        own = getattr(tok, "_ollama_modelfile", None)
        if isinstance(own, str) and own.strip():
            modelfile = own.replace("{__FILE_LOCATION__}", str(output_model))
            eos = getattr(tok, "eos_token", None)
            if eos:
                modelfile = modelfile.replace("{__EOS_TOKEN__}", str(eos))
            return modelfile.rstrip()
    print(f"NOTE: no Ollama template found for '{base_model_name}'; "
          f"using the generic Llama-3.2 vision template.")
    return (f"FROM {output_model}\n"
            f"TEMPLATE \"\"\"{_LEGACY_OLLAMA_TEMPLATE}\"\"\"\n"
            "PARAMETER temperature 0.6\n"
            "PARAMETER top_p 0.9\n")


class TrainVisionModel:
    def __init__(self, config_path="config.yaml"):
        # Lazy load vision training dependencies when TrainVisionModel is instantiated
        _lazy_import_vision_deps()

        self.load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.hf_tokenizer = None  # The underlying tokenizer

    def load_config(self, path):
        with open(path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)
        print("DEBUG: Loaded config:", self.config)
        # Unsupported method / key combinations stop here, before any model load.
        vision_rl.check(self.config)

    def print_system_info(self):
        print("DEBUG: PyTorch version:", torch.__version__)
        print("DEBUG: CUDA version:", torch.version.cuda)
        if torch.cuda.is_available():
            print("DEBUG: CUDA Device Capability:", torch.cuda.get_device_capability())
        else:
            print("DEBUG: CUDA is not available")
        print("DEBUG: Python Version:", sys.version)
        print("DEBUG: Python Path:", sys.executable)

    @staticmethod
    def _flag(value, default=False):
        """Coerce a config flag to bool, accepting YAML booleans and strings.

        Mirrors the LLM trainer's helper so `train: true` and `train: "true"`
        both work; the old `.lower()` crashed on a real boolean.
        """
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("true", "1", "yes", "on")

    def check_gpu(self):
        # get_device_properties(0) raises a raw CUDA error on a CPU-only box.
        if not torch.cuda.is_available():
            print("NOTE: No CUDA GPU available.")
            return
        gpu_stats = torch.cuda.get_device_properties(0)
        print(f"DEBUG: GPU = {gpu_stats.name}. Max memory = {round(gpu_stats.total_memory/(1024**3),3)} GB.")

    def check_ram(self):
        from psutil import virtual_memory
        ram_gb = virtual_memory().total / 1e9
        print(f"DEBUG: Your runtime has {ram_gb:.1f} gigabytes of available RAM")
        if ram_gb < 20:
            print("DEBUG: Not using a high-RAM runtime")
        else:
            print("DEBUG: You are using a high-RAM runtime!")

    def load_kwargs(self):
        """Keyword arguments for FastVisionModel.from_pretrained.

        Same rules and names as the LLM trainer's ``_load_kwargs``: 4-bit is the
        default unless another precision is chosen (load_in_8bit,
        load_in_16bit, load_in_fp8, full_finetuning, from the top level or
        ``model_kwargs:``); load_in_4bit: false with none of them loads the
        checkpoint's own dtype. dtype, hf_token (unsloth's ``token``),
        trust_remote_code, revision; any other unsloth option by its own name
        or through ``model_kwargs:``.
        """
        cfg = self.config
        extra = cfg.get("model_kwargs") or {}
        if not isinstance(extra, dict):
            raise ValueError("model_kwargs must be a mapping of keyword arguments.")
        if "model_name" in extra:
            raise ValueError("Set model_name at the top level of the config, "
                             "not inside model_kwargs.")
        view = dict(cfg)
        view.update({k: v for k, v in extra.items()
                     if k == "load_in_4bit" or k in OTHER_PRECISIONS
                     or k in NEEDS_16BIT_BASE})
        kwargs = dict(
            model_name=cfg["model_name"],
            load_in_4bit=default_load_in_4bit(view, self._flag),
            use_gradient_checkpointing="unsloth",
        )
        for key in OTHER_PRECISIONS:
            if view.get(key) is not None:
                kwargs[key] = precision_value(key, view[key], self._flag)
        for key in LOADER_KWARGS_ONLY:   # **kwargs of from_pretrained: forwarded as written
            if view.get(key) is not None:
                kwargs[key] = view[key]
        dtype_cfg = cfg.get("dtype")
        if isinstance(dtype_cfg, str) and dtype_cfg.strip():
            kwargs["dtype"] = getattr(torch, dtype_cfg.strip())
        if cfg.get("max_seq_length") is not None:
            kwargs["max_seq_length"] = int(cfg["max_seq_length"])
        if cfg.get("trust_remote_code") is not None:
            kwargs["trust_remote_code"] = self._flag(cfg["trust_remote_code"])
        if cfg.get("revision") is not None:
            kwargs["revision"] = cfg["revision"]
        if cfg.get("hf_token"):
            kwargs["token"] = cfg["hf_token"]
        kwargs.update(passthrough_kwargs(
            cfg, FastVisionModel.from_pretrained, "model_kwargs", kwargs))
        chosen = [k for k in ("load_in_4bit", "load_in_8bit", "load_in_16bit", "load_in_fp8")
                  if kwargs.get(k)]
        if len(chosen) > 1:
            raise ValueError(f"Set only one of {' / '.join(chosen)}, not several.")
        return kwargs

    def prepare_model(self):
        print("DEBUG: Preparing vision model and tokenizer...")
        self.model, original_tokenizer = FastVisionModel.from_pretrained(**self.load_kwargs())
        print("DEBUG: Vision model and original tokenizer loaded.")

        # Use the full processor that supports image inputs.
        self.hf_tokenizer = original_tokenizer

        # Set pad token if needed
        if not hasattr(self.hf_tokenizer, 'pad_token') or self.hf_tokenizer.pad_token is None:
            if hasattr(self.hf_tokenizer, 'eos_token'):
                self.hf_tokenizer.pad_token = self.hf_tokenizer.eos_token
            elif hasattr(self.hf_tokenizer, 'bos_token'):
                self.hf_tokenizer.pad_token = self.hf_tokenizer.bos_token

        # Set max length
        if hasattr(self.hf_tokenizer, 'model_max_length'):
            self.hf_tokenizer.model_max_length = self.config.get("max_seq_length", 2048)

        if self._flag(self.config.get("full_finetuning")):
            print("DEBUG: full_finetuning enabled; training the base weights, no LoRA.")
            return
        # Add vision-specific LoRA adapters
        self.model = FastVisionModel.get_peft_model(
            self.model,
            finetune_vision_layers=self.config.get("finetune_vision_layers", False),
            finetune_language_layers=self.config.get("finetune_language_layers", True),
            finetune_attention_modules=self.config.get("finetune_attention_modules", True),
            finetune_mlp_modules=self.config.get("finetune_mlp_modules", True),
            # These were literals, so lora_r / lora_alpha / lora_dropout /
            # random_state / use_rslora were accepted in the config, validated,
            # and then ignored -- a vision run trained at r=16 whatever the
            # user asked for. The defaults are the previous literals, so an
            # existing config produces an identical run.
            r=int(self.config.get("lora_r", 16)),
            lora_alpha=int(self.config.get("lora_alpha", 16)),
            lora_dropout=float(self.config.get("lora_dropout", 0)),
            bias=self.config.get("lora_bias", "none"),
            random_state=int(self.config.get("random_state", 3407)),
            use_rslora=self._flag(self.config.get("use_rslora")),
            loftq_config=None
        )
        print("DEBUG: Vision LoRA adapters added.")

    def _instruction(self):
        return vision_data.instruction(self.config, DEFAULT_INSTRUCTION)

    def convert_sample(self, sample):
        """One dataset row as a ``{"messages": [...]}`` conversation.

        Column rows (image column(s), optional per-row prompt column, answer
        column; the fixed ``instruction`` when there is no prompt column) and
        chat rows (``messages`` with an ``images`` column or inline images)
        both come out in one form, every image inline. See
        ``praisonai_train.train.vision_data``.
        """
        return vision_data.to_messages(sample, self.config, DEFAULT_INSTRUCTION)

    def _load_rows(self, dataset_info):
        """Rows of one dataset entry: a Hub id or a builder (json, csv,
        imagefolder...) with ``data_files``."""
        if isinstance(dataset_info, str):
            dataset_info = {"name": dataset_info}
        kwargs = {"split": dataset_info.get("split_type", dataset_info.get("split", "train"))}
        for key in ("data_files", "data_dir"):
            if dataset_info.get(key):
                kwargs[key] = dataset_info[key]
        name = str(dataset_info["name"])
        ext = os.path.splitext(name)[1].lower()
        local = not kwargs.get("data_files") and os.path.isfile(name) \
            and ext in common.LOCAL_DATA_EXTENSIONS
        if local:  # a data file on disk, not a Hub id; its images sit beside it
            ds = load_dataset({".jsonl": "json"}.get(ext, ext.lstrip(".")),
                              data_files=name, split="train")
        else:
            ds = load_dataset(dataset_info["name"], **kwargs)
        print("DEBUG: Dataset size:", len(ds))
        print("DEBUG: Dataset features:", getattr(ds, "features", None))
        if local and not self.config.get("image_root"):
            config = {**self.config, "image_root": os.path.dirname(os.path.abspath(name))}
            return [vision_data.to_messages(s, config, DEFAULT_INSTRUCTION) for s in ds]
        return [self.convert_sample(sample) for sample in ds]

    def load_datasets(self):
        all_converted = []
        for dataset_info in self.config["dataset"]:
            print("\nDEBUG: Loading vision dataset:", dataset_info)
            all_converted.extend(self._load_rows(dataset_info))

        print("\nDEBUG: Combined vision dataset has", len(all_converted), "examples.")
        return all_converted

    def split_eval(self, rows):
        """(train, eval) split by ``val_split_ratio``; eval is None when unset."""
        ratio = self.config.get("val_split_ratio")
        if not ratio:
            return rows, None
        ratio = float(ratio)
        if not 0 < ratio < 1:
            raise ValueError(f"val_split_ratio must be between 0 and 1, got {ratio}.")
        shuffled = list(rows)
        random.Random(int(self.config.get("seed", 3407))).shuffle(shuffled)
        n_eval = max(1, int(round(len(shuffled) * ratio)))
        if n_eval >= len(shuffled):
            raise ValueError("val_split_ratio leaves no training rows.")
        return shuffled[n_eval:], shuffled[:n_eval]

    def sft_params(self, has_eval=False):
        """SFTConfig keyword arguments (TRL 1.x names).

        The SFT-only fields (max_length, dataset_text_field, dataset_kwargs,
        packing) live on SFTConfig, not on SFTTrainer. ``gradient_checkpointing``
        is NOT set: unsloth's own checkpointing (``use_gradient_checkpointing=
        "unsloth"``) is armed at load and by ``for_training``; the HF flag would
        switch the model to the stock implementation instead.
        """
        cfg = self.config
        params = dict(
            per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
            gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
            warmup_steps=cfg.get("warmup_steps", 5),
            learning_rate=cfg.get("learning_rate", 2e-4),
            fp16=cfg.get("fp16", not is_bf16_supported()),
            bf16=cfg.get("bf16", is_bf16_supported()),
            logging_steps=cfg.get("logging_steps", 1),
            optim=cfg.get("optim", "adamw_8bit"),
            weight_decay=cfg.get("weight_decay", 0.01),
            lr_scheduler_type=cfg.get("lr_scheduler_type", "linear"),
            seed=cfg.get("seed", 3407),
            output_dir=cfg.get("output_dir", "outputs"),
            report_to="none" if not os.getenv("PRAISON_WANDB") else "wandb",
            remove_unused_columns=False,
            max_grad_norm=1.0,
            # Required for vision training with UnslothVisionDataCollator.
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            packing=False,
            max_length=cfg.get("max_seq_length", 2048),
        )
        if cfg.get("num_train_epochs") and not cfg.get("max_steps"):
            params["num_train_epochs"] = cfg["num_train_epochs"]
        else:
            params["max_steps"] = cfg.get("max_steps", 30)
        for key in ("save_strategy", "save_steps", "save_total_limit"):
            if cfg.get(key) is not None:
                params[key] = cfg[key]
        if has_eval:
            params["eval_strategy"] = cfg.get("eval_strategy", "steps")
            if cfg.get("eval_steps") is not None:
                params["eval_steps"] = cfg["eval_steps"]
            if cfg.get("per_device_eval_batch_size") is not None:
                params["per_device_eval_batch_size"] = cfg["per_device_eval_batch_size"]
        return params

    def resume_target(self, output_dir):
        """``resume_from_checkpoint`` as the LLM trainer reads it.

        true -> the newest ``checkpoint-N`` in output_dir (fresh run if none),
        a path -> that checkpoint, false/unset -> fresh run (None).
        """
        resume = self.config.get("resume_from_checkpoint", False)
        if isinstance(resume, str) and resume.strip().lower() in (
            "true", "false", "1", "0", "yes", "no", "on", "off"
        ):
            resume = self._flag(resume)
        if resume is True:
            import glob
            ckpts = [
                p for p in glob.glob(os.path.join(output_dir, "checkpoint-*"))
                if os.path.isdir(p) and p.rsplit("-", 1)[-1].isdigit()
            ]
            if not ckpts:
                print("NOTE: resume_from_checkpoint=true but no checkpoint yet; starting fresh.")
                return None
            return max(ckpts, key=lambda p: int(p.rsplit("-", 1)[-1]))
        return resume or None

    # --- answer-only loss ---------------------------------------------------

    def response_markers(self):
        """(user-turn opener, assistant-turn opener) for answer-only loss.

        ``response_markers: [user, assistant]`` in the config wins; otherwise
        they are read off the processor's own chat template (any family, no
        per-model table). None when the template cannot be probed.
        """
        given = self.config.get("response_markers")
        if given:
            if not (isinstance(given, (list, tuple)) and len(given) == 2
                    and all(isinstance(m, str) and m for m in given)):
                raise ValueError("response_markers must be two non-empty strings: "
                                 "[user turn opener, assistant turn opener].")
            return tuple(given)
        if self.hf_tokenizer is None:
            return None
        return derive_response_markers(_TemplateProbe(self.hf_tokenizer),
                                       chat_template_kwargs(self.config))

    def collator_kwargs(self, collator_cls):
        """Extra UnslothVisionDataCollator arguments for rendering and masking.

        ``train_on_responses_only``: auto (default) masks the prompt, system
        turn and image tokens out of the loss when the turn markers are known
        and the installed collator supports it; true insists (an error when it
        cannot); false trains on the whole sequence (the old behaviour: only
        padding and image tokens were masked).
        """
        # The public Unsloth wrapper forwards kwargs to its Zoo base. Other
        # collators can consume kwargs locally, so use their advertised signature.
        unsloth_wrapper = (
            getattr(collator_cls, "__module__", None) == "unsloth.trainer"
            and getattr(collator_cls, "__name__", None) == "UnslothVisionDataCollator"
        )
        accepted = accepted_params(collator_cls, include_parent_init=unsloth_wrapper)
        kwargs = {}
        if "chat_template_kwargs" in accepted:
            template_kwargs = chat_template_kwargs(self.config)
            if template_kwargs:
                kwargs["chat_template_kwargs"] = template_kwargs

        setting = self.config.get("train_on_responses_only", "auto")
        auto = isinstance(setting, str) and setting.strip().lower() == "auto"
        if not auto and not self._flag(setting):
            return kwargs
        if "train_on_responses_only" not in accepted:
            msg = ("the installed unsloth UnslothVisionDataCollator has no "
                   "train_on_responses_only; upgrade unsloth / unsloth_zoo")
            if not auto:
                raise ValueError(f"train_on_responses_only: true, but {msg}.")
            logger.warning("Answer-only loss off: %s.", msg)
            print(f"NOTE: answer-only loss off: {msg}.")
            return kwargs
        markers = self.response_markers()
        if not markers:
            msg = ("could not read the user/assistant turn markers from the chat "
                   "template; set response_markers: [user_opener, assistant_opener]")
            if not auto:
                raise ValueError(f"train_on_responses_only: true, but {msg}.")
            logger.warning("Answer-only loss off: %s.", msg)
            print(f"NOTE: answer-only loss off (training on the whole sequence): {msg}.")
            return kwargs
        print(f"DEBUG: answer-only loss; instruction_part={markers[0]!r} "
              f"response_part={markers[1]!r}")
        kwargs.update(train_on_responses_only=True,
                      instruction_part=markers[0], response_part=markers[1])
        return kwargs

    # --- held-out generation eval -------------------------------------------

    def holdout(self, rows):
        """(train rows, eval rows) for the generation eval.

        ``eval_dataset`` (a dataset entry, a list of them, or a Hub id) gives
        a separate set; otherwise ``eval_size`` (fraction < 1 or row count)
        holds rows out of training. Default: no eval.
        """
        source = self.config.get("eval_dataset")
        if source:
            entries = source if isinstance(source, list) else [source]
            held = [r for entry in entries for r in self._load_rows(entry)]
            return rows, held
        return vision_data.holdout_split(rows, self.config.get("eval_size") or 0,
                                         int(self.config.get("seed", 3407)))

    def generate_answer(self, messages):
        """Greedy answer of the current model to one prompt (turns before the answer)."""
        processor = self.hf_tokenizer
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            **chat_template_kwargs(self.config))
        images = _load_images(messages)
        proc_kwargs = dict(text=[text], return_tensors="pt", add_special_tokens=False)
        if images:
            proc_kwargs["images"] = [images]
        inputs = processor(**proc_kwargs)
        device = getattr(self.model, "device", None) or self.device
        if hasattr(inputs, "to"):
            inputs = inputs.to(device)
        prompt_len = inputs["input_ids"].shape[1]
        out = self.model.generate(
            **dict(inputs),
            max_new_tokens=int(self.config.get("eval_max_new_tokens", 256)),
            do_sample=False, use_cache=True)
        decoder = processor if hasattr(processor, "batch_decode") else processor.tokenizer
        return decoder.batch_decode(out[:, prompt_len:], skip_special_tokens=True)[0].strip()

    def evaluate(self, rows, label="tuned"):
        """Generate on up to ``eval_max_samples`` rows and score them."""
        from praisonai_train.train.eval_metrics import compute_metrics
        limit = int(self.config.get("eval_max_samples", 50))
        rows = rows[:limit] if limit > 0 else rows
        FastVisionModel.for_inference(self.model)
        preds, refs, samples = [], [], []
        try:
            for i, row in enumerate(rows):
                prompt, ref = vision_data.split_for_generation(row["messages"])
                pred = self.generate_answer(prompt)
                preds.append(pred)
                refs.append(ref)
                samples.append({"index": i, "reference": ref, "prediction": pred})
                print(f"DEBUG: eval[{label}] {i + 1}/{len(rows)}")
        finally:
            FastVisionModel.for_training(self.model)
        return compute_metrics(preds, refs), samples

    def write_eval(self, tuned, samples, base=None, base_samples=None):
        """Print the table and write ``eval.json`` into output_dir."""
        from praisonai_train.train.eval_metrics import compare_metrics, format_report
        report = {"model_name": self.config.get("model_name"), "tuned": tuned,
                  "samples": samples}
        if base is not None:
            report["base"] = base
            report["change"] = compare_metrics(base, tuned)
            for s, b in zip(samples, base_samples or []):
                s["base_prediction"] = b["prediction"]
        out_dir = self.config.get("output_dir", "outputs")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "eval.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        print(format_report(tuned, base))
        print(f"Eval written to {path}")
        return path

    def grpo_params(self, n_rewards=None):
        """GRPOConfig keyword arguments for ``method: grpo`` (GSPO and loss
        variants arrive as the named, checked RL keys)."""
        from praisonai_train.train.llm.rl_options import rl_options
        cfg = self.config
        params = dict(
            per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
            gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
            warmup_steps=cfg.get("warmup_steps", 5),
            learning_rate=cfg.get("learning_rate", 5e-6),
            fp16=cfg.get("fp16", not is_bf16_supported()),
            bf16=cfg.get("bf16", is_bf16_supported()),
            logging_steps=cfg.get("logging_steps", 1),
            optim=cfg.get("optim", "adamw_8bit"),
            weight_decay=cfg.get("weight_decay", 0.1),
            lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
            seed=cfg.get("seed", 3407),
            output_dir=cfg.get("output_dir", "outputs"),
            report_to="none" if not os.getenv("PRAISON_WANDB") else "wandb",
            remove_unused_columns=False,
            max_grad_norm=cfg.get("max_grad_norm", 0.1),
            num_generations=vision_rl.num_generations(cfg),
            max_completion_length=int(cfg.get("max_completion_length", 256)),
        )
        if cfg.get("max_prompt_length") is not None:
            params["max_prompt_length"] = int(cfg["max_prompt_length"])
        if cfg.get("num_train_epochs") and not cfg.get("max_steps"):
            params["num_train_epochs"] = cfg["num_train_epochs"]
        else:
            params["max_steps"] = cfg.get("max_steps", 30)
        for key in ("save_strategy", "save_steps", "save_total_limit"):
            if cfg.get(key) is not None:
                params[key] = cfg[key]
        params.update(rl_options(cfg, n_rewards=n_rewards))
        return params

    def grpo_rows(self, rows):
        """Dataset rows for GRPOTrainer: image placeholder prompt + ``images`` + ``answer``."""
        out = []
        for row in rows:
            rl = vision_data.to_rl_row(row)
            rl["images"] = _load_images(row["messages"]) or []
            out.append(rl)
        return Dataset.from_list(out)

    def train_grpo(self, rows):
        from praisonai_train.rewards import resolve_all
        if GRPOTrainer is None or GRPOConfig is None:
            raise ImportError("method: grpo needs a TRL with GRPOTrainer. pip install -U trl")
        reward_fns = resolve_all(self.config.get("reward_funcs"))
        params = self.grpo_params(len(reward_fns))
        valid = set(getattr(GRPOConfig, "__dataclass_fields__", None) or ())
        if valid:
            dropped = sorted(k for k in params if k not in valid)
            if dropped:
                print(f"WARNING: GRPOConfig does not accept {dropped}; ignoring.")
                params = {k: v for k, v in params.items() if k in valid}
        FastVisionModel.for_training(self.model)
        trainer = GRPOTrainer(
            model=self.model,
            processing_class=self.hf_tokenizer,
            reward_funcs=reward_fns,
            args=GRPOConfig(**params),
            train_dataset=self.grpo_rows(rows),
        )
        print(f"DEBUG: Beginning vision GRPO trainer.train() ({len(rows)} prompts, "
              f"{params['num_generations']} generations each) ...")
        trainer.train(resume_from_checkpoint=self.resume_target(params["output_dir"]))
        final_dir = self.config.get("final_model_dir") or DEFAULT_FINAL_MODEL_DIR
        self.model.save_pretrained(final_dir)
        self.hf_tokenizer.save_pretrained(final_dir)
        print(f"DEBUG: Saved vision GRPO model and tokenizer to '{final_dir}'.")
        if os.path.isdir(final_dir):
            from praisonai_train.train import model_card
            model_card.write(final_dir, {"task": "vision", **self.config},
                             {"train_rows": len(rows)},
                             self.config.get("hf_model_name") or final_dir)

    def train_model(self):
        print("DEBUG: Starting vision training...")
        if vision_rl.method_of(self.config) == "grpo":
            return self.train_grpo(self.load_datasets())
        train_rows, holdout_rows = self.holdout(self.load_datasets())
        train_rows, eval_rows = self.split_eval(train_rows)

        params = self.sft_params(has_eval=eval_rows is not None)
        training_args = SFTConfig(**params)

        # Unsloth's vision notebooks switch the model to training mode before
        # building the trainer; without it a model left in inference mode by
        # an earlier for_inference() trains with the KV cache on.
        FastVisionModel.for_training(self.model)

        base = base_samples = None
        if holdout_rows and self._flag(self.config.get("eval_base")):
            # LoRA B starts at zero, so the freshly wrapped model is the base.
            print("DEBUG: Scoring the base model on the held-out rows...")
            base, base_samples = self.evaluate(holdout_rows, label="base")

        trainer_kwargs = dict(
            model=self.model,
            processing_class=self.hf_tokenizer,
            data_collator=UnslothVisionDataCollator(
                self.model, self.hf_tokenizer,
                **self.collator_kwargs(UnslothVisionDataCollator)),
            train_dataset=train_rows,
            args=training_args,
        )
        if eval_rows is not None:
            trainer_kwargs["eval_dataset"] = eval_rows
        trainer = SFTTrainer(**trainer_kwargs)
        print("DEBUG: Beginning vision trainer.train() ...")
        trainer.train(resume_from_checkpoint=self.resume_target(params["output_dir"]))
        final_dir = self.config.get("final_model_dir") or DEFAULT_FINAL_MODEL_DIR
        print(f"DEBUG: Vision training complete. Saving model and tokenizer to '{final_dir}'...")
        self.model.save_pretrained(final_dir)
        self.hf_tokenizer.save_pretrained(final_dir)
        print(f"DEBUG: Saved vision model and tokenizer to '{final_dir}'.")
        report = {"train_rows": len(train_rows), "eval_rows": len(holdout_rows or [])}
        if holdout_rows:
            tuned, samples = self.evaluate(holdout_rows, label="tuned")
            self.write_eval(tuned, samples, base, base_samples)
            report.update(base=base, tuned=tuned)
        if os.path.isdir(final_dir):
            from praisonai_train.train import model_card
            model_card.write(final_dir, {"task": "vision", **self.config}, report,
                             self.config.get("hf_model_name") or final_dir)

    def save_merged_locally(self):
        """Merged weights to ``merged_save_dir`` (no Hub needed); None when unset."""
        target = self.config.get("merged_save_dir")
        if not target:
            return None
        method = self.config.get("save_method", "merged_16bit")
        self.model.save_pretrained_merged(target, self.hf_tokenizer, save_method=method)
        print(f"Merged model written to {target}")
        return target

    def vision_inference(self, instruction, image):
        FastVisionModel.for_inference(self.model)
        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": instruction}
            ]}
        ]
        input_text = self.hf_tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.hf_tokenizer(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(self.device)
        # temperature without do_sample=True is ignored by generate (greedy,
        # with a warning). generate_kwargs sets do_sample; the processor's
        # other outputs (pixel_values, image grid sizes...) are passed on too.
        from praisonai_train.train.llm.model_compat import generate_kwargs
        gen = {k: v for k, v in dict(inputs).items()}
        gen.update(generate_kwargs(inputs, temperature=1.5))
        outputs = self.model.generate(
            **gen,
            max_new_tokens=128,
            use_cache=True,
            min_p=0.1
        )
        print("DEBUG: Vision inference output:", self.hf_tokenizer.batch_decode(outputs))

    def save_model_merged(self):
        clean_local_repo_dir(self.config["hf_model_name"])
        push_merged(self.model, self.hf_tokenizer, self.config["hf_model_name"], self.config,
                    save_method=self.config.get("save_method", "merged_16bit"))

    def push_model_gguf(self):
        push_gguf(self.model, self.hf_tokenizer, self.config["hf_model_name"], self.config,
                  quantization_method=self.config.get("quantization_method", "q4_k_m"))

    def save_model_gguf(self):
        from praisonai_train._uv_env import gguf_export_environment
        with gguf_export_environment():
            self.model.save_pretrained_gguf(
                self.config["hf_model_name"],
                self.hf_tokenizer,
                quantization_method="q4_k_m"
            )

    def prepare_modelfile_content(self):
        return build_vision_modelfile(
            self.hf_tokenizer, self.config.get("model_name"), self.config["hf_model_name"])

    def create_and_push_ollama_model(self):
        # Absolute import: launch.py runs this file as a script, where a
        # relative import has no parent package.
        from praisonai_train.train._ollama import create_and_push_ollama_model
        modelfile_content = self.prepare_modelfile_content()
        create_and_push_ollama_model(
            self.config['ollama_model'],
            self.config['model_parameters'],
            modelfile_content,
            push=self._flag(self.config.get('ollama_push'), default=True),
        )

    def run(self):
        self.print_system_info()
        self.check_gpu()
        self.check_ram()
        if self._flag(self.config.get("train"), default=True):
            self.prepare_model()
            self.train_model()
            self.save_merged_locally()
        # Publishing defaults OFF and is skipped unless a target is set, exactly
        # as the LLM trainer already does (train/llm/trainer.py). This path
        # defaulted every flag to the string "true", so a config that merely
        # omitted `huggingface_save` -- which is what `praisonai-train llm`
        # writes, since it records only the keys the user supplied -- pushed the
        # fine-tuned model to the Hub, or died on a missing `hf_model_name`
        # after the training had already run.
        if self._flag(self.config.get("huggingface_save")) and self.config.get("hf_model_name"):
            self.save_model_merged()
        if self._flag(self.config.get("huggingface_save_gguf")) and self.config.get("hf_model_name"):
            self.push_model_gguf()
        if self.config.get("hf_model_name") and (self._flag(self.config.get("huggingface_save"))
                                                 or self._flag(self.config.get("huggingface_save_gguf"))):
            from praisonai_train._hub import push_card
            push_card(self.config.get("final_model_dir") or DEFAULT_FINAL_MODEL_DIR,
                      self.config["hf_model_name"])
        if self._flag(self.config.get("ollama_save")) and self.config.get("ollama_model"):
            self.create_and_push_ollama_model()


class _TemplateProbe:
    """A processor seen as a tokenizer by ``derive_response_markers``.

    The probe renders plain-string turns; vision processors want content as a
    list of parts, so each string is wrapped. Special tokens come from the
    tokenizer inside the processor.
    """

    def __init__(self, processor):
        self._processor = processor
        inner = getattr(processor, "tokenizer", None)
        self._tok = inner if inner is not None else processor
        self.all_special_tokens = getattr(self._tok, "all_special_tokens", None) or []
        self.added_tokens_decoder = getattr(self._tok, "added_tokens_decoder", None) or {}
        self.bos_token = getattr(self._tok, "bos_token", None)

    def apply_chat_template(self, chat, **kwargs):
        wrapped = [{**m, "content": [{"type": "text", "text": m["content"]}]}
                   if isinstance(m.get("content"), str) else m for m in chat]
        return self._processor.apply_chat_template(wrapped, **kwargs)


def _load_images(messages):
    """The images of a prompt as PIL images, loaded the way unsloth's collator
    loads them (path, URL, base64 or PIL); None when the prompt has none."""
    refs = vision_data.images_in(messages)
    if not refs:
        return None
    try:
        from unsloth_zoo.vision_utils import process_vision_info
    except ImportError:
        process_vision_info = None
    if process_vision_info is not None:
        return process_vision_info([messages])[0]
    if not any(isinstance(r, str) for r in refs):
        return refs  # already images (PIL objects from a datasets Image column)
    from PIL import Image
    return [Image.open(r).convert("RGB") if isinstance(r, str) else r for r in refs]


def first_image(row, image_column=DEFAULT_IMAGE_COLUMN):
    """The first image in the configured columns, or the first image part
    of a ``messages`` row (the form convert_sample also accepts)."""
    if isinstance(row, dict):
        columns = vision_data._as_list(image_column)
        for column in (*columns, "images"):
            images = vision_data._as_list(row.get(column))
            if images:
                return images[0]
        for msg in row.get("messages") or []:
            content = msg.get("content") if isinstance(msg, dict) else None
            for part in content if isinstance(content, list) else []:
                if isinstance(part, dict) and part.get("type") == "image":
                    for key in ("image", *columns):
                        if part.get(key) is not None:
                            return part[key]
    raise KeyError(f"No '{image_column}' column and no image part in 'messages' "
                   f"in the first dataset row.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="PraisonAI Vision Training Script")
    parser.add_argument("command", choices=["train", "inference"], help="Command to execute")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    args = parser.parse_args()

    trainer_obj = TrainVisionModel(config_path=args.config)
    if args.command == "train":
        trainer_obj.run()
    elif args.command == "inference":
        # For inference, we load a sample image from the first dataset
        instr = trainer_obj._instruction()
        ds_info = trainer_obj.config["dataset"][0]
        ds = load_dataset(ds_info["name"], split=ds_info.get("split_type", "train"))
        sample_image = first_image(ds[0], trainer_obj.config.get("image_column",
                                                                 DEFAULT_IMAGE_COLUMN))
        if trainer_obj.model is None or trainer_obj.hf_tokenizer is None:
            trainer_obj.prepare_model()
        trainer_obj.vision_inference(instr, sample_image)


if __name__ == "__main__":
    main()
