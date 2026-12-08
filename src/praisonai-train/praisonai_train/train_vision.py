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
    clean_local_repo_dir, hf_push_errors, hub_push_kwargs,
)
import sys
import yaml
import shutil
import subprocess
import gc  # For garbage collection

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
    try:
        import unsloth  # noqa: F401  (must precede torch/transformers/trl)
        from unsloth import FastVisionModel, is_bf16_supported
        from unsloth.trainer import UnslothVisionDataCollator
        import torch
        from datasets import load_dataset, concatenate_datasets, Dataset
        from trl import SFTConfig, SFTTrainer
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

        Same config names as the LLM trainer: load_in_4bit (default True; the
        old code raised KeyError when it was omitted), load_in_8bit, dtype,
        hf_token (unsloth's ``token``), trust_remote_code, revision.
        """
        cfg = self.config
        eight = self._flag(cfg.get("load_in_8bit"), default=False)
        # 8-bit asked and 4-bit left unset means "8-bit", not "both".
        four = self._flag(cfg.get("load_in_4bit"), default=not eight)
        if four and eight:
            raise ValueError("Set only one of load_in_4bit / load_in_8bit, not both.")
        kwargs = dict(
            model_name=cfg["model_name"],
            load_in_4bit=four,
            use_gradient_checkpointing="unsloth",
        )
        if cfg.get("load_in_8bit") is not None:
            kwargs["load_in_8bit"] = eight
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
        return (self.config.get("instruction")
                or self.config.get("vision_instruction")
                or DEFAULT_INSTRUCTION)

    def convert_sample(self, sample):
        """One dataset row as a ``{"messages": [...]}`` conversation.

        A row that already carries ``messages`` is used as it is. Otherwise the
        image and the answer come from ``image_column`` / ``caption_column``
        (defaults ``image`` / ``caption``) and the user turn is ``instruction``
        (``vision_instruction`` is still read; the old radiographer text stays
        the default), so any image+text dataset trains without code changes.
        """
        if isinstance(sample, dict) and sample.get("messages"):
            return dict(sample)
        image_col = self.config.get("image_column", DEFAULT_IMAGE_COLUMN)
        caption_col = self.config.get("caption_column", DEFAULT_CAPTION_COLUMN)
        missing = [c for c in (image_col, caption_col) if c not in sample]
        if missing:
            raise KeyError(
                f"Vision dataset row has no column {missing[0]!r} (columns: "
                f"{sorted(sample)}). Set image_column / caption_column in the "
                f"config, or give the dataset a 'messages' column.")
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self._instruction()},
                    {"type": "image", "image": sample[image_col]}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": sample[caption_col]}
                ]
            },
        ]

        return {"messages": conversation}

    def load_datasets(self):
        all_converted = []
        for dataset_info in self.config["dataset"]:
            print("\nDEBUG: Loading vision dataset:", dataset_info)
            ds = load_dataset(
                dataset_info["name"],
                split=dataset_info.get("split_type", "train")
            )
            print("DEBUG: Dataset size:", len(ds))
            print("DEBUG: Dataset features:", ds.features)

            print("\nDEBUG: Converting dataset to vision conversation format...")
            converted_ds = [self.convert_sample(sample) for sample in ds]
            all_converted.extend(converted_ds)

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

    def train_model(self):
        print("DEBUG: Starting vision training...")
        train_rows, eval_rows = self.split_eval(self.load_datasets())

        params = self.sft_params(has_eval=eval_rows is not None)
        training_args = SFTConfig(**params)

        # Unsloth's vision notebooks switch the model to training mode before
        # building the trainer; without it a model left in inference mode by
        # an earlier for_inference() trains with the KV cache on.
        FastVisionModel.for_training(self.model)

        trainer_kwargs = dict(
            model=self.model,
            processing_class=self.hf_tokenizer,
            data_collator=UnslothVisionDataCollator(self.model, self.hf_tokenizer),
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
        with hf_push_errors(self.config["hf_model_name"]):
            self.model.push_to_hub_merged(
                self.config["hf_model_name"],
                self.hf_tokenizer,
                save_method=self.config.get("save_method", "merged_16bit"),
                **hub_push_kwargs(self.config)
            )

    def push_model_gguf(self):
        with hf_push_errors(self.config["hf_model_name"]):
            self.model.push_to_hub_gguf(
                self.config["hf_model_name"],
                self.hf_tokenizer,
                quantization_method=self.config.get("quantization_method", "q4_k_m"),
                **hub_push_kwargs(self.config)
            )

    def save_model_gguf(self):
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
        if self._flag(self.config.get("ollama_save")) and self.config.get("ollama_model"):
            self.create_and_push_ollama_model()


def first_image(row, image_column=DEFAULT_IMAGE_COLUMN):
    """The image of a dataset row: its image column, or the first image part
    of a ``messages`` row (the form convert_sample also accepts)."""
    if isinstance(row, dict) and row.get(image_column) is not None:
        return row[image_column]
    for msg in (row.get("messages") or []) if isinstance(row, dict) else []:
        content = msg.get("content") if isinstance(msg, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") == "image":
                img = part.get("image", part.get(image_column))
                if img is not None:
                    return img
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
