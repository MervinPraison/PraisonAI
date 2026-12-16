"""Fine-tune a text-diffusion language model (``task: text-diffusion``).

A text-diffusion LM (DiffusionGemma, LLaDA, Dream, ...) writes a whole answer
at once and refines it over several denoising steps instead of one token at a
time. unsloth 2026.12 trains them: ``FastDiffusionModel`` loads the model with
its family recipe, ``get_peft_model`` adds LoRA to the text backbone, and
``DiffusionTrainer`` (an SFT trainer) applies the family's denoising loss.
Generation goes through the family's own diffusion sampler.

Data is the same chat data the LLM trainer reads (``messages`` /
``conversations``, Alpaca ``instruction``/``input``/``output``, or
``prompt`` + ``response``/``completion``). Each row trains as a prompt and
the final assistant answer, so the loss covers the answer only.

Every run scores the BASE model and the TUNED model on the same held-out
prompts with the same sampler settings (exact / normalized match, CER, token
F1, JSON fields when the answers are JSON) and writes both to ``eval.json``.
The base score is taken with the freshly added LoRA (its B matrices start at
zero, so it is the base model's output).

Config keys (defaults in ``DEFAULTS``):

* ``model_name`` (or ``model``), ``dataset``: required. ``dataset`` is a hub
  id, a local json/jsonl/csv/parquet file, ``{name, split}`` or a list.
* ``max_samples``: cap the rows read. ``system_prompt``: sent first.
* ``max_seq_length``: the training sequence length (``max_length``).
* ``load_in_4bit`` / ``load_in_8bit`` / ``full_finetuning`` /
  ``trust_remote_code`` (LLaDA, Dream ship their own code) / ``dtype``
  (``bfloat16``, ``float16``, ``float32``) / ``hf_token``: loader options.
  Any other ``FastDiffusionModel.from_pretrained`` parameter set at the top
  level (``device_map``, ``revision``, ``attn_implementation``, ...) is passed
  through; ``model_kwargs`` (a mapping) wins over everything.
* ``lora_r`` (0 = no LoRA), ``lora_alpha``, ``lora_dropout``,
  ``lora_target_modules`` (default: the family's own targets),
  ``use_gradient_checkpointing``; ``peft_kwargs`` is merged last.
* ``per_device_train_batch_size``, ``gradient_accumulation_steps``,
  ``num_train_epochs``, ``max_steps`` (0 = by epochs), ``learning_rate``,
  ``warmup_ratio``, ``logging_steps``, ``seed``, ``output_dir``,
  ``final_model_dir``.
* ``diffusion_eps``, ``diffusion_time_weighting``, ``diffusion_mask_token_id``,
  ``diffusion_block_size``, ... : any ``DiffusionConfig`` field set at the top
  level is passed through (None = the family's reference value);
  ``training_kwargs`` (a mapping) wins.
* ``eval_size`` (fraction or count of held-out rows, 0 = no eval),
  ``eval_max_rows`` (cap on scored prompts), ``eval_max_new_tokens``
  (default: twice the reference's tokens + 16), ``sample_steps``,
  ``sample_block_length`` (None = the family's published settings),
  ``sample_temperature``; ``sample_kwargs`` goes to the family sampler.
* ``hf_model_name`` / ``push_to_hub``: push the result.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import logging
from contextlib import suppress
from typing import Dict, List, Mapping, Optional

from praisonai_train.train import _st_common as common, backend
from praisonai_train.train.llm.eval import build_report, evaluate, split_example
from praisonai_train.train.llm.model_compat import (TrainedPromptTokenizer, accepted_params,
                                                    passthrough_kwargs,
                                                    warmup_kwargs)
from praisonai_train.train.tasks import cli

logger = logging.getLogger(__name__)

INSTALL_HINT = "pip install 'praisonai-train[cuda]' (unsloth >= 2026.12, on a GPU)"

DEFAULTS = {
    "max_seq_length": 1024,
    "load_in_4bit": False,
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "use_gradient_checkpointing": True,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 1,
    "max_steps": 0,
    "learning_rate": 1e-4,
    "warmup_ratio": 0.03,
    "logging_steps": 10,
    "seed": 3407,
    "output_dir": "outputs",
    "eval_size": 0.1,
    "eval_max_rows": 50,
    "sample_temperature": 0.0,
}

_DTYPES = {"bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16",
           "fp16": "float16", "half": "float16", "float32": "float32", "fp32": "float32"}


def _unsloth():
    """unsloth's diffusion classes, or a RuntimeError with the install hint."""
    if backend.resolve() == "mlx":
        raise RuntimeError("text-diffusion training needs an NVIDIA GPU: unsloth's "
                           "FastDiffusionModel has no MLX path yet.")
    try:
        from unsloth import DiffusionConfig, DiffusionTrainer, FastDiffusionModel
    except ImportError as exc:
        raise RuntimeError(f"text-diffusion training needs unsloth's FastDiffusionModel: "
                           f"{INSTALL_HINT}") from exc
    return FastDiffusionModel, DiffusionTrainer, DiffusionConfig


def resolve_dtype(value):
    """``dtype`` from the config as a torch dtype (None stays None: unsloth picks)."""
    if value is None or not isinstance(value, str):
        return value
    name = _DTYPES.get(value.strip().lower().replace("torch.", ""))
    if name is None:
        raise ValueError(f"dtype {value!r}: use one of bfloat16, float16, float32.")
    import torch
    return getattr(torch, name)


def load_kwargs(config: Mapping, from_pretrained) -> dict:
    """``FastDiffusionModel.from_pretrained`` keyword arguments from the config."""
    kw = {"model_name": config["model_name"],
          "max_seq_length": int(config["max_seq_length"]),
          "load_in_4bit": bool(config.get("load_in_4bit")),
          "load_in_8bit": bool(config.get("load_in_8bit")),
          "full_finetuning": common.full_finetuning(config),
          "trust_remote_code": bool(config.get("trust_remote_code"))}
    if config.get("hf_token"):
        kw["token"] = config["hf_token"]
    kw.update(passthrough_kwargs(config, from_pretrained, "model_kwargs", kw))
    if "dtype" in kw:
        kw["dtype"] = resolve_dtype(kw["dtype"])
    return kw


def peft_kwargs(config: Mapping) -> dict:
    """``FastDiffusionModel.get_peft_model`` keyword arguments (model excluded).

    No ``target_modules`` unless ``lora_target_modules`` is set: the family
    profile knows its backbone's layer names. unsloth itself refuses what the
    diffusion path cannot honour (DoRA, LoftQ).
    """
    kw = common.lora_kwargs(config)
    kw.setdefault("use_gradient_checkpointing", config.get("use_gradient_checkpointing", True))
    kw.setdefault("random_state", int(config["seed"]))
    return kw


def training_args(config: Mapping, config_cls, timeline=None) -> dict:
    """``DiffusionConfig`` keyword arguments: the run settings (checkpoints in
    the ``timeline``'s folder), then any of its fields set at the top level
    (``diffusion_*``), then ``training_kwargs``."""
    kw = {"output_dir": config["output_dir"],
          "save_strategy": "no",
          "per_device_train_batch_size": int(config["per_device_train_batch_size"]),
          "gradient_accumulation_steps": int(config["gradient_accumulation_steps"]),
          "num_train_epochs": float(config["num_train_epochs"]),
          "max_steps": int(config.get("max_steps") or -1),
          "learning_rate": float(config["learning_rate"]),
          "logging_steps": int(config["logging_steps"]),
          "seed": int(config["seed"]),
          "max_length": int(config["max_seq_length"]),
          "report_to": "none",
          "push_to_hub": False}  # the timeline pushes the final model once
    if timeline is not None:
        known = accepted_params(config_cls, include_parent_init=True)
        kw.update({k: v for k, v in common.checkpoint_args(timeline, config).items()
                   if k in known})
    kw.update(warmup_kwargs(config_cls, config.get("warmup_ratio")))
    kw.update(passthrough_kwargs(config, config_cls, "training_kwargs", kw))
    return kw


def shape_rows(rows, system: Optional[str] = None):
    """Chat rows as TRL prompt/completion conversations, and how many were skipped.

    The prompt is every turn before the last assistant turn; the completion
    is that turn, so the loss covers the answer only.
    """
    shaped: List[Dict] = []
    skipped = 0
    for row in rows:
        ex = split_example(row, system=system)
        if ex is None:
            skipped += 1
            continue
        shaped.append({"prompt": ex["messages"],
                       "completion": [{"role": "assistant", "content": ex["reference"]}]})
    if not shaped:
        raise ValueError("No row has a prompt and an assistant answer. Use messages / "
                         "conversations, instruction/input/output, or prompt + response.")
    if skipped:
        logger.warning("%d rows without a prompt and an assistant answer were skipped.", skipped)
    return shaped, skipped


def eval_examples(eval_rows, limit: Optional[int] = None) -> List[Dict]:
    """Held-out prompt/completion rows as ``{messages, reference}`` for scoring."""
    rows = list(eval_rows)[: int(limit)] if limit else list(eval_rows)
    return [{"messages": r["prompt"], "reference": r["completion"][-1]["content"]}
            for r in rows]


class TextDiffusionTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: text-diffusion``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS, "a text-diffusion")
        self.model = self.tokenizer = None
        self.skipped_rows = 0

    # -- model ------------------------------------------------------------
    def load_model(self):
        cfg = self.config
        fast, _, _ = _unsloth()
        kwargs = load_kwargs(cfg, fast.from_pretrained)
        try:
            model, tokenizer = fast.from_pretrained(**kwargs)
        except Exception as exc:
            with suppress(ImportError):
                from huggingface_hub.errors import GatedRepoError

                if isinstance(exc, GatedRepoError) or isinstance(exc.__cause__, GatedRepoError):
                    raise RuntimeError(
                        f"Access to the model at https://huggingface.co/{kwargs['model_name']} "
                        "requires approval. Request access on the model page, then run "
                        "`hf auth login` or set HF_TOKEN for that account."
                    ) from exc
            raise
        if cfg.get("lora_r") and not common.full_finetuning(cfg):
            model = fast.get_peft_model(model, **peft_kwargs(cfg))
        self.model, self.tokenizer = model, tokenizer
        return model, tokenizer

    # -- data -------------------------------------------------------------
    def load_dataset(self):
        """(train, held-out or None) as prompt/completion conversations."""
        from datasets import Dataset
        cfg = self.config
        raw = common.load_raw_dataset(cfg)
        shaped, self.skipped_rows = shape_rows(raw, cfg.get("system_prompt"))
        return common.split_eval(Dataset.from_list(shaped), cfg)

    # -- eval -------------------------------------------------------------
    def generate_fn(self):
        """``generate(messages, max_new_tokens) -> str`` through the family's sampler."""
        fast, _, _ = _unsloth()
        cfg = self.config
        extra = dict(cfg.get("sample_kwargs") or {})
        # Prompt where training's answers start (e.g. after Qwen3's empty think block).
        tokenizer = TrainedPromptTokenizer(self.tokenizer)

        def generate(messages, max_new_tokens):
            return fast.generate_text(
                self.model, tokenizer, messages=messages,
                max_new_tokens=int(max_new_tokens),
                steps=cfg.get("sample_steps"), block_length=cfg.get("sample_block_length"),
                temperature=float(cfg.get("sample_temperature") or 0.0),
                seed=int(cfg["seed"]), **extra)

        return generate

    def _count_tokens(self, text: str) -> int:
        tok = getattr(self.tokenizer, "tokenizer", self.tokenizer)  # a processor wraps it
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def score(self, examples):
        fast, _, _ = _unsloth()
        fast.for_inference(self.model)
        try:
            return evaluate(examples, self.generate_fn(),
                            max_new_tokens=self.config.get("eval_max_new_tokens"),
                            count_tokens=self._count_tokens)
        finally:
            fast.for_training(self.model, bool(self.config.get("use_gradient_checkpointing", True)))

    # -- run --------------------------------------------------------------
    def train(self):
        cfg = self.config
        tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        _, trainer_cls, config_cls = _unsloth()
        if self.model is None:
            self.load_model()
        train_ds, eval_ds = self.load_dataset()
        examples = eval_examples(eval_ds, cfg.get("eval_max_rows")) if eval_ds is not None else []
        report = {"model": cfg["model_name"], "task": "text-diffusion",
                  "train_rows": len(train_ds), "eval_rows": len(examples),
                  "skipped_rows": self.skipped_rows}
        trainer = trainer_cls(model=self.model,
                              args=config_cls(**training_args(cfg, config_cls, tl)),
                              train_dataset=train_ds, processing_class=self.tokenizer)

        def finalize(rep):
            results = {"base": rep.pop("base"), "tuned": rep.pop("tuned")}
            rep.update(build_report(examples, results, source="held-out"))
            rep["base"] = results["base"]["aggregate"]
            rep["tuned"] = results["tuned"]["aggregate"]

        def save(out):
            self.model.save_pretrained(out)
            self.tokenizer.save_pretrained(out)

        return common.run_stages(
            tl, cfg, report, fit=lambda: common.fit(trainer, tl), save=save,
            evaluate=(lambda: self.score(examples)) if examples else None,
            finalize=finalize if examples else None,
            metrics=("exact_match", "token_f1", "cer"))


main = cli(TextDiffusionTrainer, "Fine-tune a text-diffusion language model")


if __name__ == "__main__":
    main()
