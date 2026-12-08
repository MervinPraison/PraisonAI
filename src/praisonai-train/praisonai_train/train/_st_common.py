"""Shared pieces of the sentence-transformers trainers (embedding, reranker).

Config reading and checks, dataset loading from the hub or a local
json/jsonl/csv/parquet file, column-role mapping by alias, the held-out split,
LoRA targets read from the model, and the ``eval.json`` report.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Dict, List, Mapping, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)

LOCAL_DATA_EXTENSIONS = (".json", ".jsonl", ".csv", ".parquet")

# Linear layers that are output heads, never LoRA targets (proj_out: Whisper's,
# tied to the token embeddings).
HEAD_NAMES = frozenset({"lm_head", "score", "classifier", "proj_out"})


def read_config(config_path: str, config: Optional[Mapping], defaults: Mapping,
                what: str) -> dict:
    """The trainer's config: ``defaults`` under the file (or given mapping).

    ``model`` is accepted for ``model_name``; both model and dataset are
    required. ``what`` names the model kind in the error.
    """
    if config is None:
        with open(config_path, "r") as fh:
            config = yaml.safe_load(fh) or {}
    merged = {**defaults, **dict(config)}
    if "model" in merged and "model_name" not in merged:
        merged["model_name"] = merged["model"]
    if not merged.get("model_name"):
        raise ValueError(f"Set model_name (a {what} model id or folder).")
    if not merged.get("dataset"):
        raise ValueError("Set dataset (a hub id or a local json/jsonl/csv file).")
    return merged


def resolve_roles(column_names: Sequence[str], aliases: Mapping[str, Sequence[str]],
                  required: Sequence[str], config: Optional[Mapping] = None,
                  hint: str = "") -> Dict[str, str]:
    """Map each role to a dataset column.

    ``<role>_column`` in the config wins (and must exist); otherwise the first
    alias present. Roles in ``required`` must be found; ``hint`` says how to
    name them in the error.
    """
    config = config or {}
    names = list(column_names)
    found: Dict[str, str] = {}
    for role, role_aliases in aliases.items():
        explicit = config.get(f"{role}_column")
        if explicit:
            if explicit not in names:
                raise ValueError(f"{role}_column '{explicit}' is not in the dataset "
                                 f"(columns: {', '.join(names)}).")
            found[role] = explicit
            continue
        for alias in role_aliases:
            if alias in names and alias not in found.values():
                found[role] = alias
                break
    missing = [r for r in required if r not in found]
    if missing:
        raise ValueError(
            f"No {' or '.join(missing)} column. {hint}"
            f"set {missing[0]}_column. Columns: {', '.join(names)}.")
    return found


def dataset_source(config: Mapping):
    """(name, split) of ``dataset`` in any of its shapes: a string,
    ``{name, split}`` or a list of those (the first entry; the CLI writes a
    string as ``[{name: ...}]``). split is None when not given."""
    src = config.get("dataset")
    if isinstance(src, (list, tuple)):
        src = src[0] if src else None
    if isinstance(src, Mapping):
        return src.get("name"), src.get("split")
    return src, None


def local_dataset_path(config: Mapping) -> Optional[str]:
    """The local file or folder ``dataset`` names, or None (a hub id)."""
    name, _ = dataset_source(config)
    return str(name) if name is not None and os.path.exists(str(name)) else None


def load_raw_dataset(config: Mapping):
    """The ``dataset`` source as a datasets.Dataset (hub id or local file).

    ``dataset`` may be a string, ``{name, split}``, or a list of those (the
    LLM trainer's form; the first entry is used). ``max_samples`` caps rows.
    """
    from datasets import load_dataset
    name, split = dataset_source(config)
    split = split or "train"
    ext = os.path.splitext(str(name))[1].lower()
    if os.path.isfile(str(name)) and ext in LOCAL_DATA_EXTENSIONS:
        kind = {".jsonl": "json"}.get(ext, ext.lstrip("."))
        ds = load_dataset(kind, data_files=str(name), split="train")
    else:
        ds = load_dataset(name, split=split)
    if config.get("max_samples"):
        ds = ds.select(range(min(int(config["max_samples"]), len(ds))))
    return ds


def split_eval(ds, config: Mapping):
    """(train, held-out) by ``eval_size``; held-out is None when it is 0."""
    size = config.get("eval_size") or 0
    if size and len(ds) > 1:
        parts = ds.train_test_split(test_size=size, seed=int(config["seed"]))
        return parts["train"], parts["test"]
    return ds, None


def linear_layer_names(model) -> List[str]:
    """Short names of the model's Linear layers: the LoRA targets for any family.

    unsloth's embedding default is BERT's names (query/key/value/dense), which
    a Qwen3/Gemma embedding model does not have, so read the model instead.
    """
    import torch

    names = {name.rsplit(".", 1)[-1] for name, mod in model.named_modules()
             if isinstance(mod, torch.nn.Linear)}
    return sorted(n for n in names - HEAD_NAMES if not n.isdigit())


def full_finetuning(config: Mapping) -> bool:
    """Whether every weight trains: ``full_finetuning`` when set, else True when
    there is no LoRA (``lora_r`` unset or 0). unsloth freezes the base model
    unless LoRA or full fine-tuning is chosen, so a run without LoRA must say so."""
    if config.get("full_finetuning") is not None:
        return bool(config["full_finetuning"])
    return not int(config.get("lora_r") or 0)


def lora_kwargs(config: Mapping, model=None) -> dict:
    """LoraConfig arguments from ``lora_r`` / ``lora_alpha`` / ``lora_dropout``.

    ``lora_target_modules`` wins; otherwise every Linear layer of ``model``
    except output heads. ``peft_kwargs`` is merged last.
    """
    kw = {"r": int(config["lora_r"]),
          "lora_alpha": int(config.get("lora_alpha") or config["lora_r"]),
          "lora_dropout": float(config.get("lora_dropout") or 0.0)}
    if config.get("lora_target_modules"):
        kw["target_modules"] = list(config["lora_target_modules"])
    elif model is not None:
        kw["target_modules"] = linear_layer_names(model)
    kw.update(config.get("peft_kwargs") or {})
    return kw


def head_modules(model) -> List[str]:
    """Short names of the model's output heads (score, classifier, ...): kept
    fully trainable beside LoRA (``modules_to_save``) since they are new."""
    return sorted({name.rsplit(".", 1)[-1] for name, _ in model.named_modules()} & HEAD_NAMES)


def output_dir(config: Mapping) -> str:
    return config.get("final_model_dir") or os.path.join(config["output_dir"], "final")


def write_report(out: str, report: Mapping) -> str:
    """Write ``eval.json`` into ``out``; returns its path."""
    path = os.path.join(out, "eval.json")
    with open(path, "w") as fh:
        json.dump(report, fh, indent=2, default=float)
    return path


def print_report(report: Mapping, metrics: Sequence[str]) -> None:
    """Print ``key: base -> tuned`` for each tuned metric whose key has one of ``metrics``."""
    base, tuned = report.get("base") or {}, report.get("tuned") or {}
    for key in sorted(tuned):
        if any(m in key for m in metrics):
            print(f"{key}: {base.get(key, float('nan')):.4f} -> {tuned[key]:.4f}")


def push_if_asked(model, config: Mapping) -> None:
    if config.get("hf_model_name") or config.get("push_to_hub"):
        repo = config.get("hf_model_name") or config.get("hub_model_id")
        if repo:
            model.push_to_hub(repo, private=bool(config.get("hf_private", True)),
                              token=config.get("hf_token") or None)
        else:
            logger.warning("push_to_hub is set but no hf_model_name/hub_model_id; not pushed.")
