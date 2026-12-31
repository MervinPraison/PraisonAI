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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import yaml

logger = logging.getLogger(__name__)

LOCAL_DATA_EXTENSIONS = (".json", ".jsonl", ".csv", ".parquet")

# Linear layers that are output heads, never LoRA targets (proj_out: Whisper's,
# tied to the token embeddings).
HEAD_NAMES = frozenset({"lm_head", "score", "classifier", "proj_out"})


def missing_dependency(module: str, hint: str, exc: BaseException) -> RuntimeError:
    """Report a missing dependency or the actual failure of an installed one."""
    import importlib.util
    from importlib import metadata

    name = module.replace("_", "-")
    try:
        installed = importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        installed = False
    if not installed:
        return RuntimeError(f"{name} is needed: {hint}")
    try:
        torch = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch = "not installed"
    return RuntimeError(
        f"{name} is installed but failed to import ({type(exc).__name__}: {exc}). "
        f"Installed torch: {torch}. If this environment pins dependencies for LLM "
        f"training, activate a separate virtual environment and run: {hint}")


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
    explicit_columns = tuple(config.get(f"{role}_column") for role in aliases)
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
            if alias in names and alias not in explicit_columns and alias not in found.values():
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


def load_raw_splits(config: Mapping):
    """(train, held-out) raw rows: ``eval_dataset`` (same shapes as
    ``dataset``, e.g. a benchmark's test split; capped by ``max_eval_samples``)
    when set, else a seeded ``eval_size`` split of ``dataset``."""
    ds = load_raw_dataset(config)
    if not config.get("eval_dataset"):
        return split_eval(ds, config)
    held = load_raw_dataset({"dataset": config["eval_dataset"],
                             "max_samples": config.get("max_eval_samples")})
    return ds, held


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
    os.makedirs(out, exist_ok=True)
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


# -- the run timeline (see timeline.py) ------------------------------------
def open_timeline(config: Mapping):
    """The run's :class:`~praisonai_train.train.timeline.Timeline` in ``output_dir``."""
    from praisonai_train.train.timeline import Timeline
    return Timeline(config["output_dir"], config)


def checkpoint_args(timeline, config: Mapping) -> dict:
    """TrainingArguments that keep resumable checkpoints in the timeline's
    folder (every ``save_steps``, default 200, and at the end; the newest
    ``save_total_limit``, default 2)."""
    return {"output_dir": timeline.checkpoint_dir, "save_strategy": "steps",
            "save_steps": int(config.get("save_steps") or 200),
            "save_total_limit": int(config.get("save_total_limit") or 2)}


def fit(trainer, timeline) -> dict:
    """``trainer.train()`` from the timeline's last checkpoint, if any. With
    training already finished it only loads the final weights."""
    ckpt = timeline.last_checkpoint()
    if ckpt:
        print(f"Resuming training from {ckpt}")
    trainer.train(**({"resume_from_checkpoint": ckpt} if ckpt else {}))
    state = getattr(trainer, "state", None)
    return {"global_step": int(getattr(state, "global_step", 0) or 0)}


def hub_repo(config: Mapping) -> Optional[str]:
    """The hub repo to push to: ``hf_model_name``, or ``hub_model_id`` with
    ``push_to_hub``; None when not asked (or ``push_to_hub: false``)."""
    if config.get("push_to_hub") is False:
        return None
    repo = config.get("hf_model_name") or (config.get("hub_model_id")
                                           if config.get("push_to_hub") else None)
    if config.get("push_to_hub") and not repo:
        logger.warning("push_to_hub is set but no hf_model_name/hub_model_id; not pushed.")
    return repo


def push_folder(out: str, repo: str, config: Mapping) -> dict:
    """Upload ``out`` to ``repo``; refused on personal info, card/configs sent scrubbed (_privacy)."""
    from praisonai_train import _privacy
    from praisonai_train._hub import commit_kwargs
    staged = _privacy.check_folder(out, config)
    message = commit_kwargs(config)
    from huggingface_hub import HfApi
    api = HfApi(token=config.get("hf_token") or None)
    api.create_repo(repo, private=bool(config.get("hf_private", True)), exist_ok=True)
    api.upload_folder(repo_id=repo, folder_path=out, ignore_patterns=[*staged, *_privacy.NEVER_PUSHED],
                      **message)
    for name, data in staged.items():
        api.upload_file(path_or_fileobj=data, path_in_repo=name, repo_id=repo, **message)
    return {"repo": repo}


def finish(timeline, config: Mapping) -> dict:
    """The stored report, pushed once to each hub repo asked for."""
    repo = hub_repo(config)
    if repo:
        timeline.run(f"push:{repo}", lambda: push_folder(output_dir(config), repo, config))
    return timeline.result("report")


def run_stages(timeline, config: Mapping, report: dict, *, fit: Callable[[], Any],
               save: Callable[[str], Any], evaluate: Optional[Callable[[], Any]] = None,
               finalize: Optional[Callable[[dict], Any]] = None,
               metrics: Sequence[str] = ()) -> dict:
    """The shared timeline: base eval -> train -> tuned eval -> save -> report -> push.

    Each section runs once (see Timeline.run). ``fit()`` trains, resuming from
    the last checkpoint, and is called again to bring the trained weights back
    when a later section still has to run. ``evaluate()`` returns JSON metrics
    on the held-out rows, ``save(out)`` writes the model, ``finalize(report)``
    shapes the report before it is written.
    """
    if evaluate is not None:
        report["base"] = timeline.run("base_eval", evaluate)
    report["train"] = timeline.run("train", fit, restore=lambda _: fit())
    if evaluate is not None:
        report["tuned"] = timeline.run("tuned_eval", evaluate)
    out = output_dir(config)
    timeline.run("save", lambda: save(out) and None)
    if finalize is not None:
        finalize(report)
    write_report(out, report)
    from praisonai_train.train import model_card
    model_card.write(out, config, report, hub_repo(config) or out)
    print_report(report, metrics)
    timeline.run("report", lambda: report)
    return finish(timeline, config)
