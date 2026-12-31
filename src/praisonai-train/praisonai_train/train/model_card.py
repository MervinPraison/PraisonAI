"""``README.md`` model card for a saved model folder, built only from what the
run already has (base model, method, data, eval, settings, how to load it).
``model_card:`` in the config: ``auto`` (default) writes it, replacing a card a
library wrote (PEFT's template, sentence-transformers' one); ``off`` writes
none; a file path copies that card instead. A README without front matter
(written by hand) is kept. No local path ever appears: only Hub ids are
named; otherwise "a local model" / "a local dataset" and a ``./`` load path."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
from typing import Mapping

SETTINGS = ("lora_r", "lora_alpha", "lora_dropout", "learning_rate", "num_train_epochs",
            "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
            "max_seq_length", "warmup_ratio", "lr_scheduler_type", "load_in_4bit", "seed")
PEFT_CLASSES = {"CAUSAL_LM": "ForCausalLM", "SEQ_CLS": "ForSequenceClassification",
                "TOKEN_CLS": "ForTokenClassification", "FEATURE_EXTRACTION": "ForFeatureExtraction"}
# task -> (pipeline_tag, library_name, load lines; {w} = where the model is)
TASKS = {
    "llm": ("text-generation", "transformers", ["from transformers import AutoModelForCausalLM",
            'model = AutoModelForCausalLM.from_pretrained("{w}")']),
    "vision": ("image-text-to-text", "transformers", ["from transformers import AutoModelForImageTextToText",
               'model = AutoModelForImageTextToText.from_pretrained("{w}")']),
    "embedding": ("sentence-similarity", "sentence-transformers", [
        "from sentence_transformers import SentenceTransformer", 'model = SentenceTransformer("{w}")']),
    "reranker": ("text-ranking", "sentence-transformers", [
        "from sentence_transformers import CrossEncoder", 'model = CrossEncoder("{w}")']),
    "classification": ("text-classification", "transformers", [
        "from transformers import pipeline", 'classify = pipeline("text-classification", model="{w}")']),
    "speech": ("automatic-speech-recognition", "transformers", [
        "from transformers import pipeline", 'asr = pipeline("automatic-speech-recognition", model="{w}")']),
    "tts": ("text-to-speech", "transformers", ["from transformers import AutoModelForCausalLM",
            'model = AutoModelForCausalLM.from_pretrained("{w}")']),
    "image": ("text-to-image", "diffusers", ["from diffusers import DiffusionPipeline",
              'pipe = DiffusionPipeline.from_pretrained("{b}")', 'pipe.load_lora_weights("{w}")']),
    "decision": ("text-classification", "unsloth", ["from unsloth import FastDecisionModel",
                 'model, tokenizer = FastDecisionModel.from_pretrained("{w}")']),
    "text-diffusion": ("text-generation", "transformers", ["from transformers import AutoModel",
                       'model = AutoModel.from_pretrained("{w}", trust_remote_code=True)']),
}
TEMPLATE_MARK = "More Information Needed"


def _task(config: Mapping, report: Mapping) -> str:
    from praisonai_train.train.tasks import spec_for
    task = str(config.get("task") or report.get("task") or "llm")
    spec = spec_for(task)
    return spec.name if spec else task


HUB_ID, LOCAL_FILES = re.compile(r"^[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?$"), (".json", ".jsonl", ".csv", ".parquet", ".txt")


def hub_id(name) -> str:
    """``name`` when it reads as a Hub id (never a local path or data file), else ""."""
    name = str(name or "")
    ok = HUB_ID.match(name) and not os.path.exists(name) and not name.lower().endswith(LOCAL_FILES)
    return name if ok else ""


def _base_id(raw_base, adapter) -> str:
    """The base model's Hub id: its name, the adapter's base, or a local folder's config."""
    cfg = os.path.join(str(raw_base), "config.json")
    named = json.loads(_read(cfg)).get("_name_or_path") if os.path.isfile(cfg) else None
    return hub_id(raw_base) or hub_id((adapter or {}).get("base_model_name_or_path")) or hub_id(named)


def _num(v) -> str:
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    return f"{v:.4f}" if ok else "not measured"


def _row_counts(report: Mapping) -> str:
    """": N training rows, M held-out rows." with what the run knows; "." when it knows neither.

    The text LLM trainer passes an empty report, which printed "? training rows".
    """
    parts = [f"{report[k]} {label}" for k, label in (("train_rows", "training rows"),
                                                     ("eval_rows", "held-out rows"))
             if isinstance(report.get(k), int) and not isinstance(report.get(k), bool)]
    return (": " + ", ".join(parts) + ".") if parts else "."


def add_tags(card: str, config: Mapping) -> str:
    """``card`` with ``tags`` of the config behind the tags this module writes.

    A card that someone else wrote is returned as it is: its tags are the
    author's. Tags already there are not repeated."""
    tags = config.get("tags")
    if not tags:
        return card
    import yaml
    front = re.match(r"\A---\r?\n(.*?)\r?\n---(?=\r?\n|$)", card, re.DOTALL)
    line = None
    if front:
        line = re.search(r"^tags: \[([^\r\n]*)\](?=\r?$)", front.group(1), re.MULTILINE)
    parsed = None
    if line:
        try:
            parsed = yaml.safe_load(line.group())
        except yaml.YAMLError:
            parsed = None
    existing = parsed.get("tags") if isinstance(parsed, dict) else None
    if not isinstance(existing, list) or not existing or str(existing[0]) != "praisonai-train":
        print("WARNING: tags were not added: the model card was not written by praisonai-train. "
              "Add them to the card itself.")
        return card
    present = [str(tag) for tag in existing]
    added = []
    for tag in tags if isinstance(tags, (list, tuple, set)) else [tags]:
        clean = str(tag).strip()
        if clean and clean not in present:
            present.append(clean)
            # JSON strings are YAML strings, also for a tag such as "no" or "license:mit".
            added.append(json.dumps(clean, ensure_ascii=False))
    if not added:
        return card
    inner = line.group(1).rstrip().rstrip(",").rstrip()
    start, end = front.start(1) + line.start(), front.start(1) + line.end()
    return f"{card[:start]}tags: [{inner}, {', '.join(added)}]{card[end:]}"


def render(out: str, config: Mapping, report: Mapping, where: str) -> str:
    from praisonai_train.train._st_common import dataset_source
    task, raw_base = _task(config, report), config.get("model_name") or report.get("model", "")
    tag, lib, load = TASKS.get(task, TASKS["llm"])
    adapter_path = os.path.join(out, "adapter_config.json")
    adapter = json.loads(_read(adapter_path)) if os.path.isfile(adapter_path) else None
    base = _base_id(raw_base, adapter)
    if adapter and task not in ("image", "decision"):
        cls = "AutoPeftModel" + PEFT_CLASSES.get(str(adapter.get("task_type")), "")
        lib, load = "peft", [f"from peft import {cls}", f'model = {cls}.from_pretrained("{{w}}")']
    r = int(config.get("lora_r") or 0)
    method = f"LoRA (r={r}, alpha={config.get('lora_alpha')})" if adapter or r or task == "image" \
        else "full fine-tune"
    name, split = dataset_source(config)
    data = hub_id(name)
    repo = where if "/" in where and hub_id(where) else ""
    from praisonai_train.train import card_facts as facts
    lic = facts.base_license(str(raw_base)) or (facts.base_license(base) if base else None)
    front = ["---"] + ([f"base_model: {base}"] if base else []) + ([f"license: {lic}"] if lic else []) + [
        f"library_name: {lib}", f"pipeline_tag: {tag}"] + (
        [f"datasets: [{data}]"] if data else []) + [
        f"tags: [praisonai-train, {task}]", "---", ""]
    title = repo.split("/")[-1] if repo else "Fine-tuned " + (base or "model")
    lines = front + [f"# {title}", "",
                     f"Fine-tuned from {f'`{base}`' if base else 'a local model'} with PraisonAI Train: task `{task}`, method {method}.",
                     "", "## Data", "", (f"`{data}`" if data else "A local dataset") +
                     (f" (split `{split}`)" if split else "") + _row_counts(report)]
    base_m, tuned = report.get("base") or {}, report.get("tuned") or {}
    keys = [k for k in sorted(tuned) if isinstance(tuned[k], (int, float)) and not isinstance(tuned[k], bool)]
    lines += ["", "## Evaluation (held-out rows)", ""]
    if keys:
        lines += ["| metric | base | tuned |", "|---|---|---|"]
        lines += [f"| {k} | {_num(base_m.get(k))} | {_num(tuned[k])} |" for k in keys]
    else:
        lines += ["Not measured: evaluation was off for this run."]
    lines += ["", "## Training settings", "", "| setting | value |", "|---|---|"]
    lines += [f"| {k} | {config[k]} |" for k in SETTINGS if config.get(k) is not None]
    for head, body in (("Limits", facts.limits(report)), ("Samples", facts.samples(out)),
                        ("Run", facts.run_facts(config, report))):
        lines += ["", f"## {head}", "", *body] if body else []
    target = repo or "./" + os.path.basename(os.path.normpath(out))
    load = [ln.format(w=target, b=base or "<base model>") for ln in load]
    card = "\n".join(lines + ["", "## Load it", "", "```python", *load, "```", ""])
    return add_tags(card, config)


def _read(path: str) -> str:
    with open(path) as fh:
        return fh.read()


def write(out: str, config: Mapping, report: Mapping, where: str = "") -> None:
    mode, path = config.get("model_card", "auto"), os.path.join(out, "README.md")
    if mode is False or str(mode).lower() in ("off", "false", "no"):  # YAML reads off as False
        return
    if mode not in (None, True, "auto"):
        shutil.copyfile(os.path.expanduser(str(mode)), path)
        return
    if os.path.isfile(path):
        old = _read(path)
        if not (old.startswith("---") or TEMPLATE_MARK in old):
            return  # written by hand
    with open(path, "w") as fh:
        from praisonai_train import _privacy  # every card goes through the one sanitiser
        fh.write(_privacy.scrub(render(out, config, report, str(where or ""))))
