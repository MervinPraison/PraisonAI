"""``README.md`` model card for a saved model folder, built only from what the
run already has: base model, task and method, dataset and rows, base vs tuned
eval, training settings and how to load it.

``model_card:`` in the config: ``auto`` (default) writes it, replacing a card a
library wrote (PEFT's template, sentence-transformers' one); ``off`` writes
none; a file path copies that card instead. A README without front matter
(written by hand) is kept. Local paths never appear, only their basename."""
from __future__ import annotations

import json
import math
import os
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
    "text-diffusion": ("text-generation", "transformers", ["from transformers import AutoModel",
                       'model = AutoModel.from_pretrained("{w}", trust_remote_code=True)']),
}
TEMPLATE_MARK = "More Information Needed"


def _task(config: Mapping, report: Mapping) -> str:
    from praisonai_train.train.tasks import spec_for
    task = str(config.get("task") or report.get("task") or "llm")
    spec = spec_for(task)
    return spec.name if spec else task


def public(name) -> str:
    """A hub id as is; a local file or folder as its basename only."""
    name = str(name or "")
    return os.path.basename(name.rstrip("/")) if os.path.exists(name) or name.startswith(("/", "~", ".")) else name


def _num(v) -> str:
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    return f"{v:.4f}" if ok else "not measured"


def render(out: str, config: Mapping, report: Mapping, where: str) -> str:
    from praisonai_train.train._st_common import dataset_source
    task, raw_base = _task(config, report), config.get("model_name") or report.get("model", "")
    base, tag, lib, load = public(raw_base), *TASKS.get(task, TASKS["llm"])
    adapter_path = os.path.join(out, "adapter_config.json")
    adapter = json.loads(_read(adapter_path)) if os.path.isfile(adapter_path) else None
    if adapter and task != "image":
        cls = "AutoPeftModel" + PEFT_CLASSES.get(str(adapter.get("task_type")), "")
        lib, load = "peft", [f"from peft import {cls}", f'model = {cls}.from_pretrained("{{w}}")']
    r = int(config.get("lora_r") or 0)
    method = f"LoRA (r={r}, alpha={config.get('lora_alpha')})" if adapter or r or task == "image" \
        else "full fine-tune"
    name, split = dataset_source(config)
    data = public(name)
    front = ["---"] + ([f"base_model: {base}"] if base == str(raw_base) else []) + [
        f"library_name: {lib}", f"pipeline_tag: {tag}"] + (
        [f"datasets: [{data}]"] if data == str(name) and name else []) + [
        f"tags: [praisonai-train, {task}]", "---", ""]
    lines = front + [f"# {public(where) or 'model'}", "",
                     f"Fine-tuned from `{base}` with PraisonAI Train: task `{task}`, method {method}.",
                     "", "## Data", "", f"`{data}`" + (f" (split `{split}`)" if split else "") +
                     f": {report.get('train_rows', '?')} training rows, "
                     f"{report.get('eval_rows', '?')} held-out rows."]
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
    load = [ln.format(w=where, b=base) for ln in load]
    return "\n".join(lines + ["", "## Load it", "", "```python", *load, "```", ""])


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
        fh.write(render(out, config, report, public(where or out)))
