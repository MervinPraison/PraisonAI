"""``README.md`` model card for a saved model folder, in place of PEFT's empty
template: base model, task and method, dataset and rows, base vs tuned eval,
training settings and how to load it. A README someone wrote is kept."""
from __future__ import annotations

import json
import os
from typing import Mapping

SETTINGS = ("lora_r", "lora_alpha", "lora_dropout", "learning_rate", "num_train_epochs",
            "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
            "max_seq_length", "warmup_ratio", "lr_scheduler_type", "load_in_4bit", "seed")
PEFT_CLASSES = {"CAUSAL_LM": "ForCausalLM", "SEQ_CLS": "ForSequenceClassification",
                "TOKEN_CLS": "ForTokenClassification", "FEATURE_EXTRACTION": "ForFeatureExtraction"}
TEMPLATE_MARK = "More Information Needed"


def render(out: str, config: Mapping, report: Mapping, where: str) -> str:
    from praisonai_train.train._st_common import dataset_source
    base, task = config.get("model_name") or report.get("model", ""), config.get("task", "llm")
    adapter_path = os.path.join(out, "adapter_config.json")
    adapter = json.loads(_read(adapter_path)) if os.path.isfile(adapter_path) else None
    r = int(config.get("lora_r") or 0)
    method = f"LoRA (r={r}, alpha={config.get('lora_alpha')})" if adapter or r else "full fine-tune"
    name, split = dataset_source(config)
    lines = ["---", f"base_model: {base}", f"library_name: {'peft' if adapter else 'transformers'}",
             f"tags: [praisonai-train, {task}]", "---", "",
             f"# {os.path.basename(where.rstrip('/'))}", "",
             f"Fine-tuned from `{base}` with PraisonAI Train: task `{task}`, method {method}.", "",
             "## Data", "", f"`{name}`" + (f" (split `{split}`)" if split else "") +
             f": {report.get('train_rows', '?')} training rows, "
             f"{report.get('eval_rows', '?')} held-out rows."]
    base_m, tuned = report.get("base") or {}, report.get("tuned") or {}
    keys = [k for k in sorted(tuned) if isinstance(tuned[k], (int, float))]
    if keys:
        lines += ["", "## Evaluation (held-out rows)", "", "| metric | base | tuned |", "|---|---|---|"]
        lines += [f"| {k} | {_num(base_m.get(k))} | {_num(tuned[k])} |" for k in keys]
    lines += ["", "## Training settings", "", "| setting | value |", "|---|---|"]
    lines += [f"| {k} | {config[k]} |" for k in SETTINGS if config.get(k) is not None]
    if adapter:
        cls = "AutoPeftModel" + PEFT_CLASSES.get(str(adapter.get("task_type")), "")
        load = [f"from peft import {cls}", f'model = {cls}.from_pretrained("{where}")']
    else:
        load = ["from transformers import AutoModel", f'model = AutoModel.from_pretrained("{where}")']
    return "\n".join(lines + ["", "## Load it", "", "```python", *load, "```", ""])


def _read(path: str) -> str:
    with open(path) as fh:
        return fh.read()


def _num(v) -> str:
    return f"{v:.4f}" if isinstance(v, (int, float)) else "-"


def write(out: str, config: Mapping, report: Mapping, where: str = "") -> None:
    path = os.path.join(out, "README.md")
    if os.path.isfile(path) and TEMPLATE_MARK not in _read(path):
        return
    with open(path, "w") as fh:
        fh.write(render(out, config, report, where or out))
