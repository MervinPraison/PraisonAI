"""Train a decision model (``task: decision``) with unsloth's FastDecisionModel.

A decision model reads an input (the *state*) and answers named questions by
scoring the options you give it, returning the choice with calibrated
probabilities instead of generating text. unsloth 2026.12 ships it for torch
(CUDA / XPU / CPU) and for Apple MLX: ``FastDecisionModel`` and
``DecisionTrainer`` (https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth).

Each row has three fields; ``questions`` and ``gold`` may be dicts or JSON strings:

* ``state``: the input, such as a customer message.
* ``questions``: name -> ``{type, instructions, criteria}`` where ``type`` is
  ``choice`` (``criteria``: a dict or list of option names), ``noul`` (yes/no)
  or ``score`` (``criteria``: an ordered list of levels).
* ``gold``: name -> the answer: the choice key, ``true`` / ``false``, or the
  level index starting at 0.

When every row asks the same questions, give them once as ``questions:`` in
the config and leave the column out; rows then hold only ``state`` and ``gold``.

Rows are checked before the model loads (gold must fit its question), so a bad
row fails in a second, with its row number. Held-out rows (``eval_size``)
score the base model, the tuned model, and fit the confidence calibration
(``calibrate: false`` turns that off); the report is ``eval.json``.

Config keys (defaults in ``DEFAULTS``): model_name, dataset, questions,
max_samples, max_seq_length, load_in_4bit, lora_r, lora_alpha, lora_dropout,
per_device_train_batch_size, gradient_accumulation_steps, num_train_epochs,
max_steps, learning_rate, head_learning_rate, label_smoothing, brier_weight,
ordinal_weight, warmup_steps, weight_decay, eval_size, calibrate, seed,
output_dir, final_model_dir, save_method (lora | merged), training_kwargs,
model_kwargs, hf_model_name / push_to_hub.

Heavy imports happen inside functions: importing this module needs only yaml.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence

from praisonai_train.train import _st_common as common
from praisonai_train.train.tasks import cli

logger = logging.getLogger(__name__)

QUESTION_TYPES = ("choice", "noul", "score")
_RECIPE_KEYS = ("head_learning_rate", "label_smoothing", "brier_weight", "ordinal_weight",
                "kl_weight", "permute_fields")

DEFAULTS = {
    "max_seq_length": 2048,
    "load_in_4bit": True,
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "num_train_epochs": 2,
    "learning_rate": 2e-4,
    "warmup_steps": 10,
    "weight_decay": 0.01,
    "eval_size": 0.1,
    "calibrate": True,
    "seed": 3407,
    "output_dir": "outputs",
    "final_model_dir": "lora_decision_model",
    "save_method": "lora",
}


def _parsed(value):
    """A JSON string holding an object or list is decoded; anything else is kept."""
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _check_question(name: str, q: Any) -> None:
    if not isinstance(q, Mapping) or q.get("type") not in QUESTION_TYPES:
        kind = q.get("type") if isinstance(q, Mapping) else q
        raise ValueError(f"question {name!r}: type {kind!r} is not one of "
                         f"{', '.join(QUESTION_TYPES)}.")
    crit = q.get("criteria")
    if q["type"] == "choice":
        if not (isinstance(crit, (Mapping, list)) and crit
                and all(isinstance(k, str) for k in crit)):
            raise ValueError(f"question {name!r}: a choice question needs criteria "
                             "naming its options (a dict of option -> meaning, or a list).")
    elif q["type"] == "score":
        if not (isinstance(crit, list) and crit):
            raise ValueError(f"question {name!r}: a score question needs criteria: "
                             "an ordered list of levels.")


def _check_gold(name: str, q: Mapping, gold: Any) -> Any:
    kind, crit = q["type"], q.get("criteria")
    if kind == "choice":
        if gold not in list(crit):
            raise ValueError(f"gold for {name!r} is {gold!r}, not one of its criteria "
                             f"({', '.join(map(str, crit))}).")
        return gold
    if kind == "noul":
        if isinstance(gold, str) and gold.strip().lower() in ("true", "false"):
            return gold.strip().lower() == "true"
        if isinstance(gold, bool):
            return gold
        raise ValueError(f"gold for {name!r} is {gold!r}; a yes/no question takes true or false.")
    if isinstance(gold, bool) or not isinstance(gold, int) or not 0 <= gold < len(crit):
        raise ValueError(f"gold for {name!r} is {gold!r}; a score question takes a level "
                         f"index 0 to {len(crit) - 1}.")
    return gold


def check_rows(rows: Sequence[Mapping], shared_questions: Optional[Mapping] = None) -> List[dict]:
    """Rows as ``{state, questions, gold}`` dicts, each gold answer checked against its question.

    Raises ``ValueError`` naming the row (1-based) and the question.
    """
    if not len(rows):
        raise ValueError("The dataset has no rows.")
    out = []
    for n, raw in enumerate(rows, 1):
        try:
            state = _parsed(raw.get("state"))
            if state is None or (isinstance(state, str) and not state.strip()):
                raise ValueError("it has no state (the input text).")
            questions = _parsed(raw.get("questions")) or shared_questions
            if not isinstance(questions, Mapping) or not questions:
                raise ValueError("it has no questions (set a questions column, or questions: "
                                 "in the config).")
            gold = _parsed(raw.get("gold") if raw.get("gold") is not None else raw.get("answers"))
            if not isinstance(gold, Mapping):
                raise ValueError("it has no gold (a dict: question name -> answer).")
            clean = {}
            for name, q in questions.items():
                _check_question(name, q)
                if name not in gold:
                    raise ValueError(f"question {name!r} has no gold answer.")
                clean[name] = _check_gold(name, q, _parsed(gold[name]))
        except ValueError as exc:
            raise ValueError(f"row {n}: {exc}") from None
        out.append({"state": state, "questions": dict(questions), "gold": clean})
    return out


class DecisionTaskTrainer:
    """Reads the same config.yaml as the LLM trainer, with ``task: decision``."""

    def __init__(self, config_path: str = "config.yaml", config: Optional[Mapping] = None):
        self.config = common.read_config(config_path, config, DEFAULTS, "a decision")
        cfg = self.config
        if cfg.get("load_in_8bit"):
            raise ValueError("load_in_8bit is not supported by decision models (unsloth "
                             "refuses it); use load_in_4bit or 16-bit.")
        if cfg["save_method"] not in ("lora", "merged"):
            raise ValueError("save_method must be lora or merged.")
        if not 0 <= float(cfg["eval_size"] or 0) < 1:
            raise ValueError(f"eval_size must be from 0 up to (not including) 1, got {cfg['eval_size']}.")
        shared = _parsed(cfg.get("questions"))
        if shared is not None:
            if not isinstance(shared, Mapping) or not shared:
                raise ValueError("questions must be a dict of name -> question.")
            for name, q in shared.items():
                _check_question(name, q)
        cfg["questions"] = shared
        self.model = self.tokenizer = None

    # -- data -------------------------------------------------------------
    def load_dataset(self) -> List[dict]:
        ds = common.load_raw_dataset(self.config)
        return check_rows(list(ds), self.config["questions"])

    # -- model ------------------------------------------------------------
    def load_model(self):
        from unsloth import FastDecisionModel
        from praisonai_train.train.llm.model_compat import passthrough_kwargs
        cfg = self.config
        kw = {"model_name": cfg["model_name"], "max_seq_length": int(cfg["max_seq_length"]),
              "load_in_4bit": bool(cfg["load_in_4bit"]),
              "full_finetuning": common.full_finetuning(cfg)}
        kw.update(passthrough_kwargs(cfg, FastDecisionModel.from_pretrained, "model_kwargs", kw))
        model, tok = FastDecisionModel.from_pretrained(**kw)
        if not kw["full_finetuning"]:
            model = FastDecisionModel.get_peft_model(
                model, r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
                lora_dropout=float(cfg["lora_dropout"]), use_gradient_checkpointing="unsloth",
                random_state=int(cfg["seed"]))
        self.model, self.tokenizer = model, tok
        return model

    # -- run --------------------------------------------------------------
    def _args(self, timeline):
        from transformers import TrainingArguments
        from unsloth import is_bfloat16_supported
        cfg = self.config
        args = {"per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
                "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
                "warmup_steps": int(cfg["warmup_steps"]),
                "learning_rate": float(cfg["learning_rate"]),
                "lr_scheduler_type": cfg.get("lr_scheduler_type", "cosine"),
                "weight_decay": float(cfg["weight_decay"]),
                "bf16": bool(is_bfloat16_supported()), "fp16": not is_bfloat16_supported(),
                "logging_steps": int(cfg.get("logging_steps") or 1),
                "seed": int(cfg["seed"]), "report_to": "none",
                **common.checkpoint_args(timeline, cfg)}
        if cfg.get("max_steps"):
            args["max_steps"] = int(cfg["max_steps"])
        else:
            args["num_train_epochs"] = float(cfg["num_train_epochs"])
        args.update(cfg.get("training_kwargs") or {})
        return TrainingArguments(**args)

    def train(self) -> Mapping:
        """Run the timeline (see ``timeline.py``); a rerun continues from the last checkpoint."""
        cfg = self.config
        tl = common.open_timeline(cfg)
        if tl.finished:
            return common.finish(tl, cfg)
        rows = self.load_dataset()  # a bad row stops here, before the model loads
        model = self.model or self.load_model()
        from unsloth import DecisionTrainer, FastDecisionModel
        tok = self.tokenizer
        items, build = FastDecisionModel.build_dataset(rows, tok, model)
        if build.get("skipped"):
            print(f"NOTE: {build['skipped']} of {build['total']} decisions skipped: "
                  f"{build.get('reason')}")
        eval_size = float(cfg["eval_size"] or 0)
        train_items, eval_items = (FastDecisionModel.split_holdout(
            items, seed=int(cfg["seed"]), fraction=eval_size) if eval_size else (items, []))
        if not train_items:
            raise ValueError("No decisions are left to train on (all skipped or held out).")
        report: Dict[str, Any] = {"model": cfg["model_name"], "train_items": len(train_items),
                                  "eval_items": len(eval_items), "skipped": build.get("skipped", 0)}
        extra = {k: cfg[k] for k in _RECIPE_KEYS if cfg.get(k) is not None}
        trainer = DecisionTrainer(model=model, processing_class=tok, train_dataset=train_items,
                                  eval_dataset=eval_items or None, args=self._args(tl), **extra)

        def fit():
            stats = common.fit(trainer, tl)
            if eval_items and cfg["calibrate"]:
                report["calibration"] = FastDecisionModel.calibrate(model, tok, eval_items)
            elif eval_items:
                pass
            else:
                print("NOTE: eval_size is 0, so confidences are not calibrated.")
            return stats

        def save(out):
            (model.save_pretrained_merged if cfg["save_method"] == "merged"
             else model.save_pretrained)(out)

        return common.run_stages(
            tl, cfg, report, fit=fit, save=save,
            evaluate=(lambda: FastDecisionModel.evaluate(model, tok, eval_items)) if eval_items else None,
            metrics=("accuracy", "ece", "loss"))


main = cli(DecisionTaskTrainer, "Train a decision model (unsloth FastDecisionModel)")


if __name__ == "__main__":
    main()
