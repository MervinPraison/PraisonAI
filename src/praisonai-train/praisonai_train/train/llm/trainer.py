#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This script finetunes a model using Unsloth's fast training framework.
It supports both ShareGPT and Alpaca‑style datasets by converting raw conversation
data into plain-text prompts using a chat template, then pre‑tokenizing the prompts.
Extra debug logging is added to help trace the root cause of errors.
"""

import os
import json
import logging
import re
import sys
import yaml
import shutil
import difflib
import textwrap
import contextlib
import tempfile
import importlib
import subprocess
from functools import partial

from praisonai_train.train.llm.model_compat import (
    FINETUNE_SELECTORS,
    align_eos,
    generate_kwargs,
    moe_four_bit,
    is_sequence_classifier,
    chat_template_kwargs,
    derive_response_markers,
    choose_loader,
    debug_enabled,
    OTHER_PRECISIONS,
    LOADER_KWARGS_ONLY,
    NEEDS_16BIT_BASE,
    default_load_in_4bit,
    precision_value,
    gguf_load_kwargs,
    gguf_lora_problems,
    passthrough_kwargs,
    detect_end_of_turn,
    disable_router_logits,
    default_find_unused_parameters,
    has_usable_template,
    is_moe_config,
    load_model_config_dict,
    redact_config,
    unsupported_model_type,
    unwrap_tokenizer,
    wants_own_template,
)
from praisonai_train.train.llm.qat import qat_options, route_qat, save_torchao

logger = logging.getLogger(__name__)


def _debug(*args, **kwargs):
    """Trace output, shown only with PRAISON_DEBUG=1. The run summary box,
    WARNING and NOTE lines always print."""
    if debug_enabled():
        print(*args, **kwargs)

# Preference-tuning methods. Unsloth patches TRL's DPO, ORPO and KTO trainers
# alongside SFT (unsloth/__init__.py lists them in the trainers it rewrites), but
# this module could only ever run SFT -- so a dataset of chosen/rejected pairs had
# nowhere to go and the whole preference-tuning half of the library was
# unreachable from PraisonAI.
#
# Each entry names the TRL trainer and config class, the columns the dataset must
# provide, and whether the method needs a frozen reference model. Adding a method
# is one entry plus its import.
from praisonai_train.train.llm.methods import TRAINING_METHODS  # noqa: E402  (re-exported)
from praisonai_train.train.llm.rl_options import RL_KEYS, rl_options  # noqa: E402
from praisonai_train.train.llm.env_flags import config_env, unsloth_env  # noqa: E402

# Turn markers for masking the prompt out of the loss.
#
# TRL's `assistant_only_loss` needs `{% generation %}` in the chat template, and
# NONE of unsloth's 43 templates contain it (verified: grep -c "generation %}"
# unsloth/chat_templates.py -> 0). So `assistant_only_loss: auto` resolved to
# False for every template a user can actually select, and every instruction
# run trained on the prompt as well as the answer -- a quality loss with no
# error, announced only by a summary line reading "Loss mask: full sequence".
#
# Unsloth's own answer is `train_on_responses_only(trainer, instruction_part,
# response_part)` (unsloth/chat_templates.py:58-87), which masks by locating
# literal marker strings and works on any template. It needs the two markers,
# which vary by family -- hence this table.
RESPONSE_MARKERS = {
    "llama-3": ("<|start_header_id|>user<|end_header_id|>\n\n",
                "<|start_header_id|>assistant<|end_header_id|>\n\n"),
    "chatml": ("<|im_start|>user\n", "<|im_start|>assistant\n"),
    "gemma": ("<start_of_turn>user\n", "<start_of_turn>model\n"),
    # Gemma 4 renders <|turn>user / <|turn>model (google/gemma-4-E4B-it
    # chat_template.jinja), not Gemma 2/3's <start_of_turn>.
    "gemma4": ("<|turn>user\n", "<|turn>model\n"),
    "mistral": ("[INST]", "[/INST]"),
    "phi": ("<|user|>\n", "<|assistant|>\n"),
    # Phi-4 writes the role then <|im_sep|>, never a newline; ChatML markers
    # matched nothing in it. gpt-oss (harmony) answers on the final channel.
    "phi4": ("<|im_start|>user<|im_sep|>", "<|im_start|>assistant<|im_sep|>"),
    "gptoss": ("<|start|>user<|message|>", "<|start|>assistant<|channel|>final<|message|>"),
    "zephyr": ("<|user|>\n", "<|assistant|>\n"),
    # Inkling 2 (chat_template.jinja): <|message_user|><|content_text|>..., and the model's
    # reply opens <|message_model|> (then <|content_thinking|> or <|content_text|>).
    "inkling": ("<|message_user|>", "<|message_model|>"),
}

# Which markers a chat_template name uses. Matched longest-first so "llama-3.1"
# does not fall through to a shorter, wrong prefix.
TEMPLATE_TO_MARKERS = {
    "llama-3": "llama-3", "llama3": "llama-3", "llama-3.1": "llama-3",
    "llama-31": "llama-3", "llama": "llama-3",
    "chatml": "chatml", "qwen-2.5": "chatml", "qwen25": "chatml",
    "qwen2.5": "chatml", "qwen-25": "chatml", "qwen-3": "chatml",
    "qwen3": "chatml", "qwen3-instruct": "chatml", "qwen3-thinking": "chatml",
    # Qwen3.5 and Qwen4 own templates are ChatML (Qwen4's reference encoder
    # writes <|im_start|>assistant\n<think></think>... with thinking off).
    "qwen3.5": "chatml", "qwen35": "chatml", "qwen4": "chatml",
    "phi-4": "phi4", "phi4": "phi4", "gptoss": "gptoss", "gpt-oss": "gptoss",
    "lfm-2": "chatml", "lfm2": "chatml",
    "yi-chat": "chatml", "unsloth": "chatml",
    "gemma": "gemma", "gemma2": "gemma", "gemma-3": "gemma", "gemma3": "gemma",
    "gemma-3n": "gemma", "gemma3n": "gemma", "gemma-4": "gemma4", "gemma4": "gemma4",
    "gemma_chatml": "chatml", "gemma2_chatml": "chatml",
    "mistral": "mistral",
    "phi-3": "phi", "phi-35": "phi", "phi-3.5": "phi",
    "zephyr": "zephyr", "inkling": "inkling",
}


# The summary line has to name *which* route masked, because the two have very
# different coverage and "assistant replies only" hid that distinction.
_MASK_LABELS = {
    False: "full sequence (training on prompts too)",
    "assistant_only_loss": "assistant replies only (TRL assistant_only_loss)",
    "train_on_responses_only": "assistant replies only (turn markers from the chat template)",
}


# Phrasings the four runtimes use for the same condition. `torch.cuda.OutOfMemoryError`
# subclasses RuntimeError, so the CLI's catch-all swallowed it into a single ERROR
# line carrying torch's raw allocator dump -- the most common fine-tuning failure,
# and the one where a first-time user has no idea which number to change.
_OOM_MARKERS = (
    "out of memory",
    "cuda out of memory",
    "hip out of memory",
    "outofmemoryerror",
)

# Ordered cheapest-first: sequence length is usually the biggest lever and the
# least destructive to change. Same ordering unsloth validated in its studio
# backend (studio/backend/core/training/worker.py:4834-4845).
OOM_REMEDIATION = (
    "The GPU ran out of memory. In order of what usually helps most:\n"
    "  1. Lower max_seq_length (try 2048, or 4096 if you were higher)\n"
    "  2. Set use_gradient_checkpointing: unsloth (if it is off)\n"
    "  3. Lower per_device_train_batch_size, raising gradient_accumulation_steps\n"
    "     by the same factor to keep the effective batch size\n"
    "  4. Use a smaller model, or a 4-bit one (load_in_4bit: true)"
)


def is_out_of_memory(exc):
    """True when this exception is a GPU OOM, whatever runtime raised it.

    The class name is folded into the searched text rather than checked
    separately: `torch.cuda.OutOfMemoryError` is matched by the
    "outofmemoryerror" marker, so a separate `type(exc).__name__` branch was
    code no test could distinguish from its absence.
    """
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _OOM_MARKERS)


def _accepted_config_fields(cfg_cls):
    """Every key `cfg_cls` will accept, from its dataclass fields AND __init__.

    `__dataclass_fields__` is inherited, so a plain __init__ subclass of a
    dataclass reports its PARENT's fields and none of its own.
    UnslothTrainingArguments is exactly that (unsloth/trainer.py:445), so the
    drop-unknown filter deleted embedding_learning_rate -- the single value
    continued pretraining exists to set -- along with max_seq_length and
    packing. Nothing failed; the run just used the wrong learning rate.
    """
    import inspect

    fields = set(getattr(cfg_cls, "__dataclass_fields__", None) or ())
    try:
        params = inspect.signature(cfg_cls.__init__).parameters
    except (TypeError, ValueError):
        return fields or None
    # A **kwargs __init__ (unsloth's patched Unsloth*Config classes) still
    # forwards to the dataclass parent, which takes only its fields. Treating
    # **kwargs as "accept anything" let warmup_ratio through to a
    # transformers 5 config that silently drops it (no warmup at all).
    fields.update(n for n, p in params.items()
                  if n != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL))
    return fields or None


# LoRA options forwarded verbatim to get_peft_model. A module constant rather
# than a literal in the loop, so a test can read the list instead of grepping
# the method for each name -- the shape that let eight mutations survive.
PEFT_PASSTHROUGH = (
    "modules_to_save", "rank_pattern", "alpha_pattern", "use_dora",
    "finetune_last_n_layers", "layers_to_transform", "layers_pattern",
    "target_parameters", "init_lora_weights", "offload_layers",
)


# unsloth from_pretrained options a config may name at the top level. Listed
# only so validate_config does not call them unknown: they are forwarded by
# the loader's live signature (passthrough_kwargs), and any option not here
# still reaches unsloth through `model_kwargs:`.
LOADER_OPTIONS = (
    "text_only", "qat_scheme", "offload_embedding", "unsloth_tiled_mlp",
    "float8_kv_cache", "use_exact_model_name", "rope_scaling",
    "float32_mixed_precision", "resize_model_vocab", "fix_tokenizer",
)


def adapter_lora_settings(model):
    """The LoRA settings of an adapter that was loaded with the model, else {}.

    `model_name` may be the folder of an earlier run's adapter (round 2, or
    SFT then DPO). unsloth then keeps training that adapter, but only when
    get_peft_model is called with the adapter's own settings; any other value
    raises "Your model already has LoRA adapters. Your new parameters are
    different." after the model has loaded.
    """
    peft_config = getattr(model, "peft_config", None)
    cfg = peft_config.get("default") if isinstance(peft_config, dict) else None
    if cfg is None:
        return {}
    found = {}
    for key in ("r", "lora_alpha", "lora_dropout", "bias", "use_rslora", "use_dora",
                "layers_to_transform", "layers_pattern", "init_lora_weights"):
        if hasattr(cfg, key):
            found[key] = getattr(cfg, key)
    targets = getattr(cfg, "target_modules", None)
    if targets:
        found["target_modules"] = targets if isinstance(targets, str) else sorted(targets)
    tied = sorted(getattr(cfg, "modules_to_tie", None) or ())
    # Fold PEFT's embedding aliases without changing other qualified module names.
    aliases = {"model.embed_tokens": "embed_tokens", "model.lm_head": "lm_head"}
    saved = dict.fromkeys(aliases.get(name, name)
                          for name in [*(getattr(cfg, "modules_to_save", None) or ()), *tied])
    found["modules_to_save"] = list(saved) or None
    if hasattr(cfg, "ensure_weight_tying") or tied:
        found["ensure_weight_tying"] = bool(tied)
    return found


def model_access_kwargs(config, flag):
    """Everything that decides WHICH weights load, and how they are reached.

    A function rather than two inline blocks so a test can call it. The first
    version of its test reimplemented this assembly -- in the very change that
    banned reimplementing tested logic -- and would have passed with the
    forwarding deleted.

    `token` is the unsloth keyword; the config name is `hf_token` so it cannot
    collide with the trainer's own token handling.
    """
    kwargs = {}
    for key in ("trust_remote_code", "revision"):
        if config.get(key) is not None:
            kwargs[key] = config[key]
    if config.get("hf_token"):
        kwargs["token"] = config["hf_token"]
    # vLLM rollouts, which GRPO wants and never had.
    if flag(config.get("fast_inference"), default=False):
        kwargs["fast_inference"] = True
        for key in ("gpu_memory_utilization", "max_lora_rank"):
            if config.get(key) is not None:
                kwargs[key] = config[key]
    return kwargs


def is_scorer(config):
    """True for a method whose model scores answers instead of writing them."""
    spec = TRAINING_METHODS.get(str(config.get("method", "sft")).lower(), {})
    return bool(spec.get("scorer"))


def refuse_scorer_route(config, what):
    """A reward model has no generate and no GGUF: say so instead of failing inside."""
    if is_scorer(config):
        raise ValueError(
            f"{what} is not available for a reward model (method: reward): it scores "
            f"answers and cannot write text, so it has no chat, no GGUF and no Ollama "
            f"model. Use the saved folder with transformers' "
            f"AutoModelForSequenceClassification, or merged_save_dir for merged weights.")


# UnslothTrainingArguments fields read only by UnslothTrainer.create_optimizer
# (unsloth/trainer.py): LoRA+ (lora_B at learning_rate * ratio) and Q-GaLore.
UNSLOTH_OPTIMIZER_KEYS = ("loraplus_lr_ratio", "q_galore_config")


def unsloth_optimizer_options(config):
    """The LoRA+ / Q-GaLore keys set, refused for a method UnslothTrainer does not run."""
    found = {k: config[k] for k in UNSLOTH_OPTIMIZER_KEYS
             if config.get(k) is not None and config.get(k) is not False}
    method = str(config.get("method", "sft")).lower()
    if found and method not in ("sft", "cpt"):
        trainer = TRAINING_METHODS.get(method, {}).get("trainer", "its own trainer")
        raise ValueError(f"{', '.join(found)} need unsloth's UnslothTrainer, which runs "
                         f"method: sft and cpt only; method: {method} uses {trainer}. "
                         f"Remove the key or use method: sft.")
    if "loraplus_lr_ratio" in found and "q_galore_config" in found:
        # unsloth's UnslothTrainingArguments refuses the pair, but only after
        # the model is loaded; say so before any download.
        raise ValueError("loraplus_lr_ratio cannot be combined with q_galore_config: the "
                         "Q-GaLore optimizer would ignore it. Remove one of them.")
    return found


def run_training(trainer, resume=None):
    """``unsloth_train(trainer)`` where unsloth provides it, else ``trainer.train()``.

    unsloth_train is unsloth's gradient-accumulation fix: its own loop on
    transformers <= 4.45.2 (which takes no arguments), a plain train() after.
    So a resume always goes to train(), which honours the checkpoint.
    """
    try:
        from unsloth import unsloth_train
    except ImportError:  # MLX's unsloth and older releases have none
        unsloth_train = None
    if unsloth_train is None or resume:
        return trainer.train(resume_from_checkpoint=resume or None)
    return unsloth_train(trainer)


def _q_galore(value):
    """QGaloreConfig from `q_galore_config: true` or a mapping of its fields."""
    try:
        from unsloth import QGaloreConfig
    except ImportError as exc:
        raise ValueError("q_galore_config needs unsloth's QGaloreConfig (CUDA builds of "
                         "unsloth); this install has none. Remove q_galore_config.") from exc
    if value is True:
        return QGaloreConfig()
    if not isinstance(value, dict):
        raise ValueError("q_galore_config must be true or a mapping of QGaloreConfig fields "
                         "(rank, update_proj_gap, scale, ...).")
    return QGaloreConfig(**value)


def resolve_mask_setting(mask_setting, supports_mask, markers, flag, texts=None):
    """Turn the configured value into "should we mask at all".

    Extracted so a test can CALL it. Its test used to hold a copy of this
    expression, which meant reverting the real line to the pre-fix
    `supports_mask` alone changed nothing the suite could see -- the one defect
    that whole PR existed to fix was undetectable by its own test file.

    `auto` enables masking when EITHER route is usable; decide_masking then
    picks which. ``texts`` (a sample of the formatted corpus) turns `auto` off
    for plain text: with no assistant marker in any sample, marker masking
    would mask every label and leave nothing to train on.
    """
    if isinstance(mask_setting, str) and mask_setting.strip().lower() == "auto":
        if (not supports_mask and markers and texts is not None
                and not any(markers[-1] in str(t) for t in texts)):
            return False
        return supports_mask or bool(markers)
    return flag(mask_setting)


def decide_masking(use_mask, supports_mask, markers):
    """Which masking route to take: False, or the name of the mechanism.

    Separate from the trainer so the decision can be tested directly. A test
    that reads `train_model`'s source for the string "train_on_responses_only"
    passes even when the branch that calls it is disabled -- which is how this
    defect survived in the first place.
    """
    if not use_mask:
        return False
    if supports_mask:
        return "assistant_only_loss"
    if markers:
        return "train_on_responses_only"
    return None      # asked for, and neither route available


def resolve_response_markers(chat_template, model_name=""):
    """(instruction_part, response_part) for a template, or None if unknown.

    Falls back to the model name when no explicit chat_template is configured,
    because the model's own template is then in use. Returns None rather than
    guessing: masking on the wrong markers silently trains on nothing, which is
    worse than not masking at all.
    """
    for source, is_model in ((chat_template, False), (model_name, True)):
        if not source:
            continue
        key = str(source).strip().lower()
        if is_model:
            # Match the repo name, not the org. Every unsloth model is
            # "unsloth/<name>", and "unsloth" is itself a template key -- so
            # scanning the full id sent every one of them to the chatml markers,
            # including Gemma and Llama models whose real markers are different.
            key = key.rsplit("/", 1)[-1]
        if key in TEMPLATE_TO_MARKERS:
            return RESPONSE_MARKERS[TEMPLATE_TO_MARKERS[key]]
        for name in sorted(TEMPLATE_TO_MARKERS, key=len, reverse=True):
            # Longest-first so "llama-3.1" beats "llama". Hyphens and dots are
            # written both ways in the wild ("gemma-2" vs "gemma2").
            if name in key or name.replace("-", "") in key.replace("-", ""):
                return RESPONSE_MARKERS[TEMPLATE_TO_MARKERS[name]]
    return None


# GGUF / Ollama quantization methods supported by Unsloth's exporter. Validated up
# front so a typo (e.g. "q4km") fails fast with a clear message instead of after a
# long training run when the export step finally rejects it.
# Every quant unsloth's exporter accepts, not a hand-picked twelve.
#
# The old list rejected half of unsloth's own: q3_k_l, q4_k_s, q5_k_s,
# f32 and the aliases were all legal upstream and refused here before
# unsloth was ever asked. The IQ family was unreachable entirely, which
# is how a 30B model fits on a laptop.
#
# A literal, not an import: this validates a config long before the ML
# stack loads, and importing unsloth here would pull torch into
# `praisonai-train llm --dry-run`. A test asserts the two agree.
ALLOWED_QUANTS = frozenset({
    "bf16", "f16", "f32", "fast_quantized", "not_quantized", "q2_k",
    "q2_k_l", "q3_k_l", "q3_k_m", "q3_k_s", "q3_k_xs", "q4_0",
    "q4_1", "q4_k", "q4_k_m", "q4_k_s", "q5_0", "q5_1",
    "q5_k", "q5_k_m", "q5_k_s", "q6_k", "q8_0", "quantized",
})

# Importance-matrix quants. unsloth resolves the matrix itself,
# downloading it from unsloth/<base>-GGUF when none is supplied.
IMATRIX_QUANTS = frozenset({
    "iq1_m", "iq1_s", "iq2_m", "iq2_s", "iq2_xs", "iq2_xxs",
    "iq3_m", "iq3_s", "iq3_xxs", "iq4_nl", "iq4_xs",
})

VALID_QUANTIZATION_METHODS = ALLOWED_QUANTS | IMATRIX_QUANTS


def _lazy_import_training_deps():
    """Import heavy training dependencies only when needed."""
    # Check the floors first. They were pip metadata only, and pip is routinely
    # bypassed -- --no-deps, a hand-built conda env, setup_conda_env.sh pinning
    # its own torch. Without this the failure arrives as whatever traceback the
    # mismatched package happens to raise, several imports deep.
    from praisonai_train.preflight import check, describe
    problems = check()
    if problems:
        raise ImportError(
            "Training dependencies are missing or too old.\n" + describe(problems))

    try:
        # unsloth first: it patches transformers/peft/trl at import, and warns
        # ("Unsloth should be imported before [transformers, peft]") when they
        # were imported before it, with some patches then not applied.
        try:
            import unsloth  # noqa: F401
        except Exception as exc:
            # unsloth refuses to import without a usable GPU. When the cause
            # is a torch built for a newer CUDA than the driver, say so.
            from praisonai_train.preflight import torch_driver_problem
            problem = torch_driver_problem()
            if problem:
                raise RuntimeError(problem) from exc
            raise
        import torch
        from transformers import TextStreamer, TrainingArguments
        from unsloth import FastLanguageModel, is_bfloat16_supported
        try:
            from unsloth import FastModel
        except ImportError:      # very old unsloth: multimodal/MoE path unavailable
            FastModel = None
        from unsloth.chat_templates import standardize_sharegpt, get_chat_template
        from trl import SFTTrainer, SFTConfig
        try:
            from unsloth import UnslothTrainer, UnslothTrainingArguments
        except ImportError:      # older unsloth; cpt then reports what to upgrade
            UnslothTrainer = UnslothTrainingArguments = None
        # Imported lazily and individually: a TRL old enough to lack one of these
        # should still be able to run the others rather than failing at import.
        # The names come from TRAINING_METHODS, so a method added there needs
        # no import code. TRL 1.x keeps some (ORPO, CPO) only in
        # trl.experimental.<method>, so that is tried second.
        _pref = {}
        for _method, _spec in TRAINING_METHODS.items():
            if _method in ("sft", "cpt"):
                continue
            for _name in (_spec["trainer"], _spec["config"]):
                for _where in ("trl", f"trl.experimental.{_method}"):
                    try:
                        _pref[_name] = getattr(importlib.import_module(_where), _name)
                        break
                    except (ImportError, AttributeError):
                        continue
        from datasets import load_dataset, concatenate_datasets
        from psutil import virtual_memory
        # Make available in global scope for the rest of the module
        globals().update({
            'torch': torch,
            'TextStreamer': TextStreamer,
            'FastLanguageModel': FastLanguageModel,
            'FastModel': FastModel,
            'is_bfloat16_supported': is_bfloat16_supported,
            'SFTTrainer': SFTTrainer,
            'SFTConfig': SFTConfig,
            'UnslothTrainer': UnslothTrainer,
            'UnslothTrainingArguments': UnslothTrainingArguments,
            **_pref,
            'TrainingArguments': TrainingArguments,
            'load_dataset': load_dataset,
            'concatenate_datasets': concatenate_datasets,
            'virtual_memory': virtual_memory,
            'standardize_sharegpt': standardize_sharegpt,
            'get_chat_template': get_chat_template,
        })
    except ImportError as e:
        raise ImportError(
            f"Training dependencies not available. Install with: "
            f"pip install torch transformers unsloth datasets trl psutil. Error: {e}"
        ) from e

#####################################
# Row shapes -> one conversation
#####################################
# ShareGPT speaker names, as unsloth's standardize_sharegpt maps them.
_SHAREGPT_ROLES = {"system": "system", "human": "user", "user": "user",
                   "gpt": "assistant", "assistant": "assistant", "model": "assistant",
                   "bot": "assistant", "tool": "tool", "input": "user",
                   "output": "assistant"}


def alpaca_conversation(instruction, input_text, output):
    """The two-turn chat an Alpaca row (instruction / input / output) trains as."""
    input_text = input_text or ""
    user = (instruction or "") + (f"\nInput: {input_text}" if input_text.strip() != "" else "")
    return [{"role": "user", "content": user},
            {"role": "assistant", "content": output or ""}]


def _parsed_calls(calls):
    """Assistant tool_calls with JSON-string arguments turned into dicts (what templates expect)."""
    if not isinstance(calls, list):
        raise ValueError("Assistant tool_calls must contain an array of tool calls.")
    out = []
    for call in calls:
        fn = call.get("function", call) if isinstance(call, dict) else None
        if not isinstance(fn, dict):
            raise ValueError("Each assistant tool call must contain a function object.")
        arguments = fn.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError as exc:
                raise ValueError("Assistant tool call arguments must be a JSON object.") from exc
        if not isinstance(arguments, dict):
            raise ValueError("Assistant tool call arguments must be a JSON object.")
        parsed = {**fn, "arguments": arguments}
        out.append({**call, "function": parsed} if "function" in call else parsed)
    return out


def standard_turns(convo, *, for_training=False):
    """Standardize role and content, preserving tool fields for SFT."""
    turns = []
    for turn in convo or []:
        if not isinstance(turn, dict):
            continue
        if turn.get("role") is not None:
            role, content = turn["role"], turn.get("content")
        elif turn.get("from") is not None:
            role, content = turn["from"], turn.get("value")
            if not for_training:
                role = _SHAREGPT_ROLES.get(str(role).lower(), role)
        else:
            continue
        if for_training:
            role = _SHAREGPT_ROLES.get(str(role).strip().lower(), role)
        out = {"role": role, "content": content}
        if for_training:
            for key in ("tool_calls", "tool_call_id", "name"):
                if turn.get(key):
                    out[key] = _parsed_calls(turn[key]) if key == "tool_calls" else turn[key]
            if out.get("tool_calls") and out["content"] is None:
                out["content"] = ""
        turns.append(out)
    return turns


def _native_chat_schema(dataset):
    """Recognize standard chat fields using the schema for every row."""
    features = getattr(dataset, "features", None) or {}
    conversation = features.get("conversations")
    fields = getattr(conversation, "feature", conversation)
    if isinstance(fields, list) and len(fields) == 1:
        fields = fields[0]
    return isinstance(fields, dict) and (
        {"role", "content"} <= fields.keys() or {"from", "value"} <= fields.keys()
    )


def _tools_list(value):
    """A row's `tools` schema (a list, or a JSON string of one), else None."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise ValueError("The tools column must contain a JSON array of tool objects.") from exc
    if value is not None and (
        not isinstance(value, list) or any(not isinstance(tool, dict) for tool in value)
    ):
        raise ValueError("The tools column must contain an array of tool objects.")
    return value or None


def row_conversation(row):
    """One dataset row as the chat the trainer formats it into.

    Chat rows (``messages`` / ``conversations``, OpenAI or ShareGPT keys),
    Alpaca rows (``instruction`` / ``input`` / ``output``) and prompt/response
    rows (``prompt`` + ``response`` or ``completion``; the prompt may itself
    be a list of turns). Returns [] for a row of no known shape.
    """
    for key in ("messages", "conversations"):
        if isinstance(row.get(key), list):
            return standard_turns(row[key])
    if "instruction" in row:
        return alpaca_conversation(row.get("instruction"), row.get("input"), row.get("output"))
    if "prompt" in row:
        answer = row.get("response", row.get("completion"))
        prompt = row["prompt"]
        turns = standard_turns(prompt) if isinstance(prompt, list) \
            else [{"role": "user", "content": prompt}]
        if isinstance(answer, list):
            return turns + standard_turns(answer)
        if answer is not None:
            turns.append({"role": "assistant", "content": answer})
        return turns
    return []


#####################################
# Step 1: Formatting Raw Conversations
#####################################
def formatting_prompts_func(examples, tokenizer, template_kwargs=None, *, normalize_chat=False):
    """
    Converts each example's conversation into a single plain-text prompt.
    If the example has a "conversations" field, process it as ShareGPT-style.
    Otherwise, assume Alpaca-style data with "instruction", "input", and "output" fields.
    """
    # Per-batch prints fire on every mapped batch and drown the log; gate them behind
    # PRAISON_DEBUG so normal runs stay readable (the run summary still prints).
    # Parse as a boolean so PRAISON_DEBUG=0/false/no disable it (not just "unset").
    _dbg = os.environ.get("PRAISON_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
    if _dbg:
        _debug("DEBUG: formatting_prompts_func() received batch with keys:", list(examples.keys()))
    texts = []
    # A corpus that is already plain text needs no formatting at all.
    #
    # Without this branch a `text`-only dataset fell through to the Alpaca
    # path, where examples.get("instruction", []) returns [], every row
    # formatted to "", and the run died with "All examples formatted to empty
    # text -- check dataset schema / chat_template". That message blames the
    # dataset for a shape this function simply did not handle, and it made
    # continued pretraining and domain adaptation impossible.
    if "conversations" not in examples and "instruction" not in examples \
            and "text" in examples:
        if _dbg:
            _debug("DEBUG: raw-text corpus; passing rows through unchanged.")
        return {"text": [t if isinstance(t, str) else "" for t in examples["text"]]}

    # Check if the example has a "conversations" field.
    if "conversations" in examples:
        convos = examples["conversations"]
        tools_column = examples.get("tools")
        for i, convo in enumerate(convos):
            kwargs = template_kwargs or {}
            if normalize_chat or tools_column is not None:
                convo = standard_turns(convo, for_training=True)
            if tools_column is not None:
                tools = _tools_list(tools_column[i])
                if tools:
                    kwargs = {**kwargs, "tools": tools}
            try:
                formatted = tokenizer.apply_chat_template(
                    convo,
                    tokenize=False,  # Return a plain string
                    add_generation_prompt=False,
                    **kwargs,
                )
            except Exception as e:
                print(f"ERROR in apply_chat_template (conversations): {e}")
                formatted = ""
            # Flatten list if necessary
            if isinstance(formatted, list):
                formatted = formatted[0] if len(formatted) == 1 else "\n".join(formatted)
            texts.append(formatted)
    else:
        # Assume Alpaca format: use "instruction", "input", and "output" keys.
        instructions = examples.get("instruction", [])
        inputs_list = examples.get("input", [])
        outputs_list = examples.get("output", [])
        # If any field is missing, replace with empty string.
        for ins, inp, out in zip(instructions, inputs_list, outputs_list):
            # Create a conversation-like structure.
            convo = alpaca_conversation(ins, inp, out)
            try:
                formatted = tokenizer.apply_chat_template(
                    convo,
                    tokenize=False,
                    add_generation_prompt=False,
                    **(template_kwargs or {}),
                )
            except Exception as e:
                print(f"ERROR in apply_chat_template (alpaca): {e}")
                formatted = ""
            if isinstance(formatted, list):
                formatted = formatted[0] if len(formatted) == 1 else "\n".join(formatted)
            texts.append(formatted)
    if texts and _dbg:
        _debug("DEBUG: Raw texts sample (first 200 chars):", texts[0][:200])
    return {"text": texts}

#####################################
# Step 2: Tokenizing the Prompts
#####################################
def tokenize_function(examples, hf_tokenizer, max_length):
    """
    Tokenizes a batch of text prompts with padding and truncation enabled.

    Kept as a public helper (re-exported by ``praisonai.train``) even though the
    training path no longer calls it (modern TRL tokenizes internally).
    """
    flat_texts = []
    for t in examples["text"]:
        if isinstance(t, list):
            t = t[0] if len(t) == 1 else " ".join(t)
        flat_texts.append(t)
    tokenized = hf_tokenizer(
        flat_texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {key: value.tolist() for key, value in tokenized.items()}

def method_trainer_kwargs(spec, config):
    """Trainer arguments a method needs besides model, data and args."""
    extra = {}
    if spec["needs_ref_model"]:
        # None means "use the frozen base weights". With a PEFT adapter that
        # is exactly right, and it avoids a second full model in VRAM.
        extra["ref_model"] = None
    if spec.get("needs_teacher"):
        # A model id/path: DistillationTrainer loads it with
        # teacher_model_init_kwargs (settable through training_arguments).
        extra["teacher_model"] = str(config["teacher_model"])
    return extra


#####################################
# Main Training Class
#####################################
class TrainModel:
    def __init__(self, config_path="config.yaml"):
        # Under DDP the flag that routes Unsloth through its non-reentrant
        # (DDP-safe) checkpointing path must be set BEFORE `unsloth` is imported —
        # the legacy path is selected at import/load time, so setting it later
        # (after from_pretrained) leaves a torchrun launch on the reentrant path
        # and it still crashes in backward with "parameter marked as ready twice".
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            os.environ.setdefault("UNSLOTH_USE_NEW_MODEL", "1")
        os.environ.update(config_env(config_path))
        _lazy_import_training_deps()
        self.load_config(config_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.hf_tokenizer = None   # The underlying HF tokenizer
        self.chat_tokenizer = None # Chat wrapper for formatting
        self.processor = None      # Multimodal checkpoints: the processor wrapping it

    @classmethod
    def for_export(cls, config):
        """Build a trainer for EXPORT ONLY (push an already-trained model) from a
        config dict, skipping the training-only validation (no dataset required).

        Used by the standalone `export` command so a non-developer can publish a
        model that was trained earlier without re-running training. The caller loads
        the model via load_model() and assigns self.model / self.hf_tokenizer.
        """
        obj = cls.__new__(cls)
        _lazy_import_training_deps()
        obj.config = dict(config or {})
        if "model" in obj.config and "model_name" not in obj.config:
            obj.config["model_name"] = obj.config["model"]
        # Validate quantization up front here too — for_export skips the full
        # training validate_config, so an invalid --quant would otherwise only
        # fail deep inside Unsloth / `ollama create`.
        q = obj.config.get("quantization_method")
        # Configs written against older templates carry the single-element
        # list form. Accepting it costs one line and avoids failing a run for a
        # shape the project itself shipped. Normalize back into config so the
        # GGUF exporter (which re-reads self.config) receives the method string,
        # not the list.
        if isinstance(q, (list, tuple)) and len(q) == 1:
            q = q[0]
            obj.config["quantization_method"] = q
        obj._check_quantization(q)
        obj.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        obj.model = None
        obj.hf_tokenizer = None
        obj.chat_tokenizer = None
        obj.processor = None
        return obj

    def load_config(self, path):
        with open(path, "r") as file:
            self.config = yaml.safe_load(file) or {}
        # `model` is an accepted alias for `model_name` (matches the --model CLI flag).
        if "model" in self.config and "model_name" not in self.config:
            self.config["model_name"] = self.config["model"]
        self.validate_config()
        _debug("DEBUG: Loaded config:", redact_config(self.config))

    # Known config keys — anything else is flagged so typos/unsupported keys are not
    # silently ignored (important for people and agents writing configs by hand).
    KNOWN_KEYS = frozenset({
        "allow_personal_info", "model_card", "preview_tokens",
        "model", "model_name", "model_parameters", "max_seq_length", "load_in_4bit",
        "chat_template", "lora_r", "lora_alpha", "lora_dropout", "lora_bias",
        "lora_target_modules", "use_gradient_checkpointing", "use_rslora", "loftq_config",
        "random_state", "dataset", "dataset_text_field", "dataset_num_proc", "packing",
        "per_device_train_batch_size", "gradient_accumulation_steps", "warmup_steps",
        "max_steps", "num_train_epochs", "learning_rate", "fp16", "bf16", "logging_steps",
        "optim", "weight_decay", "lr_scheduler_type", "seed", "output_dir",
        "assistant_only_loss", "train_on_responses_only", "save_steps",
        "train", "huggingface_save", "huggingface_save_gguf", "ollama_save",
        "ollama_push",
        "method", "beta", "max_prompt_length", "desirable_weight", "undesirable_weight",
        "reward_funcs", "num_generations", "max_completion_length", *RL_KEYS,
        "embedding_learning_rate", *UNSLOTH_OPTIMIZER_KEYS,
        "hf_private", "save_method", "commit_message", "tags",
        # Model access: a gated repo (Llama, Gemma) needs a token, a
        # custom-code model needs trust_remote_code, and a multi-day run needs
        # a pinned revision to be reproducible. All three were unreachable.
        "hf_token", "trust_remote_code", "revision",
        # vLLM rollouts. GRPO always ran the slow HF-generate path because
        # fast_inference was never passed (unsloth/models/loader.py:429).
        "fast_inference", "gpu_memory_utilization", "max_lora_rank",
        # method: distill -- the teacher the student learns from.
        "teacher_model",
        # Multi-GPU launch (read by launch.py): torchrun ranks, unsloth FSDP2.
        "num_gpus", "fsdp2",
        # PEFT selectors. The target-module list was hardcoded to seven names,
        # so last-N-layer tuning and MoE expert adapters were impossible.
        "finetune_last_n_layers", "layers_to_transform", "layers_pattern",
        "target_parameters", "init_lora_weights",
        # Offline merged export; merged weights could only be PUSHED before.
        "merged_save_dir", "imatrix_file", "torchao_save_dir",
        # GGUF export: route (unsloth's BF16 intermediate vs llama.cpp direct),
        # the direct route's intermediate type, and the resource preflight.
        "gguf_route", "gguf_intermediate", "gguf_merged_dir", "keep_merged",
        "model_size_gb", "export_check_memory",
        # LoRA on a GGUF base (unsloth gguf_file / gguf_packed) and the adapter
        # exported as a GGUF LoRA (save_pretrained_gguf save_method="lora").
        "gguf_file", "gguf_packed", "gguf_lora",
        "hf_model_name", "ollama_model", "quantization_method", "remove_unused_columns",
        # compute backend: auto | cuda | mlx | cpu (train/backend.py)
        "backend",
        # quantization / precision
        "dtype", "load_in_8bit", "full_finetuning",
        # advanced LoRA
        "modules_to_save", "rank_pattern", "alpha_pattern", "use_dora",
        # checkpointing / resume
        "save_strategy", "save_total_limit", "save_safetensors",
        "resume_from_checkpoint", "final_model_dir",
        # evaluation / best-checkpoint / early stopping
        "val_split_ratio", "eval_strategy", "eval_steps", "per_device_eval_batch_size",
        "load_best_model_at_end", "metric_for_best_model", "greater_is_better",
        "early_stopping_patience", "early_stopping_threshold",
        # extra training knobs
        "max_grad_norm", "warmup_ratio", "lr_scheduler_kwargs", "adam_beta1",
        "adam_beta2", "adam_epsilon", "group_by_length", "neftune_noise_alpha",
        "dataloader_num_workers", "logging_first_step", "data_seed",
        "ddp_find_unused_parameters", "push_to_hub", "hub_model_id", "hub_strategy",
        "report_to", "run_name", "training_arguments",
        # MTP (Multi-Token Prediction) fast-inference drafter
        "mtp_draft", "mtp_draft_repo", "mtp_draft_file", "spec_draft_n_max",
        # Multimodal / MoE checkpoints (Qwen3.5, Qwen4, Gemma 4): which unsloth
        # loader to use, which parts get LoRA, and chat-template switches such
        # as thinking off -- passed to every apply_chat_template call.
        "loader", *FINETUNE_SELECTORS,
        "chat_template_kwargs", "enable_thinking", "reasoning_effort", "response_markers",
        "env", "vllm_standby",
        "model_kwargs", "peft_kwargs", "load_in_16bit", "load_in_fp8", *LOADER_OPTIONS,
        *LOADER_KWARGS_ONLY,
    })

    @staticmethod
    def resolve_method(config):
        """Normalise and check `method`, returning it. Kept separate from
        `validate_config` so it can be exercised without a CUDA import."""
        method = str(config.get("method", "sft")).lower()
        if method not in TRAINING_METHODS:
            raise ValueError(
                f"method '{method}' is not supported. Choose one of: "
                + ", ".join(f"{k} ({v['summary']})" for k, v in TRAINING_METHODS.items()))
        if TRAINING_METHODS[method].get("unavailable"):
            raise ValueError(TRAINING_METHODS[method]["unavailable"])
        if TRAINING_METHODS[method].get("needs_teacher") and not config.get("teacher_model"):
            raise ValueError(f"method '{method}' needs teacher_model: the model id or path of "
                             "the teacher (same tokenizer as the student).")
        config["method"] = method
        return method

    @staticmethod
    def _check_cuda_arch():
        """Refuse a PyTorch build with no kernels for this GPU (cu126 on Blackwell)."""
        cuda = torch.cuda
        if not (hasattr(cuda, "get_device_capability") and hasattr(cuda, "get_arch_list")):
            return
        if not cuda.is_available():  # backend: cuda forced on a host without it
            raise ValueError("backend: cuda was set, but this PyTorch "
                             f"({getattr(torch, '__version__', 'installed')}) has no CUDA GPU "
                             "to use. Install a CUDA build of torch, or remove backend: cuda.")
        from praisonai_train.preflight import cuda_arch_problem
        problem = cuda_arch_problem(cuda.get_device_capability(), cuda.get_arch_list(),
                                    getattr(torch, "__version__", None))
        if problem:
            raise ValueError(problem)

    def _check_quantization(self, q):
        """quantization_method for this config: a LoRA GGUF type with
        gguf_lora: true, else a merged-model GGUF type."""
        if self._flag(self.config.get("gguf_lora")):
            from .. import _export_preflight as pre
            pre.lora_gguf_outtype(q, self.config.get("gguf_route"))
        elif q is not None and str(q).lower() not in VALID_QUANTIZATION_METHODS:
            raise ValueError(
                f"quantization_method '{q}' is not valid. Choose one of: "
                f"{', '.join(sorted(VALID_QUANTIZATION_METHODS))}."
            )

    def validate_config(self):
        self.resolve_method(self.config)
        unsloth_optimizer_options(self.config)
        rl_options(self.config)
        unsloth_env(self.config)
        qat_options(self.config)

        # A warning, not a refusal: unsloth loads plenty of models it does not
        # map (loader.py falls through to a generic path), so refusing would
        # block working configurations. But "I typed it wrong" should not cost
        # a download to discover.
        name = self.config.get("model_name")
        if name:
            from praisonai_train.models import describe_unknown, is_known
            if not is_known(name):
                print(f"NOTE: {describe_unknown(name)}")

        required = ["model_name", "max_seq_length", "dataset"]
        missing = [k for k in required if not self.config.get(k)]
        if missing:
            raise ValueError(
                f"Config is missing required keys: {missing}. Minimal example:\n"
                f"  model_name: unsloth/gemma-2-2b-it-bnb-4bit\n"
                f"  max_seq_length: 2048\n"
                f"  dataset:\n    - name: yahma/alpaca-cleaned"
            )
        # Fail fast (before training) when a publish target is requested but its
        # destination name is missing, instead of silently skipping the upload the
        # user asked for after a long run.
        if self._flag(self.config.get("huggingface_save")) or self._flag(
            self.config.get("huggingface_save_gguf")
        ):
            if not self.config.get("hf_model_name"):
                raise ValueError(
                    "hf_model_name is required when huggingface_save or "
                    "huggingface_save_gguf is enabled."
                )
        if self._flag(self.config.get("ollama_save")) and not self.config.get("ollama_model"):
            raise ValueError("ollama_model is required when ollama_save is enabled.")
        for target in ("huggingface_save_gguf", "ollama_save"):
            if self._flag(self.config.get(target)):
                refuse_scorer_route(self.config, target)

        # --- Preflight: fail FAST with friendly messages BEFORE any model/GPU load,
        # so a non-developer gets a clear, actionable error in seconds instead of a
        # traceback after minutes of downloads. ---

        # GPU: fine-tuning cannot run on CPU. Catch it before Unsloth tries.
        # Only enforced when training is enabled — publish/export-only runs
        # (train: false) are valid on CPU.
        from praisonai_train.train import backend
        self.backend = backend.resolve(self.config, cuda=torch.cuda.is_available)
        if self._flag(self.config.get("train"), default=True) and self.backend == "cpu":
            hint = (f" On this Mac: {backend.MLX_INSTALL_HINT}." if backend.apple_silicon()
                    else " On a rented box check the driver.")
            raise ValueError("No GPU detected: fine-tuning needs an NVIDIA GPU or an "
                             "Apple Silicon Mac (MLX)." + hint)
        method = self.config["method"]
        if self.backend == "mlx" and TRAINING_METHODS[method].get("mlx") is False:
            on_mlx = ", ".join(m for m, s in TRAINING_METHODS.items()
                               if s.get("mlx") is not False and not s.get("unavailable"))
            raise ValueError(f"method: {method} does not run on Apple Silicon (MLX) yet; "
                             f"there use one of {on_mlx}, or train {method} on an NVIDIA GPU.")
        if self._flag(self.config.get("train"), default=True) and self.backend == "cuda":
            self._check_cuda_arch()
        gguf_load_kwargs(self.config, self._flag, backend=self.backend)
        gguf_lora_problems(self.config, self._flag)
        # Shape checks for the multimodal/MoE keys, before any download.
        choose_loader(self.config)
        chat_template_kwargs(self.config)
        # Triton compiles a C helper at the first kernel; without Python.h or a
        # compiler the run dies there, after the model download.
        if self._flag(self.config.get("train"), default=True):
            from praisonai_train.preflight import build_tool_problems, environment_problems
            model_kwargs = self.config.get("model_kwargs")
            model_kwargs = model_kwargs if isinstance(model_kwargs, dict) else {}
            cache_problems = environment_problems(
                name,
                revision=model_kwargs.get("revision", self.config.get("revision")),
                cache_dir=model_kwargs.get("cache_dir", self.config.get("cache_dir")),
            )
            for problem in build_tool_problems() + cache_problems:
                print(f"WARNING: {problem}")

        # Hugging Face token: required to publish. Checked up front so a long run
        # doesn't finish only to fail at the upload step. A cached login via
        # `hf auth login` is also accepted (downstream Hub calls use it),
        # so only fail when NEITHER an env token NOR a cached token is present.
        publishing = (
            self._flag(self.config.get("huggingface_save"))
            or self._flag(self.config.get("huggingface_save_gguf"))
            or self._flag(self.config.get("push_to_hub"))
        )
        if publishing and not self._has_hf_credentials():
            raise ValueError(
                "Publishing to Hugging Face is enabled but no credentials were found. "
                "Run `hf auth login` or `export HF_TOKEN=hf_...`. To train "
                "without publishing, set huggingface_save: false."
            )
        from praisonai_train import _privacy
        if self._flag(self.config.get("push_to_hub")) and not _privacy.allowed(self.config):
            raise ValueError(
                "push_to_hub uploads every checkpoint during training (training_args.bin, local "
                "paths) without the personal-info check. Set huggingface_save: true with "
                "hf_model_name for a checked push of the final model, or allow_personal_info: true.")

        # Disk: model downloads + checkpoints + merged export need headroom. A 10GB
        # floor catches the common "no space left on device" mid-run failure early.
        try:
            free_gb = shutil.disk_usage(self.config.get("output_dir") or ".").free / 2 ** 30
        except OSError:
            free_gb = None
        if free_gb is not None and free_gb < 10:
            raise ValueError(
                f"Low disk: only {free_gb:.1f} GB free on the training disk "
                f"(need ~10 GB minimum). Free up space or set output_dir to a "
                f"larger disk."
            )

        # Quantization method: only relevant when a GGUF/Ollama export is requested.
        if self._flag(self.config.get("huggingface_save_gguf")) or self._flag(
            self.config.get("ollama_save")
        ):
            q = self.config.get("quantization_method")
            # Configs written against older templates carry the single-element
            # list form. Accepting it costs one line and avoids failing a run
            # for a shape the project itself shipped. Normalize back into config
            # so the GGUF exporter (which re-reads self.config) receives the
            # method string, not the list.
            if isinstance(q, (list, tuple)) and len(q) == 1:
                q = q[0]
                self.config["quantization_method"] = q
            self._check_quantization(q)

        # --- Unknown keys: collect ALL, suggest the closest known key, print once. ---
        unknown = [k for k in self.config if k not in self.KNOWN_KEYS]
        if unknown:
            lines = ["WARNING: unrecognized config key(s) — these will be ignored:"]
            for key in unknown:
                match = difflib.get_close_matches(str(key), self.KNOWN_KEYS, n=1)
                suggestion = f"  (did you mean '{match[0]}'?)" if match else ""
                lines.append(f"  - {key}{suggestion}")
            print("\n".join(lines))

    @staticmethod
    def _require_columns(dataset, columns, method):
        """Fail before the run starts, naming the columns that are missing.

        TRL's own error for a wrongly-shaped preference dataset surfaces deep in
        the collator -- minutes in, after the model is loaded and quantised, and
        worded in terms of tensors rather than the file the user pointed at.
        """
        if not columns:
            return
        have = set(getattr(dataset, "column_names", None) or [])
        missing = [c for c in columns if c not in have]
        if missing:
            raise ValueError(
                f"method '{method}' needs the column(s) {missing} and the dataset has "
                f"{sorted(have) or 'none'}. A {method} dataset needs "
                f"{list(columns)} per row.")

    @staticmethod
    def _flag(value, default=False):
        """Coerce a config flag to bool. Accepts real YAML booleans and the string
        forms ('true'/'false') that older configs use, so `train: true` and
        `train: "true"` both work instead of crashing on `.lower()`."""
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("true", "1", "yes", "on")

    @staticmethod
    def _has_hf_credentials():
        """True if a Hugging Face token is available via env OR a cached
        `hf auth login`. The Hub client accepts a cached token when
        ``token=None``, so preflight must not reject a valid cached login."""
        if os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"):
            return True
        with contextlib.suppress(Exception):
            from huggingface_hub import get_token
            if get_token():
                return True
        return False

    def _response_markers_for_run(self):
        """Turn markers for train_on_responses_only, most specific first:
        `response_markers: [user_opener, assistant_opener]` in the config, then
        the markers read off the tokenizer's actual template (any family, no
        table), then the name table as a last resort."""
        given = self.config.get("response_markers")
        if given:
            if not (isinstance(given, (list, tuple)) and len(given) == 2
                    and all(isinstance(m, str) and m for m in given)):
                raise ValueError("response_markers must be two non-empty strings: "
                                 "[user turn opener, assistant turn opener].")
            return tuple(given)
        tok = getattr(self, "hf_tokenizer", None)
        if tok is not None and has_usable_template(tok):
            derived = derive_response_markers(tok, chat_template_kwargs(self.config))
            if derived:
                return derived
        tpl = self.config.get("chat_template")
        return resolve_response_markers(
            None if wants_own_template(tpl) else tpl, self.config.get("model_name", ""))

    def _supports_assistant_mask(self, dataset_columns=("text",)):
        """True iff assistant-only loss will actually produce a usable mask for this
        tokenizer (mirrors TRL's runtime check), so we can auto-enable it without
        risking TRL's "no assistant tokens" RuntimeError on templates that lack the
        `{% generation %}` markers (most stock templates do)."""
        # TRL applies assistant_only_loss only to a CONVERSATIONAL dataset and
        # raises "the dataset is not conversational" otherwise (TRL 1.15
        # sft_trainer.py). The SFT path here hands TRL the flattened `text`
        # column, so the route is unusable and marker masking must take over.
        if not ({"messages", "conversations", "prompt"} & set(dataset_columns or ())):
            return False
        tok = self.hf_tokenizer
        template = getattr(tok, "chat_template", None)
        # Without a {% generation %} block transformers can only warn and return
        # an all-zero mask; skip the probe instead of printing that warning.
        if not template or "{% generation" not in str(template).replace("{%-", "{%"):
            return False
        dummy = [{"role": "user", "content": "ping"},
                 {"role": "assistant", "content": "pong"}]
        try:
            out = tok.apply_chat_template(
                dummy, tokenize=True, return_dict=True,
                return_assistant_tokens_mask=True, add_generation_prompt=False,
                **chat_template_kwargs(self.config),
            )
        except Exception:
            return False
        mask = out.get("assistant_masks")
        if not mask:
            return False
        if isinstance(mask[0], (list, tuple)):
            return any(1 in row for row in mask)
        return 1 in mask

    def print_system_info(self):
        _debug("DEBUG: PyTorch version:", torch.__version__)
        _debug("DEBUG: CUDA version:", torch.version.cuda)
        if torch.cuda.is_available():
            _debug("DEBUG: CUDA Device Capability:", torch.cuda.get_device_capability())
        else:
            _debug("DEBUG: CUDA is not available")
        _debug("DEBUG: Python Version:", sys.version)
        _debug("DEBUG: Python Path:", sys.executable)

    def check_gpu(self):
        # Guard the CUDA query: get_device_properties(0) raises a raw error on a
        # CPU-only box. validate_config already fails fast for training, but this
        # keeps other entry points (e.g. export) from crashing here.
        if not torch.cuda.is_available():
            print("NOTE: No CUDA GPU available.")
            return
        gpu_stats = torch.cuda.get_device_properties(0)
        _debug(f"DEBUG: GPU = {gpu_stats.name}. Max memory = {round(gpu_stats.total_memory/(1024**3),3)} GB.")

    def check_ram(self):
        ram_gb = virtual_memory().total / 1e9
        _debug(f"DEBUG: Your runtime has {ram_gb:.1f} gigabytes of available RAM")
        if ram_gb < 20:
            _debug("DEBUG: Not using a high-RAM runtime")
        else:
            _debug("DEBUG: You are using a high-RAM runtime!")

    def _model_config_dict(self):
        """Raw config.json of the base model (cached); None when unreadable."""
        if not hasattr(self, "_model_cfg_cache"):
            self._model_cfg_cache = load_model_config_dict(
                self.config["model_name"], **model_access_kwargs(self.config, self._flag))
        return self._model_cfg_cache

    def _resolve_loader(self):
        """unsloth FastModel for multimodal/MoE checkpoints, else FastLanguageModel.

        Also the model preflight: a model_type the installed transformers does
        not register fails here, in seconds, naming the version to install.
        """
        # An export of a reward model may name only final_model_dir.
        model_cfg = self._model_config_dict() if self.config.get("model_name") else None
        try:
            from transformers import CONFIG_MAPPING
            problem = unsupported_model_type(model_cfg, CONFIG_MAPPING)
        except ImportError:
            problem = None
        if problem:
            raise ValueError(problem)
        fast_model = globals().get("FastModel")
        if is_scorer(self.config):
            # auto_model / num_labels are FastModel.from_pretrained parameters.
            if fast_model is None:
                raise ValueError("method: reward needs unsloth's FastModel, which the installed "
                                 "unsloth does not provide. Upgrade: pip install -U unsloth unsloth_zoo")
            return fast_model
        if model_cfg is None and str(self.config.get("loader") or "auto").lower() == "auto":
            print(f"NOTE: could not read config.json for '{self.config['model_name']}' "
                  f"(offline, gated or a local folder without it); loading with "
                  f"FastLanguageModel. Set loader: model for a multimodal checkpoint.")
        choice = choose_loader(self.config, model_cfg)
        self._is_moe = is_moe_config(model_cfg)
        if choice == "model":
            if fast_model is None:
                raise ValueError(
                    "This model needs unsloth's FastModel, which the installed unsloth "
                    "does not provide. Upgrade: pip install -U unsloth unsloth_zoo")
            print(f"NOTE: loading '{self.config['model_name']}' with unsloth FastModel "
                  f"(multimodal/MoE checkpoint or finetune_* selectors set).")
            return fast_model
        return globals().get("FastLanguageModel")

    def _load_kwargs(self, model_name, max_seq_length):
        """from_pretrained kwargs shared by training and reloading, so a model
        is reloaded with the precision it was trained under."""
        extra = self.config.get("model_kwargs") or {}
        if isinstance(extra, dict) and "model_name" in extra:
            # The reload identity: from model_kwargs it would also replace
            # final_model_dir on export/infer and reload the base, not the adapter.
            raise ValueError("Set model_name at the top level of the config, "
                             "not inside model_kwargs.")
        # Precision switches count from either place, so `model_kwargs:
        # {load_in_8bit: true}` alone turns the 4-bit default off.
        view = dict(self.config)
        if isinstance(extra, dict):
            view.update({k: v for k, v in extra.items()
                         if k == "load_in_4bit" or k in OTHER_PRECISIONS
                         or k in NEEDS_16BIT_BASE})
        dtype_cfg = self.config.get("dtype")  # None | "float16" | "bfloat16"
        load_kwargs = dict(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=getattr(torch, dtype_cfg) if isinstance(dtype_cfg, str) else None,
            load_in_4bit=default_load_in_4bit(view, self._flag),
        )
        for key in OTHER_PRECISIONS:
            if view.get(key) is not None:
                load_kwargs[key] = precision_value(key, view[key], self._flag)
        for key in LOADER_KWARGS_ONLY:
            if view.get(key) is not None:
                load_kwargs[key] = view[key]
        load_kwargs.update(model_access_kwargs(self.config, self._flag))
        if is_scorer(self.config):
            # One score per answer: TRL's RewardTrainer reads logits.squeeze(-1).
            from transformers import AutoModelForSequenceClassification
            load_kwargs.update(auto_model=AutoModelForSequenceClassification, num_labels=1)
        self._check_one_precision(load_kwargs)
        return load_kwargs

    @staticmethod
    def _check_one_precision(load_kwargs):
        chosen = [k for k in ("load_in_4bit", "load_in_8bit", "load_in_16bit", "load_in_fp8")
                  if load_kwargs.get(k)]
        if len(chosen) > 1:
            raise ValueError(f"Set only one of {' / '.join(chosen)}, not several.")

    def prepare_model(self):
        _debug("DEBUG: Preparing model and tokenizer...")
        # --- Multi-GPU / DDP detection (torchrun sets LOCAL_RANK/WORLD_SIZE) ---
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", 0)))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        self._distributed = world_size > 1
        # --- Quantization / precision flexibility ---
        load_kwargs = self._load_kwargs(self.config["model_name"], self.config["max_seq_length"])
        if self._distributed:
            # Under DDP each rank loads the FULL model on its own GPU. Do NOT use
            # "auto"/"balanced" (that is single-process model-parallel and conflicts).
            load_kwargs["device_map"] = {"": local_rank}
            _debug(f"DEBUG: DDP rank {local_rank}/{world_size} -> device_map {{'':{local_rank}}}")
        loader_cls = self._resolve_loader()
        moe_four_bit(self.config, load_kwargs, getattr(self, "_is_moe", False))
        # The base load only: a saved adapter records its GGUF and unsloth reloads from that.
        load_kwargs.update(gguf_load_kwargs(self.config, self._flag))
        load_kwargs.update(passthrough_kwargs(
            self.config, loader_cls.from_pretrained, "model_kwargs", load_kwargs))
        self._check_one_precision(load_kwargs)
        qat_peft = {}
        route_qat(self.config, load_kwargs, qat_peft)  # LoRA QAT goes to get_peft_model
        self._qat_scheme = qat_peft.get("qat_scheme")
        if load_kwargs.get("gguf_file"):
            from praisonai_train.preflight import GGUF_MIN_VERSION, check, describe
            problems = check({"gguf": GGUF_MIN_VERSION})
            if problems:
                raise ImportError("Loading gguf_file requires gguf.\n" + describe(problems))
        self.model, original_tokenizer = loader_cls.from_pretrained(**load_kwargs)
        _debug("DEBUG: Model and original tokenizer loaded.")
        # FastModel returns a processor for multimodal checkpoints. Padding,
        # templating and masking need the tokenizer inside it; the processor is
        # kept so the saved folder still loads as the same kind of model.
        self.processor = original_tokenizer if unwrap_tokenizer(original_tokenizer) \
            is not original_tokenizer else None
        original_tokenizer = unwrap_tokenizer(original_tokenizer)
        if original_tokenizer.pad_token is None:
            original_tokenizer.pad_token = original_tokenizer.eos_token
        original_tokenizer.model_max_length = self.config["max_seq_length"]
        # Only override the tokenizer's built-in chat template when the config asks
        # for a specific one. Forcing "llama-3.1" onto every model corrupted the
        # prompt formatting for Gemma / Qwen / any non-Llama model. `own` (or
        # unset) trains on the model's own template, the one it is served with.
        chat_template = self.config.get("chat_template")
        if not wants_own_template(chat_template):
            self.chat_tokenizer = get_chat_template(original_tokenizer, chat_template=chat_template)
            self._template_switched = True
        else:
            self.chat_tokenizer = original_tokenizer
            self._template_switched = False
        # Fail fast if we have no usable chat template. Without one,
        # apply_chat_template() errors are swallowed downstream and silently
        # produce empty training text, which corrupts the run rather than
        # reporting the real cause. A remote-code tokenizer that renders chats
        # itself (Qwen4's reference tokenizer) counts as having one.
        # Continued pretraining reads raw text and never renders a chat, so a
        # base model without a template is exactly what it is for.
        if self.config.get("method", "sft") != "cpt" \
                and not has_usable_template(self.chat_tokenizer):
            raise ValueError(
                "Tokenizer for model '{}' has no chat template and none was "
                "provided via config 'chat_template'. Set 'chat_template' to one of "
                "unsloth's names (e.g. 'gemma-3', 'qwen3-instruct', 'llama-3.1'), or "
                "use a tokenizer that ships one.".format(self.config["model_name"])
            )
        self.hf_tokenizer = self.chat_tokenizer
        _debug("DEBUG: Chat tokenizer ready; HF tokenizer saved.")
        # NOTE: UNSLOTH_USE_NEW_MODEL is set in __init__ BEFORE unsloth is imported
        # (the DDP-safe non-reentrant checkpointing path is chosen at import/load
        # time). We re-assert it here as a harmless safety net.
        if self._distributed:
            os.environ.setdefault("UNSLOTH_USE_NEW_MODEL", "1")
        # --- Full fine-tuning: train the base weights directly, skip LoRA ---
        if self._flag(self.config.get("full_finetuning"), default=False):
            _debug("DEBUG: full_finetuning enabled — training base model, skipping LoRA adapters.")
            return
        selectors = {k: self._flag(self.config[k]) for k in FINETUNE_SELECTORS
                     if self.config.get(k) is not None}
        fast_model = globals().get("FastModel")
        on_fast_model = fast_model is not None and loader_cls is fast_model
        if (on_fast_model and not selectors
                and self.config.get("lora_target_modules") is None):
            # FastModel's own default also adapts the vision tower; a text
            # dataset never trains it. Language attention + MLP, as the
            # seven-name default does for a causal LM.
            selectors = {"finetune_vision_layers": False, "finetune_language_layers": True,
                         "finetune_attention_modules": True, "finetune_mlp_modules": True}
        default_targets = None if selectors else [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"]
        peft_kwargs = dict(
            r=self.config.get("lora_r", 16),
            target_modules=self.config.get("lora_target_modules", default_targets),
            lora_alpha=self.config.get("lora_alpha", 16),
            lora_dropout=self.config.get("lora_dropout", 0),
            bias=self.config.get("lora_bias", "none"),
            use_gradient_checkpointing=self.config.get("use_gradient_checkpointing", "unsloth"),
            random_state=self.config.get("random_state", 3407),
            use_rslora=self._flag(self.config.get("use_rslora"), default=False),
            loftq_config=self.config.get("loftq_config", None),
        )
        # Optional advanced LoRA knobs (only passed when set).
        for opt in PEFT_PASSTHROUGH:
            if self.config.get(opt) is not None:
                peft_kwargs[opt] = self.config[opt]
        # finetune_* selectors pick LoRA targets by role (vision/language,
        # attention/MLP) instead of by module name; only FastModel takes them.
        peft_kwargs.update(selectors)
        extra_peft = self.config.get("peft_kwargs") or {}
        if not isinstance(extra_peft, dict):
            raise ValueError("peft_kwargs must be a mapping of keyword arguments.")
        nested = sorted(set(extra_peft) & set(FINETUNE_SELECTORS))
        if nested:
            # Selectors also choose the loader and the default targets, which
            # are settled before peft_kwargs is read: set them at the top level.
            raise ValueError(f"Set {', '.join(nested)} at the top level of the config, "
                             f"not inside peft_kwargs.")
        peft_kwargs.update(extra_peft)
        saved = peft_kwargs.get("modules_to_save")
        if is_scorer(self.config) and saved is not None:
            # unsloth adds the new score head only when modules_to_save is None;
            # with a user list it would stay frozen and never be saved.
            saved = [saved] if isinstance(saved, str) else list(saved)
            peft_kwargs["modules_to_save"] = saved + ([] if "score" in saved else ["score"])
        if peft_kwargs.get("target_modules") is None:
            peft_kwargs.pop("target_modules")
        # Selectors need FastModel's get_peft_model; without them keep the
        # FastLanguageModel path every existing config was tuned on.
        # LoRA is added by the class that loaded the model; selectors exist
        # only on FastModel, so they also force it.
        peft_cls = fast_model if (on_fast_model or (selectors and fast_model is not None)) \
            else FastLanguageModel
        adapter = adapter_lora_settings(self.model)
        if adapter:
            # Keep training the adapter model_name points at, with its own settings.
            differs = sorted(key for key, value in adapter.items()
                             if key in peft_kwargs and peft_kwargs[key] != value)
            for key, value in adapter.items():
                if value is None:
                    peft_kwargs.pop(key, None)
                else:
                    peft_kwargs[key] = value
            print("NOTE: model_name is an earlier run's LoRA adapter: training continues "
                  "that adapter with its own settings"
                  + (f" ({', '.join(differs)} from the config are ignored)." if differs else "."))
        if getattr(self, "_qat_scheme", None):
            peft_kwargs.setdefault("qat_scheme", self._qat_scheme)
        self.model = peft_cls.get_peft_model(self.model, **peft_kwargs)
        _debug("DEBUG: LoRA adapters added.")

    def process_dataset(self, dataset_info):
        dataset_name = dataset_info["name"]
        split_type = dataset_info.get("split_type", "train")
        _debug(f"DEBUG: Loading dataset '{dataset_name}' split '{split_type}'...")
        # Support HF hub datasets, explicit data_files, or a local file path.
        data_files = dataset_info.get("data_files")
        if data_files:
            fmt = dataset_info.get("format", "json")
            dataset = load_dataset(fmt, data_files=data_files, split=split_type)
        elif os.path.exists(dataset_name):
            ext = dataset_name.rsplit(".", 1)[-1]
            fmt = dataset_info.get("format", {"jsonl": "json"}.get(ext, ext))
            dataset = load_dataset(fmt, data_files=dataset_name, split=split_type)
        else:
            dataset = load_dataset(dataset_name, split=split_type)
        # Column rename (advertised in the default config; previously ignored).
        rename = dataset_info.get("rename")
        if isinstance(rename, dict):
            rename = {s: d for s, d in rename.items()
                      if s in dataset.column_names and s != d}
            if rename:
                dataset = dataset.rename_columns(rename)
        # Row filter (advertised in the default config; previously ignored).
        if self._flag(dataset_info.get("filter_data"), default=False):
            col = dataset_info.get("filter_column_value")
            val = dataset_info.get("filter_value")
            if col:
                dataset = dataset.filter(lambda ex: ex.get(col) == val)
        # Honor num_samples (train on a subset) — previously advertised but ignored.
        # Validate as a positive integer so 0/negatives/booleans/typos fail fast with
        # a clear message instead of silently training on the full set or crashing mid-run.
        num_samples = dataset_info.get("num_samples")
        if num_samples is not None:
            if isinstance(num_samples, bool) or not isinstance(num_samples, int):
                try:
                    num_samples = int(num_samples)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"dataset[].num_samples must be a positive integer, got "
                        f"{num_samples!r}."
                    ) from exc
            if num_samples < 1:
                raise ValueError(
                    f"dataset[].num_samples must be a positive integer, got "
                    f"{num_samples!r}."
                )
            dataset = dataset.select(range(min(num_samples, len(dataset))))
            _debug(f"DEBUG: Using {len(dataset)} samples (num_samples={num_samples}).")
            # num_samples takes a head slice, which runs BEFORE the shuffle below —
            # so without shuffle you always train on the first N rows (often sorted
            # by source/topic and unrepresentative). Say so once, clearly.
            if not self._flag(dataset_info.get("shuffle"), default=False):
                print("NOTE: num_samples takes the FIRST N rows before shuffle; "
                      "add shuffle: true to sample randomly.")
        _debug("DEBUG: Dataset columns:", dataset.column_names)

        # SFT flattens every row to a single `text` column. A preference dataset
        # must keep prompt/chosen/rejected (or prompt/completion/label) — the
        # trainer reads those columns by name, and flattening them destroyed the
        # dataset before the method ever saw it.
        if self.config.get("method", "sft") not in ("sft", "cpt"):
            method = self.config["method"]
            if self._flag(dataset_info.get("shuffle"), default=False):
                dataset = dataset.shuffle(
                    seed=int(dataset_info.get("seed", self.config.get("seed", 3407))))
            _debug(f"DEBUG: method={method}; keeping preference columns "
                  f"{dataset.column_names} as-is.")
            return dataset

        if self._flag(dataset_info.get("shuffle"), default=False):
            dataset = dataset.shuffle(
                seed=int(dataset_info.get("seed", self.config.get("seed", 3407))))
        # OpenAI-style chat rows ({"messages": [...]}, as written by
        # praisonaiagents.eval.export_sft) are the ShareGPT shape under another name.
        if "messages" in dataset.column_names and "conversations" not in dataset.column_names:
            dataset = dataset.rename_column("messages", "conversations")
        normalize_chat = False
        if "conversations" in dataset.column_names and (
            "tools" in dataset.column_names or _native_chat_schema(dataset)
        ):
            # Standardize recognized schemas during formatting so tool fields
            # are kept even when only late rows use them.
            normalize_chat = True
        elif "conversations" in dataset.column_names:
            _debug("DEBUG: Standardizing dataset (ShareGPT style)...")
            dataset = standardize_sharegpt(dataset)
        else:
            _debug("DEBUG: Dataset does not have 'conversations'; assuming Alpaca format.")
        columns_before = list(dataset.column_names)
        _debug("DEBUG: Applying formatting function to dataset...")
        format_func = partial(formatting_prompts_func, tokenizer=self.chat_tokenizer,
                              template_kwargs=chat_template_kwargs(self.config))
        if normalize_chat:
            format_func = partial(format_func, normalize_chat=True)
        dataset = dataset.map(format_func, batched=True, remove_columns=dataset.column_names)
        # Drop rows that formatted to empty text (chat-template failure / empty convo)
        # instead of silently training on blank examples.
        before = len(dataset)
        dataset = dataset.filter(lambda ex: bool((ex.get("text") or "").strip()))
        if before - len(dataset):
            print(f"WARNING: dropped {before - len(dataset)}/{before} examples that "
                  f"formatted to empty text.")
        if len(dataset) == 0:
            raise ValueError(
                "All examples formatted to empty text. The dataset columns are "
                f"{columns_before}; this trainer understands chat "
                "('conversations' or 'messages'), Alpaca ('instruction'/'input'/'output') and "
                "raw text ('text'). Rename your columns to one of those shapes, "
                "or set chat_template to match your data.")
        return dataset

    def load_datasets(self):
        datasets = []
        for dataset_info in self.config["dataset"]:
            # Advertised in the shipped templates but never read. Saying so beats
            # silently discarding a formatter the user believed was running.
            if dataset_info.get("processing_func"):
                print(
                    f"WARNING: dataset.processing_func "
                    f"({dataset_info['processing_func']}) is not supported and will "
                    f"be ignored; formatting is chosen automatically from the "
                    f"dataset's columns."
                )
            _debug("DEBUG: Processing dataset info:", dataset_info)
            # A validation/test split loaded here is CONCATENATED into training, not
            # held out — an easy way to contaminate eval without noticing. Warn, and
            # point at the real held-out mechanism (val_split_ratio).
            split_type = str(dataset_info.get("split_type", "train")).strip().lower()
            if split_type in {"validation", "valid", "test", "eval"}:
                print(f"WARNING: dataset split_type '{split_type}' is ADDED to the "
                      f"TRAINING data (not held out). Use val_split_ratio for a "
                      f"held-out eval set.")
            datasets.append(self.process_dataset(dataset_info))
        combined = concatenate_datasets(datasets)
        _debug("DEBUG: Combined dataset has", len(combined), "examples.")
        return combined

    def train_model(self):
        _debug("DEBUG: Starting training...")
        # The dataset carries a "text" column (from formatting_prompts_func). Modern
        # TRL tokenizes internally, so we no longer pre-tokenize + pass a dummy field.
        raw_dataset = self.load_datasets()
        _debug("DEBUG: Dataset ready with", len(raw_dataset), "examples.")

        # Optional held-out eval split so overfitting can be monitored and the best
        # checkpoint kept (val_split_ratio carves it from the training data).
        eval_dataset = None
        val_ratio = self.config.get("val_split_ratio")
        if val_ratio:
            split = raw_dataset.train_test_split(
                test_size=float(val_ratio), seed=int(self.config.get("seed", 3407)))
            raw_dataset, eval_dataset = split["train"], split["test"]
            _debug(f"DEBUG: eval split -> train={len(raw_dataset)} eval={len(eval_dataset)}")

        default_report = "wandb" if os.getenv("PRAISON_WANDB") else "none"
        # SFT-specific fields (dataset_text_field, max_length, packing, ...) live on
        # SFTConfig in modern TRL, not on TrainingArguments / the SFTTrainer kwargs.
        sft_params = {
            "per_device_train_batch_size": self.config.get("per_device_train_batch_size", 2),
            "gradient_accumulation_steps": self.config.get("gradient_accumulation_steps", 2),
            "warmup_steps": self.config.get("warmup_steps", 50),
            "learning_rate": self.config.get("learning_rate", 2e-4),
            "fp16": self.config.get("fp16", not is_bfloat16_supported()),
            "bf16": self.config.get("bf16", is_bfloat16_supported()),
            "logging_steps": self.config.get("logging_steps", 15),
            "logging_first_step": self._flag(self.config.get("logging_first_step"), default=True),
            "optim": self.config.get("optim", "adamw_8bit"),
            "weight_decay": self.config.get("weight_decay", 0.01),
            "lr_scheduler_type": self.config.get("lr_scheduler_type", "linear"),
            "seed": self.config.get("seed", 3407),
            "output_dir": self.config.get("output_dir", "outputs"),
            "report_to": self.config.get("report_to", default_report),
            "dataset_text_field": self.config.get("dataset_text_field", "text"),
            "max_length": self.config["max_seq_length"],
            # None, not 1: unsloth sizes this from available memory
            # (rl.py:3396-3420). An explicit 1 defeated that policy and made
            # map() single-process on every corpus, however large.
            "dataset_num_proc": self.config.get("dataset_num_proc"),
            "packing": self._flag(self.config.get("packing"), default=False),
        }
        if self.config.get("run_name") or os.getenv("PRAISON_WANDB_RUN_NAME"):
            sft_params["run_name"] = self.config.get(
                "run_name", os.getenv("PRAISON_WANDB_RUN_NAME", "praisonai-train"))
        # Prefer max_steps if given; otherwise fall back to epochs (default 2800 steps
        # preserves the previous behaviour when neither is configured).
        if self.config.get("num_train_epochs") and not self.config.get("max_steps"):
            sft_params["num_train_epochs"] = self.config["num_train_epochs"]
        else:
            if not self.config.get("num_train_epochs") and not self.config.get("max_steps"):
                # Neither was set — the run silently defaults to 2800 steps, which is
                # rarely what a first-time user wants. Tell them how to control it.
                print("NOTE: neither num_train_epochs nor max_steps set; defaulting to "
                      "max_steps: 2800. Set num_train_epochs: 1-3 (or max_steps) to "
                      "control training length.")
            sft_params["max_steps"] = self.config.get("max_steps", 2800)
        # When both epochs and max_steps are set, max_steps silently wins — say so.
        if self.config.get("num_train_epochs") and self.config.get("max_steps"):
            _debug(f"DEBUG: both num_train_epochs and max_steps set; using "
                  f"max_steps={sft_params['max_steps']} (num_train_epochs ignored).")

        # --- Checkpointing (mid-run saves so a long/interrupted run isn't lost) ---
        save_strategy = self.config.get(
            "save_strategy", "steps" if self.config.get("save_steps") else "no")
        sft_params["save_strategy"] = save_strategy
        if save_strategy == "steps":
            sft_params["save_steps"] = int(self.config.get("save_steps", 100))
        if self.config.get("save_total_limit") is not None:
            sft_params["save_total_limit"] = int(self.config["save_total_limit"])
        # transformers 5 always writes safetensors and dropped the field; send
        # it only when the config asks, so older stacks still honour it and new
        # ones do not print a WARNING on every run.
        if self.config.get("save_safetensors") is not None:
            sft_params["save_safetensors"] = self._flag(self.config["save_safetensors"])

        # --- Evaluation + best-checkpoint selection (only when an eval set exists) ---
        if eval_dataset is not None:
            eval_strategy = self.config.get(
                "eval_strategy", "steps" if self.config.get("eval_steps") else "epoch")
            sft_params["eval_strategy"] = eval_strategy
            if eval_strategy == "steps":
                sft_params["eval_steps"] = int(self.config.get("eval_steps", 100))
            sft_params["per_device_eval_batch_size"] = int(self.config.get(
                "per_device_eval_batch_size",
                self.config.get("per_device_train_batch_size", 2)))
            if self._flag(self.config.get("load_best_model_at_end"), default=False):
                sft_params["load_best_model_at_end"] = True
                sft_params["metric_for_best_model"] = self.config.get(
                    "metric_for_best_model", "eval_loss")
                sft_params["greater_is_better"] = self._flag(
                    self.config.get("greater_is_better"), default=False)
                # load_best_model_at_end requires save_strategy == eval_strategy AND
                # (for steps) save_steps to be a multiple of eval_steps. Reconcile
                # both so a valid-looking config can't crash the trainer.
                if sft_params.get("save_strategy", "no") != eval_strategy:
                    sft_params["save_strategy"] = eval_strategy
                    if eval_strategy == "steps":
                        sft_params["save_steps"] = sft_params["eval_steps"]
                if eval_strategy == "steps" and sft_params.get("save_steps"):
                    ss, es = int(sft_params["save_steps"]), int(sft_params["eval_steps"])
                    if ss % es != 0:
                        # Align eval to the checkpoint cadence (preserves the user's
                        # checkpoint frequency, which matters most for crash recovery).
                        print(f"WARNING: load_best_model_at_end needs save_steps a multiple "
                              f"of eval_steps; setting eval_steps={ss} to match save_steps.")
                        sft_params["eval_steps"] = ss

        # --- Extra optimization / DDP / hub knobs (only when set) ---
        if self.config.get("max_grad_norm") is not None:
            sft_params["max_grad_norm"] = float(self.config["max_grad_norm"])
        if self.config.get("warmup_ratio") is not None:
            sft_params["warmup_ratio"] = float(self.config["warmup_ratio"])
            sft_params.pop("warmup_steps", None)  # mutually exclusive with warmup_steps
        for k, cast in [("adam_beta1", float), ("adam_beta2", float),
                        ("adam_epsilon", float), ("neftune_noise_alpha", float),
                        ("dataloader_num_workers", int), ("data_seed", int)]:
            if self.config.get(k) is not None:
                sft_params[k] = cast(self.config[k])
        if self.config.get("group_by_length") is not None:
            sft_params["group_by_length"] = self._flag(self.config["group_by_length"])
        if self.config.get("lr_scheduler_kwargs") is not None:
            sft_params["lr_scheduler_kwargs"] = self.config["lr_scheduler_kwargs"]
        if getattr(self, "_distributed", False):
            find_unused = self.config.get("ddp_find_unused_parameters")
            if find_unused is None:
                # Reentrant checkpointing can mark dense LoRA parameters ready twice.
                find_unused = (self._flag(self.config.get("fsdp2"))
                               or default_find_unused_parameters(self._model_config_dict()))
            sft_params["ddp_find_unused_parameters"] = self._flag(find_unused)
        # Push checkpoints to the Hub during training (optional).
        if self._flag(self.config.get("push_to_hub"), default=False):
            sft_params["push_to_hub"] = True
            sft_params["hub_model_id"] = self.config.get(
                "hub_model_id", self.config.get("hf_model_name"))
            sft_params["hub_strategy"] = self.config.get("hub_strategy", "every_save")
            if os.getenv("HF_TOKEN"):
                sft_params["hub_token"] = os.getenv("HF_TOKEN")
        # Response-only loss: compute loss only on the assistant's replies (better
        # instruction tuning). Default "auto" enables it whenever a masking route is
        # available -- TRL's assistant_only_loss when the template supports it, else
        # unsloth's turn-marker masking -- so beginners get the quality win with zero
        # risk of TRL's "no assistant tokens" crash. true/false force it.
        # `train_on_responses_only` is accepted as a familiar alias.
        # Two ways to mask, and the second is why this is not a one-liner.
        #
        # TRL's assistant_only_loss needs `{% generation %}` in the template.
        # None of unsloth's 43 templates have it, so on its own that setting
        # resolves to False for every template a user can pick -- and the run
        # trains on the prompt with no error. Unsloth's own
        # train_on_responses_only() masks by locating literal turn markers
        # instead and works on any template; it is applied to the built trainer
        # rather than through the config.
        self._response_markers = None
        self._masking_on = False

        # Response-only masking is an SFT-only mechanism: it rewrites the label
        # tensors of a completion-tokenised dataset. Preference trainers (DPO,
        # ORPO, KTO) build their own labels from chosen/rejected pairs, so both
        # masking routes are meaningless there and `train_on_responses_only`
        # would corrupt the run. Skip the whole decision for those methods.
        method = self.config.get("method", "sft")
        if method == "sft":
            markers = self._response_markers_for_run()

            mask_setting = self.config.get(
                "assistant_only_loss", self.config.get("train_on_responses_only", "auto"))
            supports_mask = self._supports_assistant_mask(
                getattr(raw_dataset, "column_names", None) or ("text",))
            # `auto` means "mask if we can". Keying it off `supports_mask` alone sent
            # every unsloth template (which lacks {% generation %}) down the unmasked
            # path even when valid turn markers were available -- defeating the whole
            # fallback. Enable it when EITHER route is usable, and let decide_masking
            # pick which one.
            columns = getattr(raw_dataset, "column_names", None) or ()
            sample = (raw_dataset.select(range(min(64, len(raw_dataset))))["text"]
                      if "text" in columns else None)
            use_mask = resolve_mask_setting(
                mask_setting, supports_mask, markers, self._flag, texts=sample)
            if markers and sample is not None and not use_mask and not supports_mask:
                print("NOTE: the dataset is plain text (no assistant turns), so the loss "
                      "covers the whole text.")
            route = decide_masking(use_mask, supports_mask, markers)
            if route == "assistant_only_loss":
                sft_params["assistant_only_loss"] = True
                self._masking_on = route
            elif route == "train_on_responses_only":
                self._response_markers = markers
                self._masking_on = route
            elif route is None:
                raise ValueError(
                    f"assistant_only_loss is enabled but neither masking route is "
                    f"available for '{self.config['model_name']}': the chat template has "
                    f"no {{% generation %}} markers, and no turn markers are known for it. "
                    f"Set assistant_only_loss: false to train on the full sequence, set "
                    f"response_markers: [user opener, assistant opener], or "
                    f"choose a chat_template from: "
                    f"{', '.join(sorted(set(TEMPLATE_TO_MARKERS)))}."
                )

        # --- Early stopping (optional; needs an eval set) ---
        callbacks = []
        patience = self.config.get("early_stopping_patience")
        if patience:
            if eval_dataset is None:
                raise ValueError(
                    "early_stopping_patience requires an eval set — set val_split_ratio.")
            from transformers import EarlyStoppingCallback
            callbacks.append(EarlyStoppingCallback(
                early_stopping_patience=int(patience),
                early_stopping_threshold=float(self.config.get("early_stopping_threshold", 0.0))))
            sft_params.setdefault("load_best_model_at_end", True)
            sft_params.setdefault("metric_for_best_model", "eval_loss")
            # Early stopping turns on load_best_model_at_end AFTER the eval block above
            # ran, so the save/eval-strategy alignment may not have happened yet. The
            # Trainer requires save_strategy == eval_strategy when loading the best
            # model, so re-align here (default eval "epoch"; force matching saves).
            if sft_params.get("load_best_model_at_end"):
                eval_strategy = sft_params.get("eval_strategy", "epoch")
                sft_params["eval_strategy"] = eval_strategy
                if sft_params.get("save_strategy", "no") != eval_strategy:
                    sft_params["save_strategy"] = eval_strategy
                    if eval_strategy == "steps":
                        sft_params["save_steps"] = sft_params.get(
                            "eval_steps", int(self.config.get("eval_steps", 100)))

        # --- Advanced escape hatch: pass any raw SFTConfig field through verbatim ---
        passthrough = self.config.get("training_arguments") or {}
        if not isinstance(passthrough, dict):
            raise ValueError("config 'training_arguments' must be a mapping of SFTConfig fields.")
        sft_params.update(passthrough)  # user-supplied wins

        # Final safety net: the passthrough escape hatch can enable/override
        # load_best_model_at_end (or the step cadence) after the blocks above ran, so
        # re-check the Trainer's invariant here — save_strategy must equal eval_strategy
        # and (for steps) save_steps must be a multiple of eval_steps — no matter which
        # path turned load_best_model_at_end on.
        if sft_params.get("load_best_model_at_end"):
            eval_strategy = sft_params.get("eval_strategy", "epoch")
            sft_params["eval_strategy"] = eval_strategy
            if sft_params.get("save_strategy", "no") != eval_strategy:
                sft_params["save_strategy"] = eval_strategy
            if eval_strategy == "steps":
                es = int(sft_params.get("eval_steps", 100))
                ss = int(sft_params.get("save_steps", es))
                if ss % es != 0:
                    # Align eval to the checkpoint cadence (preserves the user's
                    # checkpoint frequency, which matters most for crash recovery).
                    print(f"WARNING: load_best_model_at_end needs save_steps a multiple "
                          f"of eval_steps; setting eval_steps={ss} to match save_steps.")
                    es = ss
                sft_params["save_steps"] = ss
                sft_params["eval_steps"] = es

        # Unknown fields are dropped once, below, against the config class of
        # the method actually running. Filtering against SFTConfig here first
        # deleted every GRPO/DPO-only key given through training_arguments.
        spec = TRAINING_METHODS[method]
        optimizer_options = unsloth_optimizer_options(self.config)
        if optimizer_options:
            # Only UnslothTrainer reads them; it is SFTTrainer with its own optimizer.
            spec = {**spec, "trainer": "UnslothTrainer", "config": "UnslothTrainingArguments"}
            if "loraplus_lr_ratio" in optimizer_options:
                sft_params["loraplus_lr_ratio"] = float(optimizer_options["loraplus_lr_ratio"])
            if "q_galore_config" in optimizer_options:
                sft_params["q_galore_config"] = _q_galore(optimizer_options["q_galore_config"])
        if method == "reward" and not is_sequence_classifier(self.model):
            # A causal LM gives [batch, seq, vocab] logits; RewardTrainer would
            # "train" on vocabulary logits and save a model that scores nothing.
            raise ValueError(
                "method: reward needs a sequence-classification model (one score per "
                f"answer), but {type(self.model).__name__} was loaded. Upgrade unsloth "
                "(pip install -U unsloth unsloth_zoo) so FastModel honours auto_model.")

        if method == "cpt":
            # modules_to_save is what makes this continued pretraining rather
            # than plain LoRA: the embeddings have to be trainable. Exposing it
            # while giving it the adapters' learning rate is the known-bad
            # recipe, so the embedding LR is set here and defaults to a tenth.
            lr = float(sft_params.get("learning_rate", 2e-4))
            sft_params["embedding_learning_rate"] = float(
                self.config.get("embedding_learning_rate", lr / 10))
            if (not self._flag(self.config.get("full_finetuning"))
                    and not self.config.get("modules_to_save")):
                print("NOTE: method: cpt without modules_to_save trains no "
                      "embeddings. Set modules_to_save: [embed_tokens, lm_head] "
                      "to adapt the vocabulary.")

        if method not in ("sft", "cpt"):
            # SFT-only fields are not on a preference config and would be
            # rejected; the shared TrainingArguments fields are.
            for only_sft in ("dataset_text_field", "packing", "dataset_num_proc"):
                sft_params.pop(only_sft, None)
            sft_params["max_length"] = self.config["max_seq_length"]
            if self.config.get("max_prompt_length") is not None:
                sft_params["max_prompt_length"] = int(self.config["max_prompt_length"])
            if self.config.get("beta") is not None:
                sft_params["beta"] = float(self.config["beta"])
            if method == "kto":
                for w in ("desirable_weight", "undesirable_weight"):
                    if self.config.get(w) is not None:
                        sft_params[w] = float(self.config[w])
            self._require_columns(raw_dataset, spec["columns"], method)

        reward_fns = []
        if spec.get("needs_rewards"):
            # Resolved before the model loads: a bad import path is a typo, and
            # finding it after a multi-gigabyte load is the difference between
            # a five-second fix and a lost session.
            from praisonai_train.rewards import RewardError, require, resolve_all
            try:
                reward_fns = require(method, resolve_all(self.config.get("reward_funcs")))
            except RewardError as exc:
                raise ValueError(f"method '{method}': {exc}") from exc
            for key in ("num_generations", "max_completion_length"):
                if self.config.get(key) is not None:
                    sft_params[key] = int(self.config[key])
            for key, value in rl_options(self.config, n_rewards=len(reward_fns)).items():
                if key in passthrough and passthrough[key] != value:
                    raise ValueError(f"{key} is set both as a top-level key and in "
                                     f"training_arguments; keep one.")
                sft_params[key] = value
        if spec.get("needs_teacher") and self.config.get("max_completion_length") is not None:
            sft_params["max_completion_length"] = int(self.config["max_completion_length"])

        cfg_cls = globals().get(spec["config"])
        trainer_cls = globals().get(spec["trainer"])
        if cfg_cls is None or trainer_cls is None:
            raise RuntimeError(
                f"method '{method}' needs {spec['trainer']} and {spec['config']}, found "
                f"neither in trl nor in trl.experimental. Check the installed trl, or "
                f"use method: sft.")

        # Drop-unknown-fields guard, against the method's own config class:
        # version differences (save_safetensors, group_by_length...) warn
        # instead of crashing the run.
        valid = _accepted_config_fields(cfg_cls)
        if method == "distill" and valid and "max_length" not in valid:
            sft_params.pop("max_length", None)
            print("NOTE: distill: max_seq_length does not cap the sequence with this TRL config. "
                  "Set max_completion_length to bound the student's answers.")
        if valid and method not in ("sft", "cpt") and "max_prompt_length" in valid \
                and "max_prompt_length" not in sft_params:
            # Older TRL preference configs still take it; TRL 1.15 removed it.
            sft_params["max_prompt_length"] = int(self.config["max_seq_length"] // 2)
        if valid and "warmup_ratio" in sft_params and "warmup_ratio" not in valid \
                and "warmup_steps" in valid:
            # transformers 5 dropped warmup_ratio; warmup_steps < 1 is a ratio.
            sft_params["warmup_steps"] = float(sft_params.pop("warmup_ratio"))
        if valid:
            # unsloth's MLX arguments take loraplus_lr_ratio as an alias.
            valid |= set(getattr(cfg_cls, "_unsloth_mlx_argument_aliases", None) or ()) \
                & set(UNSLOTH_OPTIMIZER_KEYS)
            lost = sorted((set(sft_params) - valid) & set(UNSLOTH_OPTIMIZER_KEYS))
            if lost:
                raise ValueError(f"{spec['config']} here does not accept {lost}; this unsloth "
                                 f"cannot run them. Remove them or upgrade unsloth.")
            dropped = [k for k in sft_params if k not in valid]
            if dropped:
                print(f"WARNING: {spec['config']} does not accept "
                      f"{sorted(dropped)}; ignoring.")
                sft_params = {k: v for k, v in sft_params.items() if k in valid}

        training_args = cfg_cls(**sft_params)
        trainer_kwargs = {
            "model": self.model,
            "processing_class": self.hf_tokenizer,
            "train_dataset": raw_dataset,
            "eval_dataset": eval_dataset,
            "args": training_args,
            "callbacks": callbacks or None,
        }
        if reward_fns:
            trainer_kwargs["reward_funcs"] = reward_fns
        trainer_kwargs.update(method_trainer_kwargs(spec, self.config))
        trainer = trainer_cls(**trainer_kwargs)

        if self._response_markers:
            # Applied to the trainer, not the config: this rewrites the label
            # tensors on the already-tokenised dataset.
            from unsloth.chat_templates import train_on_responses_only
            instruction_part, response_part = self._response_markers
            trainer = train_on_responses_only(
                trainer, instruction_part=instruction_part, response_part=response_part)
            _debug(f"DEBUG: masking prompt tokens via train_on_responses_only "
                  f"(instruction={instruction_part!r}, response={response_part!r})")
        if method == "sft" and self._flag(self.config.get("preview_tokens")):
            from praisonai_train.train.llm.token_preview import report_dataset

            report_dataset(trainer, self.hf_tokenizer)
        final_dir = self.config.get("final_model_dir", "lora_model")
        # One clear summary of what will run — so people and agents can confirm the
        # config resolved as intended without reading the DEBUG noise.
        steps = sft_params.get("max_steps", f"{sft_params.get('num_train_epochs', 1)} epoch(s)")
        gpus = int(os.environ.get("WORLD_SIZE", 1))
        gpu_str = f" × {gpus} GPUs" if gpus > 1 else ""
        eval_str = f"  (+{len(eval_dataset)} eval)" if eval_dataset is not None else ""
        # MLX's SFTConfig has no save_strategy: it saves every save_steps.
        ckpt_str = sft_params.get("save_strategy") or (
            "steps" if sft_params.get("save_steps") else "no")
        if ckpt_str == "steps":
            ckpt_str += f" @ {sft_params.get('save_steps')} steps"
        print(
            "\n──────────── PraisonAI Train ────────────\n"
            f"  Model:       {self.config['model_name']}\n"
            f"  Examples:    {len(raw_dataset)}{eval_str}\n"
            f"  Loss mask:   {_MASK_LABELS[self._masking_on]}\n"
            f"  Steps:       {steps}  ·  batch {sft_params['per_device_train_batch_size']}"
            f" × accum {sft_params['gradient_accumulation_steps']}{gpu_str}\n"
            f"  Checkpoints: {ckpt_str}  ·  Output: {final_dir}/\n"
            "─────────────────────────────────────────\n"
        )
        # Resume from a checkpoint. Accepts:
        #   true  -> auto-resume from the latest checkpoint in output_dir (crash-safe:
        #            if none exists yet, start fresh instead of erroring)
        #   a path -> resume from that specific checkpoint
        #   false -> fresh run
        # This makes recovery trivial: after any crash (OOM, GPU reclaim), just relaunch
        # the SAME command and training continues from the last saved step.
        resume = self.config.get("resume_from_checkpoint", False)
        # Normalize every boolean spelling _flag accepts (true/false/1/0/yes/no/on/off)
        # BEFORE treating a string as an explicit checkpoint path — so "1"/"yes" mean
        # "auto-resume", not a literal directory named "1".
        if isinstance(resume, str) and resume.strip().lower() in (
            "true", "false", "1", "0", "yes", "no", "on", "off"
        ):
            resume = self._flag(resume)
        if resume is True:
            import glob
            # Only real checkpoint dirs with a numeric suffix qualify — stray files or
            # dirs like "checkpoint-backup"/"checkpoint-incomplete" must not make the
            # auto-resume path fire (or crash the int() parse below).
            ckpts = [
                p for p in glob.glob(os.path.join(sft_params["output_dir"], "checkpoint-*"))
                if os.path.isdir(p) and p.rsplit("-", 1)[-1].isdigit()
            ]
            if ckpts:
                latest = max(ckpts, key=lambda p: int(p.rsplit("-", 1)[-1]))
                # Pass the validated path directly rather than leaving resume=True and
                # letting the trainer redo (and possibly mis-parse) its own discovery.
                resume = latest
                _debug(f"DEBUG: auto-resume from latest checkpoint: {latest}")
            else:
                _debug("DEBUG: resume_from_checkpoint=true but no checkpoint yet; starting fresh.")
                resume = False
        _debug("DEBUG: Beginning trainer.train() ...")
        run_training(trainer, resume)
        self.save_after_training(final_dir)

    def save_after_training(self, final_dir):
        """Rank 0 writes the adapter (no write race under DDP). Under unsloth's
        FSDP2 every rank must join model.save_pretrained: it gathers the shards
        to rank 0, which writes; rank 0 alone waited forever."""
        if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0))) == 0:
            _debug("DEBUG: Training complete. Saving model and tokenizer locally...")
            self.save_final(final_dir)
            _debug(f"DEBUG: Saved model and tokenizer to '{final_dir}'.")
        elif int(os.environ.get("WORLD_SIZE", 1)) > 1 and os.environ.get(
                "UNSLOTH_FSDP2", "").strip().lower() in ("1", "true", "yes", "on", "native"):
            self.model.save_pretrained(final_dir)

    def _saver(self):
        """What to save next to the weights: the processor for a multimodal
        checkpoint (so it reloads as the same kind of model), synced with the
        trained tokenizer; otherwise the tokenizer."""
        saver = getattr(self, "processor", None) or self.hf_tokenizer
        if saver is not self.hf_tokenizer:
            saver.tokenizer = self.hf_tokenizer
            if getattr(self, "_template_switched", False) and hasattr(saver, "chat_template"):
                # The processor's own template would win on reload.
                saver.chat_template = self.hf_tokenizer.chat_template
        return saver

    def attach_loaded(self, model, tokenizer_or_processor):
        """Adopt a model reloaded with load_model() for export or inference."""
        self.model = model
        tok = unwrap_tokenizer(tokenizer_or_processor)
        self.processor = tokenizer_or_processor if tok is not tokenizer_or_processor else None
        self.hf_tokenizer = tok
        disable_router_logits(model)
        return self

    def use_training_template(self):
        """Give a reloaded BASE model the chat template training used.

        A saved fine-tune carries the switched template; the base checkpoint
        does not, so without this a base-vs-tuned comparison would also
        compare two prompt formats.
        """
        chat_template = self.config.get("chat_template")
        if not wants_own_template(chat_template):
            self.hf_tokenizer = get_chat_template(self.hf_tokenizer, chat_template=chat_template)
        return self

    def prepare_for_inference(self):
        """Switch the model to inference with the class that loads it."""
        refuse_scorer_route(self.config, "Text generation")
        if self.config.get("model_name"):
            loader = self._resolve_loader()
        else:
            from unsloth import FastLanguageModel as loader
        loader.for_inference(self.model)
        disable_router_logits(self.model)
        return self

    def generate_text(self, messages, max_new_tokens=256, temperature=0.0, **gen_kwargs):
        """One generation through the trained chat template (thinking switch
        and other chat_template_kwargs included). Returns the new text."""
        if hasattr(self.model, "fast_generate") and not hasattr(self.model, "device"):
            # An MLX model (Apple Silicon): unsloth's MLX generation takes the
            # rendered prompt; torch's generate() and .device do not exist there.
            prompt = self.hf_tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                **chat_template_kwargs(self.config))
            end = detect_end_of_turn(self.hf_tokenizer, chat_template_kwargs(self.config))
            out = self.model.fast_generate(prompt, max_tokens=max_new_tokens,
                                           temperature=float(temperature or 0.0),
                                           stop_strings=(end,) if end else ())
            text = out[0].text
            if gen_kwargs.get("streamer") is not None:  # whole reply at once on MLX
                gen_kwargs["streamer"].on_finalized_text(text, stream_end=True)
            return text
        inputs = self.hf_tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            **chat_template_kwargs(self.config))
        inputs = inputs.to(self.model.device)
        kwargs = generate_kwargs(inputs, temperature=temperature)
        if "eos_token_id" not in gen_kwargs:
            stops = self._stop_token_ids()
            if stops:
                gen_kwargs["eos_token_id"] = stops
        out = self.model.generate(**kwargs, max_new_tokens=max_new_tokens, use_cache=True,
                                  **gen_kwargs)
        prompt_len = kwargs["input_ids"].shape[-1]
        return self.hf_tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)

    def _stop_token_ids(self):
        """The template's end-of-turn token plus the tokenizer's eos, as ids.

        A reloaded adapter can carry the base checkpoint's generation config,
        whose eos is not the token the training template ends a turn with
        (Qwen3.5 wrote <|im_end|> and then kept going).
        """
        tok = self.hf_tokenizer
        # Keep the stops the saved generation config already lists: explicit
        # eos_token_id replaces them, and save_final keeps the checkpoint's own
        # eos there next to the template's end of turn.
        saved = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if isinstance(saved, int):
            saved = [saved]
        ids = [t for t in (saved or []) if isinstance(t, int)]
        for name in (detect_end_of_turn(tok, chat_template_kwargs(self.config)),
                     getattr(tok, "eos_token", None)):
            if not name:
                continue
            try:
                tid = tok.convert_tokens_to_ids(name)
            except Exception:
                continue
            if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", None) \
                    and tid not in ids:
                ids.append(tid)
        return ids

    def save_final(self, final_dir):
        """Save the adapter, tokenizer (or processor) and generation config."""
        self.finalize_for_generation()
        self.model.save_pretrained(final_dir)
        self._saver().save_pretrained(final_dir)
        # A PEFT adapter save does not write generation_config.json, so a reload
        # takes the BASE config's eos (Qwen3.5: <|endoftext|>) even when the
        # in-memory one was right -- HF's Trainer aligns it during training,
        # which is why checking for "changed" was not enough. Write it whenever
        # the template's end of turn is known.
        gen = getattr(self.model, "generation_config", None)
        if gen is not None and getattr(self, "_eot", None):
            gen.save_pretrained(final_dir)
        if os.path.isdir(final_dir):
            from praisonai_train.train import model_card
            model_card.write(final_dir, {"task": "llm", **self.config}, {},
                             self.config.get("hf_model_name") or final_dir)

    def finalize_for_generation(self):
        """Make the trained model stop and generate correctly once saved.

        1. MoE: switch router-logit outputs off (inference needs no aux loss,
           and unsloth's compiled MoE forward crashes in generate with them on).
        2. Stop at the end-of-turn token the training template writes. When the
           template differs from the checkpoint's (e.g. chat_template:
           qwen3-instruct on Qwen3.5), eos stayed the checkpoint's own and the
           saved model kept writing past its answer.
        """
        if disable_router_logits(self.model):
            _debug("DEBUG: output_router_logits=False set for inference/export.")
        self._eos_note = self._eot = None
        tok = self.hf_tokenizer
        if tok is None or self.model is None:
            return None
        eot = detect_end_of_turn(tok, chat_template_kwargs(self.config))
        self._eot = eot
        self._eos_note = align_eos(tok, self.model, eot)
        if self._eos_note:
            print(f"NOTE: generation now stops at the template's end of turn: {self._eos_note}")
        return self._eos_note

    def inference(self, instruction, input_text):
        self.prepare_for_inference()
        messages = [{"role": "user", "content": f"{instruction}\n\nInput: {input_text}"}]
        text = self.generate_text(messages, max_new_tokens=64, temperature=1.5, min_p=0.1)
        _debug("DEBUG: Inference output:", text)

    def load_model(self):
        from unsloth import FastLanguageModel  # noqa: F811 (export path imports lazily)
        # Reload with the SAME precision/quantization the model was trained under,
        # otherwise an 8-bit (or full-precision) model gets reloaded in 4-bit — a
        # different memory footprint that can OOM or silently change behaviour.
        load_kwargs = self._load_kwargs(self.config.get("final_model_dir", "lora_model"),
                                         self.config.get("max_seq_length", 2048))
        loader_cls = FastLanguageModel
        if self.config.get("model_name") or is_scorer(self.config):
            loader_cls = self._resolve_loader()
        load_kwargs.update(passthrough_kwargs(
            self.config, loader_cls.from_pretrained, "model_kwargs", load_kwargs))
        self._check_one_precision(load_kwargs)
        qat_peft = {}
        route_qat(self.config, load_kwargs, qat_peft)  # LoRA QAT cannot ride on from_pretrained
        self._qat_scheme = qat_peft.get("qat_scheme")
        model, tokenizer = loader_cls.from_pretrained(**load_kwargs)
        disable_router_logits(model)
        return model, tokenizer

    def apply_qat_to_loaded(self):
        """Re-attach QAT to a reloaded adapter so unsloth can quantize it (torchao export).

        get_peft_model returns early for a model that already has an adapter, so
        the scheme is attached with the same helper it calls
        (unsloth FastLlamaModel._prepare_for_qat). The adapter keeps its weights.
        """
        scheme = getattr(self, "_qat_scheme", None)
        if not scheme:
            return
        from unsloth.models.llama import FastLlamaModel
        self.model = FastLlamaModel._prepare_for_qat(
            self.model, scheme, lora_mode=None, lora_default="auto")

    @staticmethod
    def _raise_hf_push_error(exc, repo, kept=None):
        """Translate a Hugging Face Hub HTTP error into an actionable message.

        ``kept`` is a local artifact that is still on disk after the failure.
        """
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if "storage limit" in str(exc).lower():
            where = f" The file is kept at {kept}; do not delete it yet." if kept else ""
            raise RuntimeError(
                f"Hugging Face refused the push to '{repo}': the account's private storage "
                f"limit is reached (the Hub checks it only at commit, after the upload).{where} "
                "Free private storage on the Hub, or push it public with hf_private: false."
            ) from exc
        if status == 401:
            raise RuntimeError(
                "Hugging Face rejected the token (401). It is invalid or expired — "
                "run `hf auth login` or `export HF_TOKEN=hf_...` with a valid "
                "write token."
            ) from exc
        if status == 403:
            raise RuntimeError(
                f"No write access to '{repo}' (403). The repo must be under your own "
                f"username and the token must have write scope. Set hf_model_name to "
                f"'<your-username>/<name>'."
            ) from exc
        raise RuntimeError(f"Hugging Face upload to '{repo}' failed: {exc}") from exc

    def _clean_local_repo_dir(self):
        """Remove a stale LOCAL output dir before an export — but only when
        hf_model_name is a plain local directory name, never a namespaced Hub repo
        id like 'user/model' (which must not be interpreted as a path to delete)."""
        name = self.config["hf_model_name"]
        if "/" not in name.strip("/") and os.path.isdir(name):
            shutil.rmtree(name)

    def hub_push_kwargs(self):
        """Options shared by every Hub push. See praisonai_train/_hub.py."""
        from praisonai_train._hub import hub_push_kwargs
        return hub_push_kwargs(self.config, flag=self._flag)

    def save_merged_locally(self):
        """Write merged weights to a directory instead of a Hub repo.

        `save_pretrained_merged` (unsloth/save.py:2356) was never called, so the
        only way to get merged weights was to push them -- which needs a Hub
        account, a token, and a network. "Merge my adapter into a folder on this
        disk" is the most common post-training request and was impossible.
        """
        target = self.config.get("merged_save_dir")
        if not target:
            return None
        method = self.config.get("save_method", "merged_16bit")
        budget = self._merge_preflight(method, target)
        _debug(f"DEBUG: writing {method} weights to {target}")
        self.model.save_pretrained_merged(
            target, self._saver(), save_method=method, **budget)
        print(f"Merged model written to {target}")
        return target

    def save_torchao_locally(self):
        """QAT-trained model -> torchao checkpoint in ``torchao_save_dir`` (None when unset)."""
        target = self.config.get("torchao_save_dir")
        if not target:
            return None
        out = save_torchao(self.model, self._saver(), target)
        print(f"torchao model written to {out}")
        return out

    def save_model_merged(self):
        """Merged weights to the Hub through the privacy guard (_hub.push_merged)."""
        from praisonai_train import _hub
        method = self.config.get("save_method", "merged_16bit")
        budget = self._merge_preflight(method, self.config.get("output_dir") or ".")  # staged there
        self._clean_local_repo_dir()
        _hub.push_merged(self.model, self._saver(), self.config["hf_model_name"], self.config,
                         save_method=method, **budget)

    # save_method values unsloth exports through llm-compressor (unsloth/save.py).
    _COMPRESSED_SAVE_METHODS = frozenset({"fp8", "mxfp4", "nvfp4", "mxfp8"})

    def _compressed_save_preflight(self, importer=None):
        """Before training: a compressed merge (fp8 / mxfp4 / nvfp4 / mxfp8) needs
        llm-compressor. Unsloth installs it only after training, and its releases pin
        transformers and torch tightly (0.12.0: transformers<=5.10.1, torch<=2.12), so a
        newer stack gets an old build that fails on import -- after the whole run."""
        method = str(self.config.get("save_method") or "").lower()
        if method not in self._COMPRESSED_SAVE_METHODS:
            return
        hub = self._flag(self.config.get("huggingface_save")) and self.config.get("hf_model_name")
        if not (self.config.get("merged_save_dir") or hub):
            return
        if importer is None:
            import importlib
            importer = importlib.import_module
        fix = ("Install it before training, keeping your torch and transformers: "
               "uv pip install 'llmcompressor>=0.6.0,<=0.12.0' (llmcompressor 0.12.0 needs "
               "transformers>=5.9,<=5.10.1 and torch>=2.10,<=2.12), or choose save_method: "
               "merged_16bit.")
        try:
            importer("llmcompressor")
        except ModuleNotFoundError:
            raise RuntimeError(
                f"save_method: {method} exports through llmcompressor, which is not installed. "
                f"Checked before training so the run is not lost. {fix}") from None
        except Exception as exc:  # a build that installs but cannot import
            raise RuntimeError(
                f"save_method: {method} exports through llmcompressor, which is installed but "
                f"fails to import ({type(exc).__name__}: {exc}). Checked before training so the "
                f"run is not lost. {fix}") from None

    def _merge_preflight(self, method, target_dir=None):
        """Before a 16-bit merge: refuse when the target disk is short, and keep
        unsloth's RAM budget inside the container. Returns extra save kwargs.

        A merge beside a training job once pushed a pod over its memory limit
        and training was killed without a traceback: unsloth sized its RAM
        budget from the host, not the pod. It streams the merge and spills the
        rest to disk, so short RAM is a slower merge, not a refusal.
        """
        if str(method) != "merged_16bit":
            return {}
        from .. import _export_preflight as pre
        model_bytes = pre.model_bytes_16bit(
            getattr(self, "model", None),
            [self.config.get("final_model_dir"), self.config.get("model_name")],
            self.config.get("model_size_gb"))
        if target_dir and model_bytes:
            free = pre.free_bytes(target_dir)
            if free is not None and model_bytes > free:
                raise RuntimeError(
                    f"Not enough disk for the 16-bit merge: needs ~{model_bytes / pre.GB:.1f} GB, "
                    f"{free / pre.GB:.1f} GB free on '{os.path.abspath(str(target_dir))}'. "
                    "Free space or set merged_save_dir to a bigger volume.")
        if not self._flag(self.config.get("export_check_memory"), default=True):
            return {}
        info = pre.memory_info()
        for warning in pre.check_merge_memory(model_bytes, info, pre.gpu_processes(),
                                              refuse=False):
            print(f"WARNING: {warning}")
        fraction = pre.merge_ram_fraction(info)
        if fraction is None:
            return {}
        print(f"NOTE: the merge's RAM budget is set to the container's headroom "
              f"({info.available / pre.GB:.1f} GB); the rest is written to disk.")
        return {"maximum_memory_usage": fraction}

    # ---------------------------------------------------------------- GGUF export
    def _gguf_preflight(self, target_dir):
        """Check disk and memory before a GGUF export and pick the route.

        Returns "unsloth" or "direct" (see _export_preflight.choose_route); raises
        RuntimeError with the numbers when the export cannot fit.
        """
        from .. import _export_preflight as pre
        from .._llamacpp import direct_route_available

        if self._flag(self.config.get("gguf_lora")):
            # The adapter only: no merge, no BF16 intermediate to size.
            gguf_lora_problems(self.config, self._flag)
            pre.lora_gguf_outtype(self.config.get("quantization_method"),
                                  self.config.get("gguf_route"))
            return "lora"
        quant = self.config.get("quantization_method", "q4_k_m")
        model_bytes = pre.model_bytes_16bit(
            getattr(self, "model", None),
            [self.config.get("final_model_dir"), self.config.get("model_name")],
            self.config.get("model_size_gb"),
        )
        requested = self.config.get("gguf_route")
        route = pre.choose_route(
            requested, model_bytes, quant, pre.free_bytes(target_dir), target_dir,
            direct_route_available(),
            intermediate=self.config.get("gguf_intermediate", "q8_0"),
        )
        if self._flag(self.config.get("export_check_memory"), default=True):
            for warning in pre.check_merge_memory(
                    model_bytes, pre.memory_info(), pre.gpu_processes()):
                print(f"WARNING: {warning}")
        return route

    def _gguf_name(self, out_dir):
        base = self.config.get("ollama_model") or self.config.get("model_name") or out_dir
        return os.path.basename(os.path.normpath(str(base)).replace(":", "-")) or "model"

    def _existing_gguf(self, out_dir):
        quant = str(self.config.get("quantization_method", "q4_k_m")).upper()
        if not os.path.isdir(out_dir):
            return None
        hits = sorted(
            (os.path.join(out_dir, f) for f in os.listdir(out_dir)
             if f.endswith(".gguf") and quant in f.upper() and "intermediate" not in f),
            key=os.path.getmtime)
        return hits[-1] if hits else None

    def _write_modelfile_beside(self, gguf_path):
        """Write a Modelfile next to the GGUF whose FROM points at it."""
        content = self.prepare_modelfile_content()
        lines = content.splitlines()
        for i, line in enumerate(lines):
            if line.strip().upper().startswith("FROM "):
                lines[i] = f"FROM ./{os.path.basename(gguf_path)}"
                break
        path = os.path.join(os.path.dirname(os.path.abspath(gguf_path)), "Modelfile")
        with open(path, "w") as f:
            f.write("\n".join(lines).rstrip() + "\n")
        return path

    def _save_gguf_direct(self, out_dir):
        """Merged 16-bit folder -> convert_hf_to_gguf.py -> llama-quantize.

        Skips unsloth's full BF16 GGUF. The merged folder is removed afterwards
        unless keep_merged: true (or gguf_merged_dir names your own folder).
        """
        from .._llamacpp import export_gguf_direct

        quant = self.config.get("quantization_method", "q4_k_m")
        merged_dir = self.config.get("gguf_merged_dir")
        keep_merged = self._flag(self.config.get("keep_merged"))
        if merged_dir:
            source = contextlib.nullcontext(merged_dir)
        else:
            os.makedirs(out_dir, exist_ok=True)
            if keep_merged:
                source = contextlib.nullcontext(tempfile.mkdtemp(prefix="merged_16bit-", dir=out_dir))
            else:
                source = tempfile.TemporaryDirectory(prefix="merged_16bit-", dir=out_dir)
        with source as merged:
            self.model.save_pretrained_merged(merged, self._saver(), save_method="merged_16bit")
            path = export_gguf_direct(
                merged, out_dir, quant, name=self._gguf_name(out_dir),
                intermediate=self.config.get("gguf_intermediate", "q8_0"))
            if keep_merged and not merged_dir:
                print(f"Merged model kept in {merged}")
        self._write_modelfile_beside(path)
        print(f"GGUF written to {path}")
        return str(path)

    def _upload_gguf(self, repo, gguf_path):
        """Upload a locally built GGUF (+ its Modelfile) to a Hub repo."""
        if not os.path.isfile(gguf_path):
            raise RuntimeError(f"GGUF artifact does not exist: {gguf_path}")

        paths = [gguf_path]
        modelfile = os.path.join(os.path.dirname(gguf_path), "Modelfile")
        if os.path.isfile(modelfile):
            paths.append(modelfile)

        kw = self.hub_push_kwargs()
        if kw.get("private", True):
            size = sum(os.path.getsize(p) for p in paths) / 1024 ** 3
            print(f"NOTE: uploading {size:.1f} GB to the private repo {repo}. The Hub checks "
                  "private storage only at commit, after the upload: check the account's "
                  "free private storage first.")
        from praisonai_train import _hub  # GGUF metadata checked, Modelfile scrubbed
        _hub.upload_ggufs(paths, repo, self.config)

    def push_model_gguf(self, *, saved_gguf=None):
        """Push a new export or the direct artifact just saved by this caller."""
        refuse_scorer_route(self.config, "GGUF export")
        from huggingface_hub.utils import HfHubHTTPError
        repo = self.config["hf_model_name"]
        route = None if saved_gguf else self._gguf_preflight(repo)
        if saved_gguf or route == "direct":
            gguf = saved_gguf or self._save_gguf_direct(repo)
            try:
                self._upload_gguf(repo, gguf)
            except HfHubHTTPError as exc:
                self._raise_hf_push_error(exc, repo, kept=gguf)
            adapter = self._flag(self.config.get("gguf_lora"))
            print(f"Pushed {os.path.basename(gguf)} to {repo}."
                  + (" It is a LoRA adapter: load it beside its base model "
                     "(llama.cpp --lora)." if adapter else
                     f" Run it with: ollama run hf.co/{repo}"))
            return
        from praisonai_train import _hub  # saved here, checked (_privacy), uploaded by us
        _hub.push_gguf(self.model, self._saver(), repo, self.config, **self._gguf_save_kwargs(route))
        print(f"Pushed GGUF {'LoRA adapter ' if route == 'lora' else ''}to {repo}."
              + ("" if route == "lora" else f" Run it with: ollama run hf.co/{repo}"))

    def _gguf_save_kwargs(self, route):
        """unsloth GGUF save options: the adapter as a GGUF LoRA, or the merged model."""
        if route == "lora":
            from .. import _export_preflight as pre
            return {"quantization_method": pre.lora_gguf_outtype(
                self.config.get("quantization_method")), "save_method": "lora"}
        return {"quantization_method": self.config.get("quantization_method", "q4_k_m"),
                **({"imatrix_file": self.config["imatrix_file"]}
                   if self.config.get("imatrix_file") else {})}

    def save_model_gguf(self, target=None):
        """Write a local GGUF. Returns its path on the direct and LoRA routes, else None."""
        refuse_scorer_route(self.config, "GGUF export")
        target = target or self.config["hf_model_name"]
        route = self._gguf_preflight(target)
        if route == "direct":
            return self._save_gguf_direct(target)
        kwargs = self._gguf_save_kwargs(route)
        kwargs.pop("imatrix_file", None)  # save_model_gguf never passed it
        from praisonai_train._uv_env import gguf_export_environment
        with gguf_export_environment():
            out = self.model.save_pretrained_gguf(target, self._saver(), **kwargs)
        return out if route == "lora" else None

    def _unsloth_modelfile(self, output_model):
        """unsloth's own Modelfile for this tokenizer, or None.

        unsloth keeps current Ollama templates for every chat template it
        ships (tokenizer._ollama_modelfile, set by get_chat_template, else a
        lookup by model name), so the trained format and the served format
        come from the same place. The table below is only the fallback.
        """
        tok = getattr(self, "hf_tokenizer", None)
        if tok is None:
            return None
        try:
            from unsloth.save import create_ollama_modelfile
            content = create_ollama_modelfile(tok, self.config["model_name"], output_model)
        except Exception as exc:  # unsloth missing/older: use the fallback table
            _debug(f"DEBUG: unsloth Modelfile unavailable: {exc}")
            return None
        if not content or not str(content).lstrip().upper().startswith("FROM"):
            return None
        return str(content).rstrip() + "\n"

    def _is_chatml(self):
        """True when the served format is ChatML (<|im_start|> / <|im_end|>):
        the tokenizer's own template says so, or the configured chat_template /
        model name maps to the ChatML markers (Qwen, Qwen3.5, Qwen4 ...)."""
        tok = getattr(self, "hf_tokenizer", None)
        template = getattr(tok, "chat_template", None) if tok is not None else None
        if isinstance(template, str) and "<|im_start|>" in template:
            return True
        tpl = self.config.get("chat_template")
        source = None if wants_own_template(tpl) else tpl
        try:
            markers = resolve_response_markers(source, self.config.get("model_name", ""))
        except (ValueError, KeyError):
            markers = None
        return bool(markers) and markers[1] == RESPONSE_MARKERS["chatml"][1]

    def _thinking_off(self):
        try:
            return chat_template_kwargs(self.config).get("enable_thinking") is False
        except ValueError:
            return False

    _ASSISTANT_OPEN = "<|im_start|>assistant\n"
    # A generation prompt in an Ollama Go template: the assistant opener with
    # no content after it before the block ends (or the legacy .Response slot).
    _GEN_PROMPT = re.compile(r"(<\|im_start\|>assistant\n)(?=\s*(\{\{-?\s*end\b|"
                             r"\{\{-?\s*\.Response\b|$))")

    def _generation_prefix(self):
        """What the trained chat template writes after ``<|im_start|>assistant``
        when it prompts for a reply (e.g. an empty <think></think> block with
        thinking off, or nothing). Read from the saved template so the served
        format matches the trained one; None when it cannot be rendered."""
        tok = getattr(self, "chat_tokenizer", None) or getattr(self, "hf_tokenizer", None)
        tok = unwrap_tokenizer(tok) if tok is not None else None
        try:
            kwargs = chat_template_kwargs(self.config)
        except ValueError:
            kwargs = {}
        messages = [{"role": "user", "content": "x"}]
        try:
            if callable(getattr(tok, "apply_chat_template", None)):
                text = tok.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True, **kwargs)
            elif isinstance(getattr(tok, "chat_template", None), str):
                from jinja2.sandbox import ImmutableSandboxedEnvironment
                text = ImmutableSandboxedEnvironment().from_string(tok.chat_template).render(
                    messages=messages, add_generation_prompt=True, **kwargs)
            else:
                return None
        except Exception as exc:  # a template we cannot render: fall back to the config
            logger.warning("Could not render the chat template for the Modelfile: %s", exc)
            return None
        if not isinstance(text, str) or self._ASSISTANT_OPEN not in text:
            return None
        return text.rsplit(self._ASSISTANT_OPEN, 1)[1]

    def _check_chatml_modelfile(self, content):
        """Make a ChatML Modelfile safe to serve: <|im_end|> is a stop token and
        the reply prompt matches training. The saved chat template is rendered
        with add_generation_prompt; when it writes an empty <think></think>
        block (thinking off), the Modelfile's generation prompt gets the same
        block, and when it writes none, an injected one is removed. If the
        template cannot be rendered, ``enable_thinking: false`` removes it."""
        head, sep, rest = content.partition('TEMPLATE """')
        if sep:
            template, sep2, tail = rest.partition('"""')
            prefix = self._generation_prefix()
            empty_think = re.compile(r"<think>\s*</think>\s*")
            if prefix is None:
                if self._thinking_off():
                    template = empty_think.sub("", template)
            elif empty_think.fullmatch(prefix) or not prefix.strip():
                template = empty_think.sub("", template)
                if prefix.strip():
                    template = self._GEN_PROMPT.sub(
                        lambda m: m.group(1) + prefix, template)
            content = head + sep + template + sep2 + tail
        if not re.search(r'^PARAMETER\s+stop\s+"?<\|im_end\|>"?\s*$', content, re.M):
            content = content.rstrip() + '\nPARAMETER stop "<|im_end|>"\n'
        return content

    def prepare_modelfile_content(self):
        content = self._prepare_modelfile_content()
        if self._is_chatml():
            content = self._check_chatml_modelfile(content)
        return content

    def _prepare_modelfile_content(self):
        output_model = self.config["hf_model_name"]
        from_unsloth = self._unsloth_modelfile(output_model)
        if from_unsloth and (not self._is_chatml() or "<|im_start|>" in from_unsloth):
            return from_unsloth
        if from_unsloth:
            print("WARNING: unsloth's Modelfile is not ChatML for a ChatML model; "
                  "using the built-in ChatML template instead.")
        model_name = self.config["model_name"].lower()
        # Mapping from model name keywords to their default TEMPLATE and stop tokens (and optional SYSTEM/num_ctx)
        mapping = {
            "llama": {
                "template": """<|start_header_id|>system<|end_header_id|>
    Cutting Knowledge Date: December 2023
    {{ if .System }}{{ .System }}
    {{- end }}
    {{- if .Tools }}When you receive a tool call response, use the output to format an answer to the original user question.
    You are a helpful assistant with tool calling capabilities.
    {{- end }}<|eot_id|>
    {{- range $i, $_ := .Messages }}
    {{- $last := eq (len (slice $.Messages $i)) 1 }}
    {{- if eq .Role "user" }}<|start_header_id|>user<|end_header_id|>
    {{- if and $.Tools $last }}
    Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.
    Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}. Do not use variables.
    {{ range $.Tools }}
    {{- . }}
    {{ end }}
    {{ .Content }}<|eot_id|>
    {{- else }}
    {{ .Content }}<|eot_id|>
    {{- end }}{{ if $last }}<|start_header_id|>assistant<|end_header_id|>
    {{ end }}
    {{- else if eq .Role "assistant" }}<|start_header_id|>assistant<|end_header_id|>
    {{- if .ToolCalls }}
    {{ range .ToolCalls }}
    {"name": "{{ .Function.Name }}", "parameters": {{ .Function.Arguments }}}{{ end }}
    {{- else }}
    {{ .Content }}
    {{- end }}{{ if not $last }}<|eot_id|>{{ end }}
    {{- else if eq .Role "tool" }}<|start_header_id|>ipython<|end_header_id|>
    {{ .Content }}<|eot_id|>{{ if $last }}<|start_header_id|>assistant<|end_header_id|>
    {{ end }}
    {{- end }}
    {{- end }}""",
                "stop_tokens": ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
            },
            "qwen": {
                "template": """{{- if .Suffix }}<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>
    {{- else if .Messages }}
    {{- if or .System .Tools }}<|im_start|>system
    {{- if .System }}
    {{ .System }}
    {{- end }}
    {{- if .Tools }}
    # Tools
    You may call one or more functions to assist with the user query.
    You are provided with function signatures within <tools></tools> XML tags:
    <tools>
    {{- range .Tools }}
    {"type": "function", "function": {{ .Function }}}
    {{- end }}
    </tools>
    For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call>
    {{- end }}<|im_end|>
    {{ end }}
    {{- range $i, $_ := .Messages }}
    {{- $last := eq (len (slice $.Messages $i)) 1 -}}
    {{- if eq .Role "user" }}<|im_start|>user
    {{ .Content }}<|im_end|>
    {{ else if eq .Role "assistant" }}<|im_start|>assistant
    {{ if .Content }}{{ .Content }}
    {{- else if .ToolCalls }}<tool_call>
    {{ range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
    {{ end }}</tool_call>
    {{- end }}{{ if not $last }}<|im_end|>
    {{ end }}
    {{- else if eq .Role "tool" }}<|im_start|>user
    <tool_response>
    {{ .Content }}
    </tool_response><|im_end|>
    {{ end }}
    {{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
    {{ end }}
    {{- end }}
    {{- else }}
    {{- if .System }}<|im_start|>system
    {{ .System }}<|im_end|>
    {{ end }}{{ if .Prompt }}<|im_start|>user
    {{ .Prompt }}<|im_end|>
    {{ end }}<|im_start|>assistant
    {{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}""",
                "system": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
                "num_ctx": 32768,
                # <|im_end|> ends every ChatML turn; without it the model runs on
                # into an invented next turn.
                "stop_tokens": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]
            },
            "mistral": {
                "template": "[INST] {{ if .System }}{{ .System }} {{ end }}{{ .Prompt }} [/INST]",
                "stop_tokens": ["[INST]", "[/INST]"]
            },
            "phi": {
                "template": """{{- range $i, $_ := .Messages }}
    {{- $last := eq (len (slice $.Messages $i)) 1 -}}
    <|im_start|>{{ .Role }}<|im_sep|>
    {{ .Content }}{{ if not $last }}<|im_end|>
    {{ end }}
    {{- if and (ne .Role "assistant") $last }}<|im_end|>
    <|im_start|>assistant<|im_sep|>
    {{ end }}
    {{- end }}""",
                "stop_tokens": ["<|im_start|>", "<|im_end|>", "<|im_sep|>"]
            },
            "deepseek": {
                "template": """{{- if .System }}{{ .System }}{{ end }}
    {{- range $i, $_ := .Messages }}
    {{- $last := eq (len (slice $.Messages $i)) 1}}
    {{- if eq .Role "user" }}
    {{ .Content }}
    {{- else if eq .Role "assistant" }}
    {{ .Content }}{{- if not $last }}
    {{- end }}
    {{- end }}
    {{- if and $last (ne .Role "assistant") }}
    {{ end }}
    {{- end }}""",
                # DeepSeek's end-of-sequence marker. Previously this was four empty
                # strings, which emitted broken `PARAMETER stop` lines (no value).
                "stop_tokens": ["<｜end▁of▁sentence｜>"]
            },
            "llava": {
                "template": """{{- if .Suffix }}<|fim_prefix|>{{ .Prompt }}<|fim_suffix|>{{ .Suffix }}<|fim_middle|>
    {{- else if .Messages }}
    {{- if or .System .Tools }}<|im_start|>system
    {{- if .System }}
    {{ .System }}
    {{- end }}
    {{- if .Tools }}
    # Tools
    You may call one or more functions to assist with the user query.
    You are provided with function signatures within <tools></tools> XML tags:
    <tools>
    {{- range .Tools }}
    {"type": "function", "function": {{ .Function }}}
    {{- end }}
    </tools>
    For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
    <tool_call>
    {"name": <function-name>, "arguments": <args-json-object>}
    </tool_call>
    {{- end }}<|im_end|>
    {{ end }}
    {{- range $i, $_ := .Messages }}
    {{- $last := eq (len (slice $.Messages $i)) 1 -}}
    {{- if eq .Role "user" }}<|im_start|>user
    {{ .Content }}<|im_end|>
    {{ else if eq .Role "assistant" }}<|im_start|>assistant
    {{ if .Content }}{{ .Content }}
    {{- else if .ToolCalls }}<tool_call>
    {{ range .ToolCalls }}{"name": "{{ .Function.Name }}", "arguments": {{ .Function.Arguments }}}
    {{ end }}</tool_call>
    {{- end }}{{ if not $last }}<|im_end|>
    {{ end }}
    {{- else if eq .Role "tool" }}<|im_start|>user
    <tool_response>
    {{ .Content }}
    </tool_response><|im_end|>
    {{ end }}
    {{- if and (ne .Role "assistant") $last }}<|im_start|>assistant
    {{ end }}
    {{- end }}
    {{- else }}
    {{- if .System }}<|im_start|>system
    {{ .System }}<|im_end|>
    {{ end }}{{ if .Prompt }}<|im_start|>user
    {{ .Prompt }}<|im_end|>
    {{ end }}<|im_start|>assistant
    {{ end }}{{ .Response }}{{ if .Response }}<|im_end|>{{ end }}""",
                "stop_tokens": ["</s>", "USER:", "ASSISTANT:"]
            },
            "gemma-4": {
                # Gemma 4 renders <|turn>role ... <turn|> (not Gemma 2/3's
                # <start_of_turn>); same unsloth gemma-4 Ollama template.
                "template": """<|turn>user
    {{ if .System }}{{ .System }}
    {{ end }}{{ .Prompt }}<turn|>
    <|turn>model
    {{ .Response }}<turn|>
    """,
                "stop_tokens": ["<turn|>", "<|turn>"]
            },
            "gemma": {
                # Gemma uses <start_of_turn>/<end_of_turn> and has no system role;
                # the system prompt is folded into the first user turn (per the
                # Gemma chat template spec) rather than emitted as a separate turn.
                "template": """<start_of_turn>user
    {{ if .System }}{{ .System }}
    {{ end }}{{ .Prompt }}<end_of_turn>
    <start_of_turn>model
    {{ .Response }}<end_of_turn>
    """,
                "stop_tokens": ["<end_of_turn>", "<start_of_turn>"]
            }
        }
        # Select mapping by the longest key found in the model name, so
        # "gemma-4" wins over "gemma" ("gemma4" written either way).
        chosen = None
        squashed = model_name.replace("-", "")
        for key in sorted(mapping, key=len, reverse=True):
            if key in model_name or key.replace("-", "") in squashed:
                chosen = mapping[key]
                break
        if chosen is None and self._is_chatml():
            # A ChatML tokenizer under an unrecognised name: serve ChatML, not
            # the generic Llama template (no Qwen-branded SYSTEM line).
            chosen = {k: v for k, v in mapping["qwen"].items() if k != "system"}
        if chosen is None:
            # No known family matched the model name — the generic Llama-style
            # template below may format prompts or stop tokens incorrectly for this
            # model. Warn so a garbled Ollama model isn't a silent surprise.
            print(f"WARNING: no known chat template matched model '{model_name}'; "
                  f"using a generic template — stop tokens may be wrong. Verify the "
                  f"Ollama output, or set model_name to a recognized family "
                  f"(llama/qwen/gemma/mistral/phi/deepseek).")
            # Fallback default
            chosen = {
                "template": """{{ if .System }}<|start_header_id|>system<|end_header_id|>
    {{ .System }}<|eot_id|>{{ end }}{{ if .Prompt }}<|start_header_id|>user<|end_header_id|>
    {{ .Prompt }}<|eot_id|>{{ end }}<|start_header_id|>assistant<|end_header_id|>
    {{ .Response }}<|eot_id|>""",
                "stop_tokens": ["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]
            }
        # Build the stop parameter lines. Skip empty/whitespace tokens so we never
        # emit a broken `PARAMETER stop` line with no value.
        stop_params = "\n".join(
            f"PARAMETER stop {token}"
            for token in chosen["stop_tokens"]
            if str(token).strip()
        )
        # Optionally include a SYSTEM line and num_ctx if defined in the mapping.
        system_line = ""
        if "system" in chosen:
            system_line = f"SYSTEM {chosen['system']}\n"
        num_ctx_line = ""
        if "num_ctx" in chosen:
            num_ctx_line = f"PARAMETER num_ctx {chosen['num_ctx']}\n"
        # The template literals above are written at source indentation, so every
        # continuation line carries a leading four spaces that would otherwise be
        # baked into the served TEMPLATE (e.g. "\n    <start_of_turn>model"). That
        # tokenizes differently from training and degrades a correct fine-tune, so
        # strip the common leading indent from the template before embedding it.
        # `dedent` needs a uniform indent, but the first line (right after `"""`)
        # has none — normalise by indenting the first line, dedenting, then
        # restoring it.
        template = textwrap.dedent("    " + chosen["template"])
        # Assemble and return the modelfile content at column 0.
        return (
            f"FROM {output_model}\n"
            f'TEMPLATE """{template}"""\n'
            f"{system_line}{num_ctx_line}{stop_params}\n"
        )

    def _hf_gguf_repo(self):
        """The Hub repo a GGUF is pushed to in this run, or None."""
        repo = self.config.get("hf_model_name")
        if (repo and "/" in str(repo).strip("/") and not os.path.isabs(str(repo))
                and self._flag(self.config.get("huggingface_save_gguf"))):
            return repo
        return None

    def _ollama_missing_export(self):
        """No ``ollama`` binary: still write the GGUF + Modelfile, then print the
        exact ``ollama create`` (and ``ollama run hf.co/...``) lines."""
        from .._ollama import ollama_missing_note

        name = str(self.config["hf_model_name"])
        out = self.config.get("gguf_dir") or (
            os.path.join(name, "gguf") if os.path.isdir(name) else name)
        gguf = self.save_model_gguf(out)
        if not gguf:  # unsloth's route: find what it wrote
            gguf = self._existing_gguf(out) or self._existing_gguf(f"{out}_gguf")
        if not gguf:
            raise RuntimeError(f"GGUF export finished but no .gguf was found in '{out}'.")
        modelfile = self._write_modelfile_beside(gguf)
        tag = f"{self.config['ollama_model']}:{self.config.get('model_parameters', 'latest')}"
        print(ollama_missing_note(tag, modelfile, None, self._hf_gguf_repo()))
        return gguf

    def create_and_push_ollama_model(self):
        if self._flag(self.config.get("gguf_lora")):
            raise ValueError("Ollama needs a merged model GGUF, but gguf_lora: true exports only "
                             "the LoRA adapter. Drop gguf_lora for the Ollama export.")
        from .._ollama import create_and_push_ollama_model, ollama_cli_available
        refuse_scorer_route(self.config, "Ollama export")
        if not ollama_cli_available():
            return self._ollama_missing_export()
        modelfile_content = self.prepare_modelfile_content()
        # Pass the configured quantization so `ollama create` quantizes on the way in
        # (an unquantized f16 model can be many GB larger). None -> no --quantize.
        create_and_push_ollama_model(
            self.config['ollama_model'],
            self.config.get('model_parameters', 'latest'),
            modelfile_content,
            quantization=self.config.get('quantization_method'),
            push=self._flag(self.config.get('ollama_push'), default=True),
        )

    def run(self):
        self.print_system_info()
        self.check_gpu()
        self.check_ram()
        self._compressed_save_preflight()
        if self._flag(self.config.get("train"), default=True):
            self.prepare_model()
            self.train_model()
        if self.model is None:
            # Training was disabled (train: false) so no model was loaded. Skip
            # publishing rather than crashing with an AttributeError on None.
            _debug("DEBUG: Training skipped (train: false); no model to publish.")
            return
        # Under DDP only the main process (rank 0) should merge/push — otherwise every
        # rank races to write the same HF/Ollama repo.
        if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0))) != 0:
            _debug("DEBUG: non-main rank; skipping publish.")
            return
        # Publishing defaults OFF and is skipped unless a target is set — so a plain
        # "train locally" config finishes with the LoRA saved to lora_model/ instead
        # of crashing on a missing repo name or pushing to someone else's account.
        if self._flag(self.config.get("huggingface_save")) and self.config.get("hf_model_name"):
            self.save_model_merged()
        self.save_merged_locally()
        self.save_torchao_locally()
        if self._flag(self.config.get("huggingface_save_gguf")) and self.config.get("hf_model_name"):
            self.push_model_gguf()
        if self.config.get("hf_model_name") and (self._flag(self.config.get("huggingface_save"))
                                                 or self._flag(self.config.get("huggingface_save_gguf"))):
            from praisonai_train import _hub
            _hub.push_card(self.config.get("final_model_dir", "lora_model"), self.config["hf_model_name"])
        if self._flag(self.config.get("ollama_save")) and self.config.get("ollama_model"):
            self.create_and_push_ollama_model()

def main():
    import argparse
    parser = argparse.ArgumentParser(description="PraisonAI Training Script")
    parser.add_argument("command", choices=["train"], help="Command to execute")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    parser.add_argument("--model", type=str, help="Model name")
    parser.add_argument("--hf", type=str, help="Hugging Face model name")
    parser.add_argument("--ollama", type=str, help="Ollama model name")
    parser.add_argument("--dataset", type=str, help="Dataset name for training")
    args = parser.parse_args()

    if args.command == "train":
        # Wrap construction + run so config/preflight/runtime errors reach a
        # non-developer as a single clean line, not a scary traceback. ValueError /
        # RuntimeError are the "expected, actionable" failures we raise deliberately;
        # anything else (a real bug) re-raises with its full traceback.
        try:
            trainer_obj = TrainModel(config_path=args.config)
            trainer_obj.run()
        except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
            # OutOfMemoryError is a RuntimeError, so without this the user got
            # torch's allocator dump as one ERROR line and no idea what to change.
            if is_out_of_memory(exc):
                print(f"\nERROR: {exc}\n\n{OOM_REMEDIATION}\n", file=sys.stderr)
            else:
                print(f"\nERROR: {exc}\n", file=sys.stderr)
            sys.exit(1)
        except KeyboardInterrupt:
            print("\nInterrupted.", file=sys.stderr)
            sys.exit(130)

if __name__ == "__main__":
    main()
