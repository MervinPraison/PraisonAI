"""Vision RL: which ``method:`` values the vision trainer runs, checked at config load.

Vision training runs ``sft`` (default) or ``grpo``. GSPO is ``method: grpo`` with
``importance_sampling_level: sequence``; loss variants (``dr_grpo`` ...) are
``loss_type``. Both go through the same named, checked keys as the LLM trainer
(``train.llm.rl_options``). The prompt is the image plus the question; reward
functions (``reward_funcs``, same ``builtin:`` / ``module:function`` paths as
the LLM trainer) read the ``answer`` column.

Dependency-free: no torch, unsloth or trl, so a bad config fails in a second.
"""
from __future__ import annotations

import os
from typing import Mapping

VISION_METHODS = ("sft", "grpo")
DEFAULT_NUM_GENERATIONS = 4
# Generation eval and holdout scoring compare text to a reference; GRPO scores with rewards.
_SFT_EVAL_KEYS = ("eval_size", "eval_dataset", "eval_base", "val_split_ratio")


def method_of(config: Mapping) -> str:
    return str(config.get("method") or "sft").strip().lower()


def _truthy(value) -> bool:
    return value is True or str(value).strip().lower() in ("true", "1", "yes", "on")


def num_generations(config: Mapping) -> int:
    return int(config.get("num_generations") or DEFAULT_NUM_GENERATIONS)


def check(config: Mapping) -> str:
    """Refuse unsupported method / key combinations; return the method."""
    method = method_of(config)
    if method not in VISION_METHODS:
        raise ValueError(
            f"method: {method} is not supported for vision training. Vision runs "
            f"{' or '.join(VISION_METHODS)} (GSPO is method: grpo with "
            "importance_sampling_level: sequence). Text methods such as dpo, orpo, "
            "rloo and kto have no image-prompt recipe here.")
    from praisonai_train.train.llm.rl_options import rl_options
    if method != "grpo":
        rl_options(config)  # raises when GRPO keys are set on an sft run
        return method
    from praisonai_train.rewards import RewardError, require, resolve_all
    try:
        fns = require(method, resolve_all(config.get("reward_funcs")))
    except RewardError as exc:
        raise ValueError(f"method: grpo needs reward_funcs. {exc}") from exc
    rl_options(config, n_rewards=len(fns))
    held = [k for k in _SFT_EVAL_KEYS if config.get(k)]
    if held:
        raise ValueError(f"{', '.join(held)} score text against a reference after SFT; "
                         "they do not apply to method: grpo. Remove them.")
    extra = config.get("model_kwargs") or {}
    fast = config.get("fast_inference", extra.get("fast_inference") if isinstance(extra, dict) else None)
    if _truthy(fast) and _truthy(config.get("finetune_vision_layers")):
        raise ValueError("fast_inference (vLLM) cannot train LoRA on the vision layers: "
                         "set finetune_vision_layers: false, or turn fast_inference off.")
    batch = int(config.get("per_device_train_batch_size", 1))
    accum = int(config.get("gradient_accumulation_steps", 4))
    world = int(os.environ.get("WORLD_SIZE", 1))
    gens = num_generations(config)
    if gens < 2:
        raise ValueError("num_generations must be at least 2: GRPO scores each completion "
                         "against the others for the same prompt.")
    if (batch * accum * world) % gens:
        raise ValueError(
            f"per_device_train_batch_size ({batch}) x gradient_accumulation_steps ({accum}) "
            f"x GPUs ({world}) = {batch * accum * world} must be divisible by "
            f"num_generations ({gens}); GRPO trains whole groups.")
    return method
