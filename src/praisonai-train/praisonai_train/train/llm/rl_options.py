"""Named, checked top-level keys for GRPO / RLOO variants.

Values follow TRL's own config classes (trl/trainer/grpo_config.py, rloo_config.py):
GRPOConfig.loss_type is "grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo" or
"vespo"; GSPO is `importance_sampling_level: sequence`. RLOOConfig has no loss_type,
delta, importance_sampling_level or scale_rewards. The same fields still work through
`training_arguments`, unchecked.
"""

from math import isfinite

LOSS_TYPES = ("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo", "luspo", "vespo")
SAMPLING_LEVELS = ("token", "sequence")
SCALE_REWARDS = ("group", "batch", "none")
_GRPO_ONLY = ("loss_type", "importance_sampling_level", "delta", "scale_rewards")
_SHARED = ("epsilon", "epsilon_high", "reward_weights", "mask_truncated_completions",
           "temperature", "top_p")
RL_KEYS = (*_GRPO_ONLY, *_SHARED)


def _number(key, value, low=None, high=None, low_open=False):
    if isinstance(value, bool):
        raise ValueError(f"{key}: expected a number, got {value!r}.")
    try:
        num = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{key}: {value!r} is not a number.") from None
    if not isfinite(num):
        raise ValueError(f"{key}: expected a finite number, got {value!r}.")
    if (low is not None and (num <= low if low_open else num < low)) or \
            (high is not None and num > high):
        bound = f"{'>' if low_open else '>='} {low}" if low is not None else ""
        bound += f" and <= {high}" if high is not None else ""
        raise ValueError(f"{key}: {value!r} is out of range (allowed: {bound.strip()}).")
    return num


def _choice(key, value, allowed):
    if value in allowed:
        return value
    raise ValueError(f"{key}: {value!r} is not allowed. Allowed: {', '.join(allowed)}."
                     + (" GSPO is importance_sampling_level: sequence, not a loss_type."
                        if key == "loss_type" and str(value).lower() == "gspo" else ""))


def rl_options(config, n_rewards=None):
    """The named RL keys set in `config`, checked and typed for the TRL config."""
    found = {k: config[k] for k in RL_KEYS if config.get(k) is not None}
    if not found:
        return {}
    method = str(config.get("method", "sft")).lower()
    if method not in ("grpo", "rloo"):
        raise ValueError(f"{', '.join(found)} apply to method: grpo or rloo, not {method}.")
    if method == "rloo" and any(k in found for k in _GRPO_ONLY):
        bad = [k for k in found if k in _GRPO_ONLY]
        raise ValueError(f"{', '.join(bad)} are GRPO-only; TRL's RLOOConfig has no such field "
                         f"(method: rloo takes {', '.join(_SHARED)}).")
    out = {}
    if "loss_type" in found:
        out["loss_type"] = _choice("loss_type", str(found["loss_type"]).lower(), LOSS_TYPES)
    if "importance_sampling_level" in found:
        out["importance_sampling_level"] = _choice(
            "importance_sampling_level", str(found["importance_sampling_level"]).lower(),
            SAMPLING_LEVELS)
    if "scale_rewards" in found:
        raw = found["scale_rewards"]
        if isinstance(raw, bool):
            raw = "group" if raw else "none"
        out["scale_rewards"] = _choice("scale_rewards", str(raw).lower(), SCALE_REWARDS)
    if out.get("loss_type") == "luspo" and out.get("importance_sampling_level") != "sequence":
        raise ValueError("loss_type: luspo needs importance_sampling_level: sequence.")
    for key in ("epsilon", "epsilon_high", "delta"):
        if key in found:
            out[key] = _number(key, found[key], 0, low_open=(key != "delta"))
    if "temperature" in found:
        out["temperature"] = _number("temperature", found["temperature"], 0, low_open=True)
    if "top_p" in found:
        out["top_p"] = _number("top_p", found["top_p"], 0, 1, low_open=True)
    if "mask_truncated_completions" in found:
        if not isinstance(found["mask_truncated_completions"], bool):
            raise ValueError("mask_truncated_completions: must be true or false.")
        out["mask_truncated_completions"] = found["mask_truncated_completions"]
    if "reward_weights" in found:
        weights = found["reward_weights"]
        if not isinstance(weights, (list, tuple)) or not weights:
            raise ValueError("reward_weights: must be a list of numbers, one per reward function.")
        out["reward_weights"] = [_number("reward_weights", w) for w in weights]
        if n_rewards is not None and len(weights) != n_rewards:
            raise ValueError(f"reward_weights has {len(weights)} values but there are "
                             f"{n_rewards} reward functions; give one weight per function.")
    return out
