"""Model-family decisions for the LLM trainer, kept free of torch/unsloth imports.

Everything here is a pure function over a config dict, a raw ``config.json``
dict, or a duck-typed tokenizer/model, so each decision can be tested on CPU.

Why it exists: newer checkpoints (Qwen3.5, Qwen4-35B-A3B, Gemma 4) are
``*ForConditionalGeneration`` and/or mixture-of-experts models. Unsloth loads
them through ``FastModel``, which returns a *processor*, understands the
``finetune_*_layers/_modules`` selectors, and renders thinking blocks unless the
chat template is told ``enable_thinking=False``. The trainer assumed a plain
causal LM with a tokenizer, so these models either failed to start or trained on
a prompt format they are never served with.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

# Selectors understood by unsloth's FastModel.get_peft_model. Setting any of
# them only makes sense on the FastModel path.
FINETUNE_SELECTORS = (
    "finetune_vision_layers", "finetune_language_layers",
    "finetune_attention_modules", "finetune_mlp_modules",
)

LOADER_CHOICES = ("auto", "language", "model")

# Values of `chat_template` that mean "keep the model's own template".
OWN_TEMPLATE_VALUES = frozenset({"own", "model", "native", "default", "auto"})

# First transformers release that registers a model_type unsloth cannot
# supply itself (the checkpoint ships no remote modelling code). Verified
# against the transformers tags: models/qwen4_moe/ first appears at v5.26.0.
MIN_TRANSFORMERS_FOR_MODEL_TYPE = {
    "qwen4_moe": "5.26.0",
    "qwen4_moe_text": "5.26.0",
}


def wants_own_template(chat_template) -> bool:
    """True when the config asks to train on the model's own chat template."""
    if chat_template is None:
        return True
    return str(chat_template).strip().lower() in OWN_TEMPLATE_VALUES


def is_moe_config(model_config: dict | None) -> bool:
    """Mixture-of-experts checkpoint, judged from its raw config.json dict."""
    if not model_config:
        return False
    for cfg in (model_config, model_config.get("text_config") or {}):
        if not isinstance(cfg, dict):
            continue
        for key in ("num_experts", "num_local_experts", "n_routed_experts"):
            if cfg.get(key):
                return True
        if "moe" in str(cfg.get("model_type", "")).lower():
            return True
    return False


def choose_loader(config: dict, model_config: dict | None = None) -> str:
    """Return ``"model"`` (unsloth FastModel) or ``"language"`` (FastLanguageModel).

    An explicit ``loader:`` wins. Otherwise FastModel is chosen for checkpoints
    whose architecture is ``*ForConditionalGeneration``, that carry a
    ``vision_config``, that are MoE, or when any ``finetune_*`` selector is set
    (only FastModel understands them). Everything else keeps FastLanguageModel,
    so existing Llama/Qwen2.5 configs behave exactly as before.
    """
    explicit = str(config.get("loader") or "auto").strip().lower()
    if explicit not in LOADER_CHOICES:
        raise ValueError(
            f"loader '{config.get('loader')}' is not valid. Choose one of: "
            f"{', '.join(LOADER_CHOICES)}.")
    if explicit != "auto":
        return explicit
    if any(config.get(k) is not None for k in FINETUNE_SELECTORS):
        return "model"
    if model_config:
        archs = model_config.get("architectures") or []
        if any(str(a).endswith("ForConditionalGeneration") for a in archs):
            return "model"
        if model_config.get("vision_config") or is_moe_config(model_config):
            return "model"
    return "language"


def unwrap_tokenizer(obj):
    """The text tokenizer inside a processor, or the object itself.

    FastModel returns a processor for multimodal checkpoints; padding, chat
    templating and loss masking all need the tokenizer it wraps.
    """
    inner = getattr(obj, "tokenizer", None)
    return inner if inner is not None else obj


def chat_template_kwargs(config: dict) -> dict:
    """Extra keyword arguments for every ``apply_chat_template`` call.

    ``chat_template_kwargs:`` is a mapping passed through as-is; the
    ``enable_thinking:`` and ``reasoning_effort:`` shortcuts land in it. Unset
    means ``{}``, so templates render exactly as they did before.
    """
    raw = config.get("chat_template_kwargs") or {}
    if not isinstance(raw, dict):
        raise ValueError("chat_template_kwargs must be a mapping, e.g. "
                         "{enable_thinking: false}.")
    out = dict(raw)
    if config.get("enable_thinking") is not None:
        val = config["enable_thinking"]
        if isinstance(val, str):
            val = val.strip().lower() in ("true", "1", "yes", "on")
        out["enable_thinking"] = bool(val)
    if config.get("reasoning_effort") is not None:
        out["reasoning_effort"] = config["reasoning_effort"]
    return out


def has_usable_template(tok) -> bool:
    """True when ``tok.apply_chat_template`` can render a chat.

    A Jinja ``chat_template`` attribute is the usual case. Remote-code
    tokenizers (Qwen4's reference tokenizer) carry no Jinja template but
    override ``apply_chat_template`` with their own encoder, which is the
    format the model is served with.
    """
    if getattr(tok, "chat_template", None):
        return True
    method = getattr(type(tok), "apply_chat_template", None)
    if method is None:
        return False
    try:
        from transformers import PreTrainedTokenizerBase
    except Exception:  # transformers missing: only the attribute counts
        return False
    if not isinstance(tok, PreTrainedTokenizerBase):
        return False
    return method is not PreTrainedTokenizerBase.apply_chat_template


_PROBE = [{"role": "user", "content": "ping"},
          {"role": "assistant", "content": "PONG_7f3a"}]


def _special_tokens(tok) -> list:
    names = set(getattr(tok, "all_special_tokens", None) or [])
    decoder = getattr(tok, "added_tokens_decoder", None) or {}
    for added in decoder.values():
        content = getattr(added, "content", added)
        if isinstance(content, str):
            names.add(content)
    return sorted((n for n in names if n), key=len, reverse=True)


def detect_end_of_turn(tok, template_kwargs: dict | None = None):
    """The special token the template writes right after an assistant reply.

    Rendered from a two-turn probe through the real template, so it is
    whatever the model was actually trained to emit (``<|im_end|>`` for
    ChatML/Qwen, ``<end_of_turn>`` for Gemma 3, ``<|eot_id|>`` for Llama 3).
    None when it cannot be determined.
    """
    try:
        text = tok.apply_chat_template(
            _PROBE, tokenize=False, add_generation_prompt=False,
            **(template_kwargs or {}))
    except Exception as exc:
        logger.debug("end-of-turn probe failed: %s", exc)
        return None
    if isinstance(text, list):
        text = text[0] if text else ""
    if not isinstance(text, str) or "PONG_7f3a" not in text:
        return None
    tail = text.split("PONG_7f3a", 1)[1].lstrip(" \t")
    for name in _special_tokens(tok):
        if tail.startswith(name):
            return name
    return None


def _token_id(tok, token):
    try:
        tid = tok.convert_tokens_to_ids(token)
    except Exception:
        return None
    unk = getattr(tok, "unk_token_id", None)
    if not isinstance(tid, int) or (unk is not None and tid == unk and token != getattr(tok, "unk_token", None)):
        return None
    return tid


def align_eos(tok, model, end_of_turn) -> str | None:
    """Make generation stop where the training template ends a turn.

    Sets the tokenizer's ``eos_token`` and puts the end-of-turn id first in
    ``model.generation_config.eos_token_id`` (keeping the old eos as a second
    stop). Without this a model trained on a ChatML template keeps writing
    after ``<|im_end|>``. Returns a one-line description of the change, or
    None when nothing needed changing.
    """
    if not end_of_turn:
        return None
    eot_id = _token_id(tok, end_of_turn)
    if eot_id is None:
        return None
    changed = []
    old_eos = getattr(tok, "eos_token", None)
    if old_eos != end_of_turn:
        tok.eos_token = end_of_turn
        changed.append(f"tokenizer eos {old_eos!r} -> {end_of_turn!r}")
    gen = getattr(model, "generation_config", None)
    if gen is not None:
        current = getattr(gen, "eos_token_id", None)
        ids = list(current) if isinstance(current, (list, tuple)) else (
            [current] if current is not None else [])
        if not ids or ids[0] != eot_id:
            new_ids = [eot_id] + [i for i in ids if i != eot_id]
            gen.eos_token_id = new_ids if len(new_ids) > 1 else new_ids[0]
            changed.append(f"generation eos_token_id {current!r} -> {gen.eos_token_id!r}")
    return "; ".join(changed) or None


def is_sequence_classifier(model) -> bool:
    """True when ``model`` (or the base inside a PEFT wrapper) scores a sequence.

    TRL's RewardTrainer reads ``logits.squeeze(-1)`` as one reward per row,
    which only holds for a ``*ForSequenceClassification`` model with one label.
    """
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        if type(model).__name__.endswith("ForSequenceClassification"):
            return True
        getter = getattr(model, "get_base_model", None)
        model = getter() if callable(getter) else getattr(model, "model", None)
    return False


def generate_kwargs(encoded, temperature=None) -> dict:
    """``model.generate`` keyword arguments from ``apply_chat_template`` output.

    transformers 5 returns a BatchEncoding (input_ids + attention_mask) where
    4.x returned a bare tensor; passing the BatchEncoding as ``input_ids``
    fails. ``temperature`` 0 (or None) means greedy: ``do_sample=False`` and no
    temperature, since generate rejects temperature=0 when sampling.
    """
    if hasattr(encoded, "keys") and "input_ids" in encoded:
        out = {k: encoded[k] for k in ("input_ids", "attention_mask") if k in encoded}
    else:
        out = {"input_ids": encoded}
    if temperature:
        out.update(do_sample=True, temperature=float(temperature))
    else:
        out["do_sample"] = False
    return out


def disable_router_logits(model) -> int:
    """Turn off MoE router-logit outputs on every config level of ``model``.

    Unsloth's compiled MoE forward computes the load-balancing loss whenever
    router logits are returned; under transformers 5.27 that crashes in
    ``generate`` (the attention mask is a dict there). Inference and export
    need no auxiliary loss. Returns how many config objects were changed.
    """
    seen, changed = set(), 0
    stack = [getattr(model, "config", None)]
    base = getattr(model, "base_model", None)
    if base is not None and base is not model:
        stack.append(getattr(base, "config", None))
    while stack:
        cfg = stack.pop()
        if cfg is None or id(cfg) in seen:
            continue
        seen.add(id(cfg))
        if getattr(cfg, "output_router_logits", None):
            cfg.output_router_logits = False
            changed += 1
        for sub in ("text_config",):
            stack.append(getattr(cfg, sub, None))
    return changed


def load_model_config_dict(model_name, **access):
    """Raw ``config.json`` of a model as a dict, without resolving its class.

    Uses ``PretrainedConfig.get_config_dict`` so a model_type the installed
    transformers does not know can still be read. Returns None on any
    failure (offline, gated, local LoRA folder without config.json).
    """
    try:
        from transformers import PretrainedConfig
        kwargs = {k: v for k, v in access.items()
                  if k in ("trust_remote_code", "revision", "token") and v is not None}
        kwargs.pop("trust_remote_code", None)
        cfg, _ = PretrainedConfig.get_config_dict(model_name, **kwargs)
        return cfg
    except Exception as exc:
        logger.debug("could not read config.json for %s: %s", model_name, exc)
        return None


def unsupported_model_type(model_config: dict | None, registered) -> str | None:
    """An actionable message when transformers cannot build this model_type.

    ``registered`` is the installed ``CONFIG_MAPPING`` (anything supporting
    ``in``). Checkpoints with ``auto_map`` bring their own code and pass.
    """
    if not model_config or model_config.get("auto_map"):
        return None
    model_type = model_config.get("model_type")
    if not model_type or model_type in registered:
        return None
    try:
        from importlib.metadata import version
        have = version("transformers")
    except Exception:
        have = "unknown"
    need = MIN_TRANSFORMERS_FOR_MODEL_TYPE.get(model_type)
    if need:
        return (
            f"This model's type '{model_type}' needs transformers>={need}; installed is "
            f"{have}. unsloth pins an older transformers, so override it after "
            f"installing unsloth: pip install -U \"transformers>={need}\" --no-deps")
    return (
        f"The installed transformers ({have}) does not know model_type '{model_type}'. "
        f"Upgrade it: pip install -U transformers --no-deps (unsloth may pin an older one).")


_SECRET_SUFFIXES = ("token", "key", "secret", "password")


def redact_config(config):
    """A copy of ``config`` with token/key/secret/password values masked."""
    if isinstance(config, dict):
        out = {}
        for k, v in config.items():
            if any(str(k).lower().endswith(s) for s in _SECRET_SUFFIXES) and v:
                out[k] = "***"
            else:
                out[k] = redact_config(v)
        return out
    if isinstance(config, list):
        return [redact_config(v) for v in config]
    return config


def debug_enabled() -> bool:
    return os.environ.get("PRAISON_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")
