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
import re

logger = logging.getLogger(__name__)

# Selectors understood by unsloth's FastModel.get_peft_model. Setting any of
# them only makes sense on the FastModel path.
FINETUNE_SELECTORS = (
    "finetune_vision_layers", "finetune_language_layers",
    "finetune_attention_modules", "finetune_mlp_modules", "finetune_audio_layers",
)

LOADER_CHOICES = ("auto", "language", "model")

# Values of `chat_template` that mean "keep the model's own template".
OWN_TEMPLATE_VALUES = frozenset({"own", "model", "native", "default", "auto"})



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


def default_find_unused_parameters(model_config: dict | None) -> bool:
    """Keep DDP unused-parameter detection enabled unless the model is dense causal text."""
    if not model_config or is_moe_config(model_config):
        return True
    if any(model_config.get(key) for key in ("vision_config", "audio_config", "speech_config")):
        return True
    architectures = model_config.get("architectures") or ()
    return not architectures or not all(str(name).endswith("ForCausalLM")
                                       for name in architectures)


def choose_loader(config: dict, model_config: dict | None = None) -> str:
    """Return ``"model"`` (unsloth FastModel) or ``"language"`` (FastLanguageModel).

    An explicit ``loader:`` wins. Otherwise FastModel is chosen for checkpoints
    whose architecture is ``*ForConditionalGeneration``, that carry a
    ``vision_config``, or when any ``finetune_*`` selector is set (only
    FastModel understands them). Everything else, causal MoE included
    (Qwen3-30B-A3B, gpt-oss, Mixtral), keeps FastLanguageModel, so existing
    configs behave exactly as before.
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
        if model_config.get("vision_config"):
            return "model"
    return "language"


def unwrap_tokenizer(obj):
    """The text tokenizer inside a processor, or the object itself.

    FastModel returns a processor for multimodal checkpoints; padding, chat
    templating and loss masking all need the tokenizer it wraps. Only a real
    processor is unwrapped: transformers 5's Mistral backend also has a
    ``.tokenizer`` (a raw mistral_common one) that is not a HF tokenizer.
    """
    inner = getattr(obj, "tokenizer", None)
    if inner is None:
        return obj
    try:
        from transformers import ProcessorMixin
    except Exception:
        ProcessorMixin = None
    if isinstance(ProcessorMixin, type) and isinstance(obj, ProcessorMixin):
        return inner
    # No transformers (tests, odd installs): unwrap only when the inner object
    # is itself a chat tokenizer and the outer one is not.
    if (callable(getattr(inner, "apply_chat_template", None))
            and not hasattr(obj, "pad_token")):
        return inner
    return obj


# Precision switches that replace 4-bit loading when one of them is on.
OTHER_PRECISIONS = ("load_in_8bit", "load_in_16bit", "load_in_fp8", "full_finetuning")


# unsloth from_pretrained **kwargs (not named parameters, so the signature
# passthrough cannot see them): forwarded as written, never coerced to bool.
# ``float8_training`` is True / a recipe name ("int8", "fp8_lora", ...) and
# ``offload_layers`` an int or "auto".
LOADER_KWARGS_ONLY = ("float8_training", "offload_layers")
# Of those, the ones that need a 16-bit base: unsloth refuses them with 4-bit.
NEEDS_16BIT_BASE = ("float8_training",)


def _is_off(value) -> bool:
    return value is None or value is False or (
        isinstance(value, str) and value.strip().lower() in ("", "false", "0", "no", "off", "none"))


# unsloth 2026.12.5 picks the LoRA base format by the VALUE of these switches
# (there is no load_in_nvfp4 / load_in_mxfp4 key outside the MLX loader).
PRECISION_FORMATS = {
    "load_in_4bit": ("nvfp4", "mxfp4", "nf4"),
    "load_in_8bit": ("int8", "bnb", "bitsandbytes", "llm.int8"),
    "load_in_fp8": ("block",),
}


def precision_value(key: str, value, flag):
    """A precision switch's value: a format name stays a string, the rest is a bool."""
    if isinstance(value, str):
        name = value.strip().lower()
        if name in PRECISION_FORMATS.get(key, ()):
            return name
    return flag(value)


def gguf_load_kwargs(config: dict, flag, backend=None) -> dict:
    """``gguf_file`` / ``gguf_packed`` for unsloth's from_pretrained, refusing
    the combinations unsloth refuses (check_gguf_packed_request,
    refuse_gguf_fast_inference, refuse_gguf_on_mlx) before any download."""
    gguf_file, packed = config.get("gguf_file"), flag(config.get("gguf_packed"))
    if packed and not gguf_file:
        raise ValueError("gguf_packed: true needs gguf_file: <file>.gguf (the GGUF inside model_name).")
    if not gguf_file:
        return {}
    if backend == "mlx":
        raise ValueError("gguf_file does not load on Apple Silicon (MLX reads safetensors only); "
                         "use the safetensors model_name, or train the GGUF on an NVIDIA GPU.")
    refused = [k for k in ("fast_inference",) + (("full_finetuning", "load_in_fp8") if packed else ())
               if flag(config.get(k))]
    if refused:
        raise ValueError(f"gguf_file{' with gguf_packed' if packed else ''} does not support "
                         f"{', '.join(refused)}. Drop {' / '.join(refused)}"
                         f"{', or drop gguf_packed to dequantize to 16-bit' if packed else ''}.")
    return {"gguf_file": gguf_file, **({"gguf_packed": True} if packed else {})}


def gguf_lora_problems(config: dict, flag) -> None:
    """``gguf_lora: true`` exports the adapter itself; refuse what has none or needs a merged GGUF."""
    if not flag(config.get("gguf_lora")):
        return
    if flag(config.get("full_finetuning")):
        raise ValueError("gguf_lora: true exports a LoRA adapter; full_finetuning has none. Drop one.")
    if flag(config.get("ollama_save")):
        raise ValueError("gguf_lora: true writes an adapter GGUF, but ollama_save needs a merged "
                         "model GGUF. Drop ollama_save, or gguf_lora.")


def accepted_params(func, *, include_parent_init=False) -> frozenset:
    """Named parameters of ``func`` (empty when it only takes *args/**kwargs).

    For a known forwarding class, ``include_parent_init`` inspects each
    constructor along its MRO until it reaches one without ``**kwargs``.
    """
    import inspect

    def named(f):
        try:
            params = list(inspect.signature(f).parameters.values())
        except (TypeError, ValueError):
            return set(), False
        names = {p.name for p in params
                 if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
        return names, any(p.kind is p.VAR_KEYWORD for p in params)

    if not include_parent_init or not inspect.isclass(func):
        return frozenset(named(func)[0])
    names = set()
    for klass in func.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None or klass is object:
            continue
        found, forwards = named(init)
        names |= found - {"self"}
        if not forwards:
            break
    return frozenset(names)


def warmup_kwargs(args_cls, ratio) -> dict:
    """The warmup setting for ``args_cls`` given a warmup ratio.

    transformers 5 removed ``warmup_ratio`` from ``TrainingArguments`` (and so
    from every config built on it); there a ``warmup_steps`` value below 1 is
    read as a ratio. Older versions keep ``warmup_ratio``.
    """
    if ratio is None:
        return {}
    accepted = accepted_params(args_cls, include_parent_init=True)
    name = "warmup_ratio" if "warmup_ratio" in accepted or not accepted else "warmup_steps"
    return {name: float(ratio)}


def passthrough_kwargs(config: dict, func, mapping_key: str, already: dict) -> dict:
    """Extra keyword arguments for an unsloth call, read from the config.

    Two sources, so a new unsloth option needs no code change here:
    any top-level config key that ``func`` names as a parameter (unsloth's own
    name, so its meaning is unsloth's), and the free-form ``mapping_key``
    mapping (``model_kwargs:`` / ``peft_kwargs:``), which always wins. Keys the
    trainer already set are left alone unless the mapping names them.
    """
    out = {}
    for name in accepted_params(func):
        if name in config and name not in already and config[name] is not None:
            out[name] = config[name]
    extra = config.get(mapping_key) or {}
    if not isinstance(extra, dict):
        raise ValueError(f"{mapping_key} must be a mapping of keyword arguments.")
    out.update(extra)
    return out


def default_load_in_4bit(config: dict, flag) -> bool:
    """4-bit stays the default unless another precision was chosen."""
    if config.get("load_in_4bit") is not None:
        return precision_value("load_in_4bit", config["load_in_4bit"], flag)
    if any(not _is_off(config.get(k)) for k in NEEDS_16BIT_BASE):
        return False
    return not any(precision_value(k, config.get(k), lambda v: flag(v, default=False))
                   for k in OTHER_PRECISIONS)


def moe_four_bit(config: dict, load_kwargs: dict, is_moe: bool) -> None:
    """MoE checkpoints train as 16-bit LoRA unless the user asked for 4-bit themselves.

    unsloth swaps its own MoE bnb-4bit repos for the 16-bit ones (loader_utils.py:66,
    "HF loads MoEs too slowly"), so the 4-bit that came from the default is dropped."""
    if not is_moe or not load_kwargs.get("load_in_4bit"):
        return
    extra = config.get("model_kwargs") or {}
    if config.get("load_in_4bit") is not None or (isinstance(extra, dict)
                                                   and extra.get("load_in_4bit") is not None):
        print("WARNING: load_in_4bit on a mixture-of-experts model is slow to load and "
              "unsloth prefers 16-bit LoRA for it; keeping 4-bit because you set it.")
        return
    load_kwargs["load_in_4bit"] = False
    print("NOTE: mixture-of-experts model: training 16-bit LoRA instead of the 4-bit "
          "default. Set load_in_4bit: true to force 4-bit.")


# Qwen4's chat encoder (encoding_qwen4.py, unsloth 2026.12.5) takes exactly these efforts.
QWEN4_REASONING_EFFORTS = ("xhigh", "high", "low", "off")
_QWEN4_RE = re.compile(r"(?<![a-z0-9])qwen-?4(?![0-9.])", re.IGNORECASE)


def _check_qwen4_thinking(config: dict, out: dict) -> None:
    """Refuse what Qwen4's encoder refuses, before training starts. Unset effort means ``high``
    and past thinking is kept (preserve_thinking defaults on); ``enable_thinking: false`` alone means ``off``."""
    if not _QWEN4_RE.search(str(config.get("model_name") or config.get("model") or "")):
        return
    effort = out.get("reasoning_effort")
    if effort is None:
        return
    if effort not in QWEN4_REASONING_EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort {effort!r} for Qwen4. "
                         f"Allowed: {', '.join(QWEN4_REASONING_EFFORTS)}. "
                         "Unset means high, with thinking kept.")
    thinking = out.get("enable_thinking")
    if (thinking is False and effort != "off") or (thinking is True and effort == "off"):
        raise ValueError(f"Conflicting settings for Qwen4: enable_thinking={thinking} with "
                         f"reasoning_effort={effort!r}. Use reasoning_effort: off, or drop enable_thinking.")


# Inkling 2's chat_template.jinja: effort_map keys, or a number in [0.0, 0.99]; unset is 0.9.
INKLING_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_INKLING_RE = re.compile(r"(?<![a-z0-9])inkling-?2(?![0-9.])", re.IGNORECASE)


def _check_inkling_effort(config: dict, out: dict) -> None:
    """Refuse the reasoning_effort values Inkling 2's template raises on, before training."""
    if not _INKLING_RE.search(str(config.get("model_name") or config.get("model") or "")):
        return
    effort = out.get("reasoning_effort")
    if effort is None:
        return
    number = isinstance(effort, (int, float)) and not isinstance(effort, bool)
    if (isinstance(effort, str) and effort.strip() in INKLING_REASONING_EFFORTS) or (
            number and 0.0 <= effort <= 0.99):
        return
    raise ValueError(f"Unsupported reasoning_effort {effort!r} for Inkling 2. Allowed: "
                     f"{', '.join(INKLING_REASONING_EFFORTS)}, or a number from 0.0 to 0.99. "
                     "Unset means 0.9 (high).")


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
    _check_qwen4_thinking(config, out)
    _check_inkling_effort(config, out)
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
    if not isinstance(PreTrainedTokenizerBase, type) or not isinstance(tok, PreTrainedTokenizerBase):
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


_U1, _A1, _U2, _A2 = "PRAISON_U1_q", "PRAISON_A1_q", "PRAISON_U2_q", "PRAISON_A2_q"


def _leading_special(text: str, specials):
    text = text.lstrip()
    for name in specials:
        if text.startswith(name):
            return name
    return None


def _strip_closers(segment: str, closers) -> str:
    """Drop the tokens that close the previous turn (and whitespace) from the
    start of ``segment``, leaving the opening marker of the next turn."""
    seg = segment.lstrip()
    changed = True
    while changed:
        changed = False
        for name in closers:
            if seg.startswith(name) and seg[len(name):].strip():
                seg = seg[len(name):].lstrip("\n ")
                changed = True
    return seg


def _common_prefix(a: str, b: str) -> str:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return a[:n]


def derive_response_markers(tok, template_kwargs: dict | None = None):
    """(instruction_part, response_part) read off the tokenizer's own template.

    Renders a two-exchange chat and a generation prompt through the real
    template, then takes the text that opens a user turn and the text that
    opens an assistant turn. Works for any family (ChatML, Llama 3, Gemma,
    Phi-4, harmony, Mistral...) without a per-model table. None when the
    template cannot render the probe or the markers are not usable.
    """
    kwargs = dict(template_kwargs or {})
    chat = [{"role": "user", "content": _U1}, {"role": "assistant", "content": _A1},
            {"role": "user", "content": _U2}, {"role": "assistant", "content": _A2}]
    try:
        full = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=False, **kwargs)
        gen = tok.apply_chat_template(chat[:1], tokenize=False, add_generation_prompt=True, **kwargs)
    except Exception as exc:
        logger.debug("response-marker probe failed: %s", exc)
        return None
    if isinstance(full, list):
        full = full[0] if full else ""
    if isinstance(gen, list):
        gen = gen[0] if gen else ""
    if not all(isinstance(t, str) for t in (full, gen)):
        return None
    pos = [full.find(m) for m in (_U1, _A1, _U2, _A2)]
    if -1 in pos or pos != sorted(pos) or _U1 not in gen:
        return None
    specials = _special_tokens(tok)
    # Closers: the special token right after each turn's text (end-of-turn,
    # eos...), plus a per-turn bos. Read from the render, not from a table.
    closers = set()
    for marker, at in ((_U1, pos[0]), (_A1, pos[1]), (_U2, pos[2]), (_A2, pos[3])):
        tok_after = _leading_special(full[at + len(marker):], specials)
        if tok_after:
            closers.add(tok_after)
    bos = getattr(tok, "bos_token", None)
    if isinstance(bos, str) and bos:
        closers.add(bos)
    closers = sorted(closers, key=len, reverse=True)
    instruction = _strip_closers(full[pos[1] + len(_A1):pos[2]], closers)
    # The assistant opener as a generation prompt and as rendered history can
    # differ (thinking templates add <think></think> to one of them); the
    # shared part is what every assistant turn starts with.
    r_hist = _strip_closers(full[pos[0] + len(_U1):pos[1]], closers)
    r_gen = _strip_closers(gen[gen.find(_U1) + len(_U1):], closers)
    response = _common_prefix(r_hist, r_gen) if r_gen else r_hist
    if not instruction.strip() or not response.strip() or instruction == response:
        return None
    if full.count(response) < 2 or full.count(instruction) < 1:
        return None
    return instruction, response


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
    return (
        f"The installed transformers ({have}) does not know model_type '{model_type}', "
        f"so this checkpoint needs a newer transformers. unsloth pins an older one, so "
        f"upgrade it after installing unsloth: pip install -U transformers --no-deps")


# Names that hold credentials. Matched on the key's last "_" part (token,
# key, secret, password) EXCEPT the tokenizer's special-token names, which
# are vocabulary, not secrets (eos_token, pad_token...).
_SECRET_PARTS = ("token", "key", "secret", "password")
_NOT_SECRET = frozenset({"eos_token", "pad_token", "bos_token", "unk_token", "sep_token",
                         "cls_token", "mask_token", "max_new_tokens", "num_tokens"})


def _is_secret_key(key) -> bool:
    k = str(key).lower()
    if k in _NOT_SECRET or k.endswith("_token_id") or "tokens" in k:
        return False
    return k.rsplit("_", 1)[-1] in _SECRET_PARTS or k.endswith(_SECRET_PARTS)


def redact_config(config):
    """A copy of ``config`` with token/key/secret/password values masked."""
    if isinstance(config, dict):
        return {k: ("***" if v and _is_secret_key(k) else redact_config(v))
                for k, v in config.items()}
    if isinstance(config, list):
        return [redact_config(v) for v in config]
    return config


def debug_enabled() -> bool:
    return os.environ.get("PRAISON_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")


_ANSWER_PROBE = "⁣praisonai-answer-probe⁣"


def assistant_prefix(tok, messages, template_kwargs: dict | None = None) -> str:
    """Text a chat template writes before the answer in a finished chat but
    not in its generation prompt (Qwen3: an empty ``<think></think>`` block).

    Training renders finished chats, so the model learns to answer after this
    text; generation must start after it too, or the model spends its first
    tokens writing it. Empty when the two renders agree or cannot be read.
    """
    kwargs = dict(template_kwargs or {})
    try:
        gen = tok.apply_chat_template(list(messages), tokenize=False,
                                      add_generation_prompt=True, **kwargs)
        full = tok.apply_chat_template(
            list(messages) + [{"role": "assistant", "content": _ANSWER_PROBE}],
            tokenize=False, add_generation_prompt=False, **kwargs)
    except Exception as exc:
        logger.debug("assistant-prefix probe failed: %s", exc)
        return ""
    if not (isinstance(gen, str) and isinstance(full, str)) or _ANSWER_PROBE not in full:
        return ""
    head = full.split(_ANSWER_PROBE, 1)[0]
    return head[len(gen):] if head.startswith(gen) else ""


class TrainedPromptTokenizer:
    """A tokenizer whose generation prompt ends where training's answers begin
    (see :func:`assistant_prefix`). Everything else is the wrapped tokenizer."""

    def __init__(self, tok):
        self._tok = tok

    def __getattr__(self, name):
        return getattr(self._tok, name)

    def __call__(self, *args, **kwargs):
        return self._tok(*args, **kwargs)

    def apply_chat_template(self, messages, *args, **kwargs):
        out = self._tok.apply_chat_template(messages, *args, **kwargs)
        if kwargs.get("add_generation_prompt") and kwargs.get("tokenize") is False \
                and isinstance(out, str):
            extra = {k: v for k, v in kwargs.items()
                     if k not in ("tokenize", "add_generation_prompt")}
            out += assistant_prefix(self._tok, messages, extra)
        return out
