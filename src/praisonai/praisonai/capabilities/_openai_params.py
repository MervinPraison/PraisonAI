"""Request parameters GPT-6 Luna needs when litellm is called directly.

``praisonaiagents.llm`` already normalises its own requests. These helpers cover
the few places that call litellm themselves. Every other model keeps the
parameters it was given, and a custom endpoint receives the caller's
values, with reasoning off unless the caller chose an effort.
"""

import os
import sys
from typing import Any, Dict, Tuple
from urllib.parse import urlsplit

_LUNA = "gpt-6-luna"
_LUNA_ROUTE = f"openai/{_LUNA}"
# OpenAI refuses these unless reasoning is off. LiteLLM releases that do not know
# the model refuse them too, so they travel in ``extra_body``.
_SAMPLING_PARAMS = ("temperature", "top_p", "logprobs", "top_logprobs")
# Refused at every effort. The core drops them for this model too.
_REFUSED_PARAMS = ("presence_penalty", "frequency_penalty", "logit_bias", "stop")


def is_openai_luna(model: Any) -> bool:
    """True for GPT-6 Luna on the OpenAI route."""
    return model in (_LUNA, _LUNA_ROUTE)


def _is_openai_endpoint(options: Dict[str, Any]) -> bool:
    # LiteLLM's APIs differ in which alias wins, so one custom URL is enough.
    bases = [options[key] for key in ("base_url", "api_base") if options.get(key)] or [
        getattr(sys.modules.get("litellm"), "api_base", None)
        or os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
        or "https://api.openai.com/v1"
    ]
    hosts = [urlsplit(str(base)).hostname or "" for base in bases]
    return all(host == "api.openai.com" or host.endswith(".api.openai.com") for host in hosts)


def _with_luna_route(options: Dict[str, Any]) -> Dict[str, Any]:
    # LiteLLM cannot place the bare name when its bundled model map predates it.
    if options.get("custom_llm_provider") is None:
        return {**options, "model": _LUNA_ROUTE}
    return dict(options)


def core_llm_options(model: str) -> Tuple[str, Dict[str, Any]]:
    """Model id and request options for a short answer through the core ``LLM``.

    The prefix lets LiteLLM releases whose bundled map predates the model route
    it. Reasoning is off on OpenAI because the output limit would pay for it.
    """
    if not is_openai_luna(model):
        return model, {}
    return _LUNA_ROUTE, {"reasoning_effort": "none"} if _is_openai_endpoint({}) else {}


def _for_custom_endpoint(options: Dict[str, Any]) -> Dict[str, Any]:
    """Send the caller's values as they are, with reasoning off unless they chose an effort.

    A custom server decides what it accepts, but LiteLLM applies OpenAI's rules
    to the model name and raises before sending. ``extra_body`` passes it by.
    A gateway that forwards to OpenAI needs reasoning off for the same reasons
    as OpenAI itself; the core sends it to custom servers too.
    """
    moved = {
        name: options.pop(name) for name in (*_SAMPLING_PARAMS, *_REFUSED_PARAMS)
        if options.get(name) is not None and (name, options[name]) != ("temperature", 1.0)
    }
    if not options.get("reasoning_effort"):
        moved["reasoning_effort"] = "none"
    if moved:
        options["extra_body"] = {**moved, **(options.get("extra_body") or {})}
    return options


def _is_luna_request(options: Dict[str, Any]) -> bool:
    return is_openai_luna(options.get("model")) and options.get("custom_llm_provider") in (
        None, "openai",
    )


def prepare_chat_options(options: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``litellm.completion`` options that GPT-6 Luna accepts.

    Luna reasons by default, which blocks tools and sampling parameters and pays
    for hidden reasoning out of the output limit, so reasoning is off unless the
    caller chose an effort.
    """
    if not _is_luna_request(options):
        return options
    options = _with_luna_route(options)
    if not _is_openai_endpoint(options):
        return _for_custom_endpoint(options)

    extra_body = dict(options.get("extra_body") or {})
    effort = options.get("reasoning_effort") or extra_body.get("reasoning_effort")
    if effort is None:
        effort = options["reasoning_effort"] = "none"
    if options.get("reasoning_effort"):
        allowed = list(options.get("allowed_openai_params") or [])
        options["allowed_openai_params"] = list(dict.fromkeys([*allowed, "reasoning_effort"]))

    max_tokens = options.pop("max_tokens", None)
    if max_tokens is not None and options.get("max_completion_tokens") is None:
        options["max_completion_tokens"] = max_tokens

    if options.get("temperature") in (None, 1.0):  # the API default
        options.pop("temperature", None)
    for name in _REFUSED_PARAMS:
        options.pop(name, None)
    for name in _SAMPLING_PARAMS:
        value = options.pop(name, None)
        if value is not None and effort == "none":
            extra_body.setdefault(name, value)
    if extra_body:
        options["extra_body"] = extra_body
    return options


def prepare_responses_options(options: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``litellm.responses`` options that GPT-6 Luna accepts."""
    if not _is_luna_request(options):
        return options
    options = _with_luna_route(options)
    if _is_openai_endpoint(options) and options.get("temperature") in (None, 1.0):
        options.pop("temperature", None)
    return options
