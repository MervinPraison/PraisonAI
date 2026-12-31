"""One rule for the ``llm=`` / ``model=`` alias pair.

They name the same thing, but every class used to resolve a call that passed
both differently: ``Agent`` let ``model=`` win, the media agents let ``llm=``
win, ``CodeAgent`` dropped ``model=`` into ``**kwargs``, and the containers
raised ``TypeError`` for an unknown keyword. Passing both is now refused
everywhere with one directed message.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Tuple


def resolve_model_alias(llm: Any, model: Any, owner: str) -> Optional[Any]:
    """Return the single model selection from the ``llm=``/``model=`` pair.

    Raises:
        TypeError: if both were given. Guessing a winner silently changes
            which vendor is billed.
    """
    if llm is not None and model is not None:
        raise TypeError(
            f"{owner}() received both llm= and model=. They are the same "
            f"parameter, so passing both is ambiguous. Pass only one; "
            f"model= is the canonical name (llm= is a deprecated alias)."
        )
    return model if model is not None else llm


def resolve_model_name(llm: Any, model: Any, owner: str) -> Optional[Any]:
    """``resolve_model_alias`` plus LLMConfig unwrapping to a model string.

    For classes that store a bare model name and take their own base_url=/
    api_key=, where an LLMConfig would otherwise reach litellm as ``model=``.
    """
    chosen = resolve_model_alias(llm, model, owner)
    from ..config import LLMConfig
    return chosen.model if isinstance(chosen, LLMConfig) else chosen


def resolve_model_connection(
    llm: Any, model: Any, owner: str, base_url: Optional[str] = None, api_key: Optional[str] = None,
    also_reads: Tuple[str, ...] = (),
) -> Tuple[Any, Optional[str], Optional[str]]:
    """``(model name, base_url, api_key)`` of a model given by name, dict, LLMConfig or model object.

    The dict is the one ``Agent`` takes: ``{"model", "base_url" (or "api_base"), "api_key"}``.
    *base_url* and *api_key* are the owner's own arguments and win over it.
    *also_reads* names the other dict settings that the owner applies itself.
    """
    chosen = resolve_model_alias(llm, model, owner)
    if isinstance(chosen, dict):
        read = chosen.get
        ignored = sorted(set(chosen) - {"model", "base_url", "api_base", "api_key", *also_reads})
        if ignored:  # names only: a value can be a secret
            logging.getLogger(__name__).warning("%s ignores these llm settings: %s", owner, ", ".join(ignored))
    elif chosen is not None and hasattr(chosen, "model"):
        def read(key: str) -> Any:
            return getattr(chosen, key, None)
    else:
        return chosen, base_url, api_key
    return read("model"), base_url or read("base_url") or read("api_base"), api_key or read("api_key")
