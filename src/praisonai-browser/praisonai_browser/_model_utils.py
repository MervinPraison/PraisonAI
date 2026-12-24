"""Model capability helpers with fallbacks for older ``praisonaiagents`` installs."""


def is_gpt6_luna_model(model_name: str) -> bool:
    """Return True if *model_name* is a GPT-6 Luna variant.

    Delegates to ``praisonaiagents.llm.model_capabilities.is_gpt6_luna_model``
    when available, falling back to substring matching on ``ImportError``.
    """
    try:
        from praisonaiagents.llm.model_capabilities import (
            is_gpt6_luna_model as _is_gpt6_luna_model,
        )
    except ImportError:
        if not model_name or not isinstance(model_name, str):
            return False
        return "gpt-6-luna" in model_name.lower()
    return _is_gpt6_luna_model(model_name)


def completion_limit_kwargs(model_name: str, limit: int) -> dict:
    """Output-limit parameters for a direct ``litellm.completion`` call.

    ``max_completion_tokens`` also pays for hidden reasoning, and gpt-6-luna
    reasons by default, so a small limit could return an empty answer. Luna is
    therefore asked not to reason. Other models get only their limit.
    """
    if is_gpt6_luna_model(model_name):
        return {
            "max_completion_tokens": limit,
            "reasoning_effort": "none",
            "allowed_openai_params": ["reasoning_effort"],
        }
    if is_reasoning_model(model_name):
        return {"max_completion_tokens": limit}
    return {"max_tokens": limit}


def is_reasoning_model(model_name: str) -> bool:
    """Return True if *model_name* requires ``max_completion_tokens``.

    Checks OpenAI reasoning/GPT-5/GPT-6 prefixes first (so ``gpt-6-luna`` is
    handled even on older ``praisonaiagents`` installs), then delegates to
    ``praisonaiagents.llm.model_capabilities.is_reasoning_model`` if available.
    """
    if not model_name or not isinstance(model_name, str):
        return False
    bare = model_name.split("/")[-1].lower()
    if bare.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6")):
        return True
    try:
        from praisonaiagents.llm.model_capabilities import (
            is_reasoning_model as _is_reasoning_model,
        )
    except ImportError:
        return False
    return _is_reasoning_model(model_name)
