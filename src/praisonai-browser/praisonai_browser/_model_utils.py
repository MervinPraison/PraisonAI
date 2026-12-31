"""Model capability helpers."""

from praisonaiagents.llm.model_capabilities import is_gpt6_luna_model, is_reasoning_model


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
