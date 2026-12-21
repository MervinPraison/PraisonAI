"""Agent(context=<preset | dict | ContextConfig>) must compact with the configured strategy."""

from unittest.mock import patch

import pytest


def _history():
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for i in range(120):
        msgs.append({"role": "user", "content": f"[u{i}] " + " ".join(f"w{i}_{j}" for j in range(400))})
        msgs.append({"role": "assistant", "content": f"[a{i}] " + " ".join(f"r{i}_{j}" for j in range(400))})
    return msgs


def test_context_config_converts_string_strategy():
    from praisonaiagents.context.models import ContextConfig, OptimizerStrategy

    assert ContextConfig(strategy="truncate").strategy is OptimizerStrategy.TRUNCATE
    assert ContextConfig(strategy=OptimizerStrategy.SMART).strategy is OptimizerStrategy.SMART
    with pytest.raises(ValueError, match="Unknown context strategy"):
        ContextConfig(strategy="bogus")


@pytest.mark.parametrize(
    "ctx, expected",
    [
        ("sliding_window", "sliding_window"),
        ("summarize", "summarize"),
        ("truncate", "truncate"),
        ({"strategy": "truncate"}, "truncate"),
        ({"strategy": "summarize", "keep_recent_turns": 2}, "summarize"),
    ],
)
def test_agent_context_runs_configured_strategy(ctx, expected):
    from praisonaiagents import Agent
    from praisonaiagents.context import manager as manager_mod
    from praisonaiagents.context.models import OptimizerStrategy
    from praisonaiagents.context.tokens import estimate_messages_tokens

    agent = Agent(name="a", instructions="x", llm="gpt-4o", context=ctx)
    cm = agent.context_manager
    assert cm is not None
    assert cm.config.strategy is OptimizerStrategy(expected)

    used = []
    real = manager_mod.get_optimizer

    def spy(strategy, **kwargs):
        used.append(strategy)
        return real(strategy, **kwargs)

    msgs = _history()
    with patch.object(manager_mod, "get_optimizer", side_effect=spy):
        out = cm.process(msgs)["messages"]

    assert used and all(s is OptimizerStrategy(expected) for s in used)
    assert estimate_messages_tokens(out) < estimate_messages_tokens(msgs)


def test_dict_context_keeps_every_field_and_wires_summarizer():
    from praisonaiagents import Agent
    from praisonaiagents.context.models import ContextConfig

    opts = {
        "strategy": "summarize",
        "llm_summarize": True,
        "history_ratio": 0.3,
        "smart_tool_summarize": False,
        "conversation_compaction": True,
        "tool_summarize_limits": {"web_search": 123},
        "tool_output_max": 777,
    }
    from_dict = Agent(name="a", instructions="x", llm="gpt-4o", context=dict(opts)).context_manager
    from_obj = Agent(name="b", instructions="x", llm="gpt-4o", context=ContextConfig(**opts)).context_manager

    for cm in (from_dict, from_obj):
        assert cm.config.llm_summarize is True
        assert cm.config.history_ratio == 0.3
        assert cm.config.smart_tool_summarize is False
        assert cm.config.conversation_compaction is True
        assert cm.config.tool_summarize_limits == {"web_search": 123}
        assert cm.config.default_tool_output_max == 777
        assert cm._llm_summarize_fn is not None
