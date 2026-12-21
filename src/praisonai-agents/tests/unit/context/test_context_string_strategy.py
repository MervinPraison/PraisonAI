"""Agent(context=<preset | dict | ContextConfig>) must compact with the configured strategy."""

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def _isolate_agent_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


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

@pytest.mark.parametrize("as_dict", [True, False])
def test_context_copy_preserves_legacy_budget_and_isolates_agents(as_dict):
    from praisonaiagents import Agent
    from praisonaiagents.context import ManagerConfig

    opts = {
        "tool_output_max": 777,
        "default_tool_output_max": 456,
        "monitor_enabled": True,
        "tool_budgets": {},
    }
    context = opts if as_dict else ManagerConfig(**opts)
    first = Agent(instructions="First", context=context).context_manager
    second = Agent(instructions="Second", context=context).context_manager

    assert first.config.monitor_enabled is True
    assert first.get_tool_budget("example") == second.get_tool_budget("example") == 456
    first.set_tool_budget("example", max_tokens=123)
    assert first.get_tool_budget("example") == 123
    assert second.get_tool_budget("example") == 456
    assert opts["tool_budgets"] == {}


def test_invalid_dict_context_strategy_raises_on_first_use():
    from praisonaiagents import Agent

    agent = Agent(instructions="Test", context={"strategy": "bogus"})
    with pytest.raises(ValueError, match="Unknown context strategy 'bogus'"):
        _ = agent.context_manager


@pytest.mark.parametrize("strategy", ["truncate", "bogus"])
def test_yaml_context_strategy(strategy, monkeypatch):
    from praisonaiagents import Agent
    from praisonaiagents.context import OptimizerStrategy
    from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

    parser = YAMLWorkflowParser()
    source = f"""
    name: Context test
    context:
      strategy: {strategy}
      max_tool_output_tokens: 777
    agents:
      writer:
        instructions: Draft a note.
    steps:
      - agent: writer
        action: Draft a note.
    """
    if strategy == "bogus":
        with pytest.raises(ValueError, match="Unknown context strategy 'bogus'"):
            parser.parse_string(source)
    else:
        seen = []

        def chat(agent, *_args, **_kwargs):
            manager = agent.context_manager
            seen.append((manager.config.strategy, manager.get_tool_budget("example")))
            return "Done"

        monkeypatch.setattr(Agent, "chat", chat)
        parser.parse_string(source).run()
        assert seen == [(OptimizerStrategy.TRUNCATE, 777)]
