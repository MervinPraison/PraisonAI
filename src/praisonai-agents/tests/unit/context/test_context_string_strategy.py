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


@pytest.mark.parametrize("reply", ["A1 has seven units", None, "  ", TimeoutError("offline")])
def test_agent_summarizer_handles_tool_output(reply):
    from unittest.mock import MagicMock

    from praisonaiagents import Agent
    from praisonaiagents.context.optimizer import SummarizeToolOutputsOptimizer

    agent = Agent(instructions="Check stock", model="gpt-4o", context={"llm_summarize": True})
    client = MagicMock()
    create = client.create_completion
    if isinstance(reply, Exception):
        create.side_effect = reply
    else:
        create.return_value.choices[0].message.content = reply

    raw = "inventory row " * 500 + "A1: 7"
    tool = {"role": "tool", "tool_call_id": "call_1", "content": raw}
    optimizer = SummarizeToolOutputsOptimizer(
        llm_summarize_fn=agent.context_manager._llm_summarize_fn, preserve_recent=0,
    )
    with patch(
        "praisonaiagents.agent.agent._get_llm_functions",
        return_value={"get_openai_client": lambda **kwargs: client},
    ):
        result, stats = optimizer.optimize([tool], target_tokens=100)

    assert result[0]["content"] == (reply if isinstance(reply, str) and reply.strip() else raw)
    assert result[0]["tool_call_id"] == "call_1"
    assert tool["content"] == raw
    assert stats.tool_outputs_summarized == int(result[0]["content"] != raw)
    create.assert_called_once()
    assert "A1: 7" in create.call_args.kwargs["messages"][0]["content"]


def test_smart_context_passes_tool_evidence_to_agent_summarizer():
    from unittest.mock import MagicMock

    from praisonaiagents import Agent

    agent = Agent(
        instructions="Check stock",
        model="gpt-3.5-turbo",
        context={"strategy": "smart", "llm_summarize": True, "keep_recent_turns": 0},
    )
    client = MagicMock()
    client.create_completion.return_value.choices[0].message.content = "A1 has seven units"
    messages = [
        {"role": "user", "content": "How many A1 units?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "stock", "arguments": "{}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "row " * 25000 + "A1: 7"},
    ]
    manager = agent.context_manager
    with patch(
        "praisonaiagents.agent.agent._get_llm_functions",
        return_value={"get_openai_client": lambda **kwargs: client},
    ):
        result = manager.process(messages)
    assert result["optimized"]
    assert result["messages"][-1]["content"] == "A1 has seven units"
    assert result["messages"][-1]["tool_call_id"] == "call_1"


@pytest.mark.parametrize("tool_output", [True, False])
def test_agent_summarizer_uses_openai_client_wrapper(monkeypatch, tool_output):
    from types import SimpleNamespace

    from praisonaiagents import Agent
    from praisonaiagents.config import loader
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.setattr(loader, "get_small_model", lambda **kwargs: "gpt-4o-mini")
    requests = []

    def create(self, **request):
        requests.append(request)
        assert self.api_key == "test-key"
        assert self.base_url == "http://localhost:8080/v1"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="A1 has seven units"))]
        )

    monkeypatch.setattr(OpenAIClient, "create_completion", create)
    agent = Agent(name="test", model="gpt-4o", api_key="test-key", base_url="http://localhost:8080/v1")
    evidence = "A1: 7" if tool_output else [{"role": "user", "content": "A1: 7"}]
    assert agent._create_llm_summarize_fn()(evidence, 100) == "A1 has seven units"
    assert len(requests) == 1
    assert requests[0]["model"] == "gpt-4o-mini"
    assert requests[0]["max_tokens"] == 100
    assert "A1: 7" in requests[0]["messages"][0]["content"]


def test_agent_summarizer_fits_mixed_script_tool_output_to_auxiliary_window(monkeypatch):
    from unittest.mock import MagicMock

    from praisonaiagents import Agent
    from praisonaiagents.config import loader
    from praisonaiagents.context import budgeter
    from praisonaiagents.context.tokens import estimate_messages_tokens

    client = MagicMock()
    client.create_completion.return_value.choices[0].message.content = "A1 has seven units"
    # Support both call forms in this probe so the distinction is the budget.
    client.chat.completions.create = client.create_completion
    monkeypatch.setattr(loader, "get_small_model", lambda **kwargs: "gpt-3.5-turbo")
    monkeypatch.setattr(budgeter, "_litellm_model_info", lambda model: None)
    agent = Agent(name="test", model="gpt-4o")
    summarize = agent._create_llm_summarize_fn()
    raw = "inventory head: " + "row 在📦 " * 25_000 + "A1: 7"
    with patch(
        "praisonaiagents.agent.agent._get_llm_functions",
        return_value={"get_openai_client": lambda *args, **kwargs: client},
    ):
        assert summarize(raw, 100) == "A1 has seven units"
        request = client.create_completion.call_args.kwargs
        assert request["model"] == "gpt-3.5-turbo"
        assert estimate_messages_tokens(request["messages"]) + request["max_tokens"] <= 16_385
        assert summarize(raw, 16_385) == ""

    client.create_completion.assert_called_once()
    prompt = request["messages"][0]["content"]
    assert "inventory head:" in prompt
    assert "A1: 7" in prompt
    assert raw not in prompt



@pytest.mark.parametrize(
    ("base_url", "tool_output"),
    [(None, True), (None, False), ("http://localhost:8080/v1", True)],
    ids=["responses-tool", "responses-history", "compatible-endpoint"],
)
def test_agent_summarizer_disables_storage_on_native_requests(monkeypatch, base_url, tool_output):
    from unittest.mock import MagicMock

    from praisonaiagents import Agent
    from praisonaiagents.config import loader
    from praisonaiagents.llm.openai_client import OpenAIClient

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setattr(loader, "get_small_model", lambda **kwargs: "gpt-4o-mini")
    backend = MagicMock()
    backend.responses.create.return_value = {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "output_text", "text": "summary"}]}],
    }
    backend.chat.completions.create.return_value.choices[0].message.content = "summary"
    client = OpenAIClient(api_key="test-key", base_url=base_url)
    monkeypatch.setattr(client, "_sync_client", backend)
    agent = Agent(name="test", model="gpt-4o", api_key="test-key", base_url=base_url)
    evidence = "A1: 7" if tool_output else [{"role": "tool", "content": "A1: 7"}]

    with patch(
        "praisonaiagents.agent.agent._get_llm_functions",
        return_value={"get_openai_client": lambda **kwargs: client},
    ):
        assert agent._create_llm_summarize_fn()(evidence, 100) == "summary"

    if base_url is None:
        backend.chat.completions.create.assert_not_called()
        backend.responses.create.assert_called_once()
        params = backend.responses.create.call_args.kwargs
        assert params["store"] is False
        assert params["max_output_tokens"] == 100
        assert "A1: 7" in params["input"][0]["content"]
    else:
        backend.responses.create.assert_not_called()
        backend.chat.completions.create.assert_called_once()
        params = backend.chat.completions.create.call_args.kwargs
        assert "store" not in params
        assert params["max_tokens"] == 100
        assert "A1: 7" in params["messages"][0]["content"]
    assert params["model"] == "gpt-4o-mini"
