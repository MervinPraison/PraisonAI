"""Wrapper defaults follow the core SDK model without making live calls."""

from argparse import Namespace
from types import SimpleNamespace

from praisonaiagents.llm.model_providers import DEFAULT_MODEL


def test_managed_local_default_and_explicit_model(monkeypatch):
    import praisonaiagents
    from praisonai.integrations.managed_local import LocalManagedAgent, LocalManagedConfig

    captured = []
    monkeypatch.setattr(praisonaiagents, "Agent", lambda **kwargs: captured.append(kwargs) or object())

    assert LocalManagedConfig().model == DEFAULT_MODEL
    managed = LocalManagedAgent(provider="ollama")
    monkeypatch.setattr(managed, "_resolve_tools", lambda: [])
    managed._ensure_agent()
    assert captured[-1]["llm"] == f"ollama/{DEFAULT_MODEL}"

    for provider, expected in (
        ("ollama", f"ollama/{DEFAULT_MODEL}"),
        ("gemini", f"gemini/{DEFAULT_MODEL}"),
        ("openai", DEFAULT_MODEL),
    ):
        unset = LocalManagedAgent(provider=provider, config={"model": None})
        assert unset._resolve_model() == expected

    assert LocalManagedAgent(config={"model": ""})._resolve_model() == ""
    explicit = LocalManagedAgent(config={"model": "custom-model"})
    assert explicit._resolve_model() == "custom-model"


def test_acp_default_and_explicit_model(monkeypatch, tmp_path):
    import praisonaiagents
    from praisonai.acp import server as server_module
    from praisonai.acp.config import ACPConfig

    captured = []
    monkeypatch.setattr(server_module, "SessionStore", lambda: object())
    monkeypatch.setattr(praisonaiagents, "Agent", lambda **kwargs: captured.append(kwargs) or object())

    for configured, expected in ((None, DEFAULT_MODEL), ("custom-model", "custom-model")):
        server = server_module.ACPServer(ACPConfig(model=configured, workspace=tmp_path))
        monkeypatch.setattr(server, "_load_workspace_tools", lambda _workspace: [])
        server._get_agent()
        assert captured[-1]["model"] == expected


def test_workflow_default_and_explicit_model(monkeypatch):
    import praisonaiagents
    from praisonai.integration.bridges.workflows_service import run_workflow

    captured = []

    class FakeFlow:
        def __init__(self, **_kwargs):
            pass

        def run(self, text):
            return text

    monkeypatch.setattr(praisonaiagents, "Agent", lambda **kwargs: captured.append(kwargs) or object())
    monkeypatch.setattr(praisonaiagents, "AgentFlow", FakeFlow)

    for config, expected in (
        ({"steps": ["do it"]}, DEFAULT_MODEL),
        ({"steps": ["do it"], "model": "custom-model"}, "custom-model"),
    ):
        assert run_workflow("wf", workflow_config=config)["status"] == "completed"
        assert captured[-1]["llm"] == expected


def test_query_rewriter_and_prompt_expander_precedence(monkeypatch):
    import praisonaiagents
    from praisonai.cli.legacy import direct_prompt

    captured = []

    class FakeRewriter:
        def __init__(self, model=DEFAULT_MODEL, **kwargs):
            kwargs["model"] = model
            captured.append(("rewrite", kwargs))

        def rewrite(self, *_args, **_kwargs):
            return SimpleNamespace(primary_query="rewritten")

    class FakeExpander:
        def __init__(self, model=DEFAULT_MODEL, **kwargs):
            kwargs["model"] = model
            captured.append(("expand", kwargs))

        def expand(self, *_args, **_kwargs):
            return SimpleNamespace(expanded_prompt="expanded")

    monkeypatch.setattr(praisonaiagents, "QueryRewriterAgent", FakeRewriter)
    monkeypatch.setattr(praisonaiagents, "PromptExpanderAgent", FakeExpander)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)

    holder = SimpleNamespace(args=Namespace(llm=None))
    direct_prompt._rewrite_query(holder, "query")
    direct_prompt._expand_prompt(holder, "prompt")
    assert [entry[1]["model"] for entry in captured[-2:]] == [DEFAULT_MODEL, DEFAULT_MODEL]

    monkeypatch.setenv("OPENAI_MODEL_NAME", "openai-env-model")
    monkeypatch.setenv("MODEL_NAME", "env-model")
    direct_prompt._rewrite_query(holder, "query")
    assert captured[-1][1]["model"] == "env-model"

    holder.args.llm = "flag-model"
    direct_prompt._expand_prompt(holder, "prompt")
    assert captured[-1][1]["model"] == "flag-model"


def test_external_manager_default_and_environment_model(monkeypatch):
    import praisonaiagents
    from praisonai.cli import PraisonAI
    from praisonai.cli.features import external_agents
    from praisonai.cli.legacy import direct_prompt

    captured = []
    integration = SimpleNamespace(
        is_available=True,
        cli_command="helper",
        as_tool=lambda: lambda: None,
    )
    handler = SimpleNamespace(get_integration=lambda *_args, **_kwargs: integration)
    monkeypatch.setattr(external_agents, "ExternalAgentsHandler", lambda **_kwargs: handler)
    monkeypatch.setattr(direct_prompt, "_availability_flag", lambda _name: True)

    class FakeAgent:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        def start(self, _prompt):
            return "done"

    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    monkeypatch.delenv("MODEL_NAME", raising=False)

    cli = PraisonAI()
    cli.args = Namespace(
        external_agent="helper", external_agent_direct=False, llm=None,
        no_rules=True, no_tools=True, profile=False, workflow=None, verbose=False,
    )
    assert cli.handle_direct_prompt("task") == ""
    assert captured[-1]["llm"] == DEFAULT_MODEL

    monkeypatch.setenv("MODEL_NAME", "env-model")
    assert cli.handle_direct_prompt("task") == ""
    assert captured[-1]["llm"] == "env-model"


def test_framework_adapter_defaults_and_explicit_model(monkeypatch):
    from praisonai.cli.legacy import direct_prompt
    from praisonai.framework_adapters import registry as registry_module

    calls = []

    class Adapter:
        def run(self, _config, llm_config, _prompt, **_kwargs):
            calls.append(llm_config)
            return "done"

    adapter = Adapter()
    registry = SimpleNamespace(pick_default=lambda: "crewai", create=lambda _name: adapter)
    monkeypatch.setattr(registry_module, "get_default_registry", lambda: registry)

    holder = SimpleNamespace(args=Namespace(llm=None), config_list=[])
    assert direct_prompt._run_direct_prompt_via_adapter(holder, "task") == "done"
    assert calls[-1][0]["model"] == DEFAULT_MODEL

    holder.config_list = [{"api_key": "test"}]
    holder.args.llm = "flag-model"
    direct_prompt._run_direct_prompt_via_adapter(holder, "task")
    assert calls[-1][0]["model"] == "flag-model"
