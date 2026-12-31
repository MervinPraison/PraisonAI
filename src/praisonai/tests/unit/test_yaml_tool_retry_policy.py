"""The tool retry policy an agent has in YAML is the one it runs with, unless a flag says otherwise."""

import sys
from types import SimpleNamespace

import pytest

YAML = """
framework: praisonai
topic: t
{section}:
  own:
    role: Own
    goal: G
    backstory: B
    tool_retry_policy: {{max_attempts: 7, delay: 0.5, max_delay: 20, retry_on: [timeout]}}
    tasks: {{t1: {{description: d, expected_output: e}}}}
  limited:
    role: Limited
    goal: G
    backstory: B
    max_retry_limit: 5
    tasks: {{t2: {{description: d, expected_output: e}}}}
  plain:
    role: Plain
    goal: G
    backstory: B
    tasks: {{t3: {{description: d, expected_output: e}}}}
"""
ALL = {"timeout", "rate_limit", "connection_error"}


@pytest.mark.parametrize("section", ["roles", "agents"])
@pytest.mark.parametrize("argv,own,limited,plain", [
    ([], (7, 500, 2.0, 20000, {"timeout"}), 6, (3, 1000, 2.0, 60000, ALL)),
    # A flag for the delay leaves the attempts of each agent alone.
    (["--tool-retry-delay", "250"], (7, 250, 2.0, 20000, {"timeout"}), 6, (3, 250, 2.0, 60000, ALL)),
    # A flag at its default value is still a choice of the user.
    (["--tool-retry-attempts", "3"], (3, 500, 2.0, 20000, {"timeout"}), 3, (3, 1000, 2.0, 60000, ALL)),
    (["--tool-retry-attempts", "1"], (1, 500, 2.0, 20000, {"timeout"}), 1, (1, 1000, 2.0, 60000, ALL)),
    (["--tool-retry-attempts", "5", "--tool-retry-delay", "250", "--tool-retry-backoff", "3",
      "--tool-retry-on", "timeout, rate_limit"],
     (5, 250, 3.0, 20000, {"timeout", "rate_limit"}), 5, (5, 250, 3.0, 60000, {"timeout", "rate_limit"})),
    # An empty list of error types is a choice too, and not the default list.
    (["--tool-retry-on", ""], (7, 500, 2.0, 20000, set()), 6, (3, 1000, 2.0, 60000, set())),
])
def test_yaml_policy_survives_the_run(tmp_path, monkeypatch, section, argv, own, limited, plain):
    """``PraisonAI(agent_file=...).run()``, up to the start of the team."""
    from praisonai.cli.main import PraisonAI
    from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
    from praisonaiagents import AgentTeam

    agent_file = tmp_path / "agents.yaml"
    agent_file.write_text(YAML.format(section=section), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(sys, "argv", ["praisonai", *argv])
    args = build_argument_parser(in_test_env=False)[0]
    policies = {}

    async def astart(team, *a, **k):
        for agent in team.agents:
            policy = agent._effective_tool_retry_policy("any")
            policies[agent.name] = (policy.max_attempts, policy.initial_delay_ms, policy.backoff_factor,
                                    policy.max_delay_ms, set(policy.retry_on))
        raise RuntimeError("started")

    monkeypatch.setattr(AgentTeam, "astart", astart)
    app = PraisonAI(agent_file=str(agent_file))
    monkeypatch.setattr(app, "parse_args", lambda: args)
    with pytest.raises(RuntimeError, match="started"):
        app.run()

    assert policies["Own"] == own
    assert policies["Limited"][0] == limited
    assert policies["Plain"] == plain


@pytest.mark.parametrize("args,expected", [
    ({}, None),
    ({"tool_retry_attempts": 3, "tool_retry_delay": 1000}, None),
    ({"tool_retry_attempts": 5, "tool_retry_delay": 1000}, {"max_attempts": 5}),
])
def test_args_from_another_parser(args, expected):
    """``praisonai run`` builds its own args, without the retry flags or the parser's marker."""
    from praisonai_code.cli.legacy.praison_ai import PraisonAI

    cli = object.__new__(PraisonAI)
    cli.args = SimpleNamespace(**args)
    assert cli._extract_cli_config_for_yaml().get("tool_retry_policy") == expected


@pytest.mark.parametrize("details,attempts", [
    ({"max_retry_limit": 5}, 6),
    ({"execution": {"max_retry_limit": 0}}, 1),
    ({"execution": "fast"}, 2),
    ({"max_iter": 4}, 3),
    ({}, 3),
])
def test_a_policy_without_attempts_keeps_the_agents_own_limit(details, attempts):
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter

    kwargs = {}
    PraisonAIAdapter._translate_execution(details, kwargs)
    PraisonAIAdapter._translate_tool_planning_web({"tool_retry_policy": {"delay": 0.5}}, kwargs, {}, "r")
    assert kwargs["tool_config"].retry_policy.max_attempts == attempts


@pytest.mark.parametrize("retry_on,expected", [([], set()), (None, ALL)])
def test_empty_retry_on_in_yaml_is_kept_beside_a_flag(retry_on, expected):
    from praisonai.agents_generator import AgentsGenerator
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter

    generator = AgentsGenerator(agent_file="a.yaml", framework="praisonai", config_list=[], agent_yaml="{}")
    config = {"roles": {"r": {"tool_retry_policy": {"retry_on": retry_on}}}}
    generator._merge_cli_config(config, {"tool_retry_policy": {"delay": 0.25}})
    kwargs = {}
    PraisonAIAdapter._translate_tool_planning_web(config["roles"]["r"], kwargs, {}, "r")
    policy = kwargs["tool_config"].retry_policy
    assert (policy.initial_delay_ms, policy.retry_on) == (250, expected)


def test_a_policy_object_of_a_caller_still_replaces_the_yaml_policy():
    from praisonai.agents_generator import AgentsGenerator
    from praisonaiagents.tools.retry import RetryPolicy

    generator = AgentsGenerator(agent_file="a.yaml", framework="praisonai", config_list=[], agent_yaml="{}")
    config = {"roles": {"r": {"tool_retry_policy": {"max_attempts": 7, "delay": 0.5}}}}
    generator._merge_cli_config(config, {"tool_retry_policy": RetryPolicy(max_attempts=2)})
    policy = config["roles"]["r"]["tool_retry_policy"]
    assert (policy["max_attempts"], policy["delay"]) == (2, 1.0)


@pytest.mark.parametrize("details,attempts", [
    ({"max_retry_limit": 5}, 6),
    ({"execution": {"max_retry_limit": 0}}, 1),
    ({"execution": "fast"}, 2),
    ({}, 3),
])
def test_recipe_agent_tool_retry_policy_honors_max_retry_limit(details, attempts):
    from praisonai.recipe.core import _build_agent_from_config

    agent, _ = _build_agent_from_config(
        {"name": "r", "model": "gpt-4o-mini", "tool_retry_policy": {"delay": 0.5}, **details},
        tool_registry=None,
        output_mode="silent",
        workflow_config={},
    )
    assert agent._tool_retry_policy.max_attempts == attempts
