"""tool_timeout and tool_retry_policy of an agents file, and what the command line may change."""

import logging
import sys

import pytest

from praisonai.agents_generator import AgentsGenerator
from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter

FILE_POLICY = {"max_attempts": 7, "delay": 0.05}


def _cli_config(monkeypatch, *flags):
    """What the command line hands to the generator for ``praisonai agents.yaml <flags>``."""
    from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
    from praisonai_code.cli.legacy.praison_ai import PraisonAI

    monkeypatch.setattr(sys, "argv", ["praisonai", "agents.yaml", *flags])
    app = PraisonAI()
    app.args = build_argument_parser(in_test_env=False)[0]
    return app._extract_cli_config_for_yaml()


def _settings(cli_config, section="roles", **agent):
    """The tool timeout and the retry policy that each agent of the file gets."""
    generator = AgentsGenerator("agents.yaml", "praisonai", [{"model": "m"}], cli_config=cli_config)
    config = {section: {"a": dict(agent), "b": {}}}
    generator._merge_cli_config(config, cli_config)
    result = {}
    for name, details in config[section].items():
        kwargs = {}
        PraisonAIAdapter._translate_tool_planning_web(details, kwargs, {}, name)
        policy = kwargs["tool_config"].retry_policy if kwargs else None
        result[name] = (generator.resolve_agent_tool_timeout(name, config),
                        policy and (policy.max_attempts, policy.initial_delay_ms))
    return result, generator._resolve_uniform_tool_timeout(config)


@pytest.mark.parametrize("section", ["roles", "agents"])
def test_the_file_wins_over_parser_defaults(monkeypatch, section):
    settings, shared = _settings(_cli_config(monkeypatch), section, tool_timeout=300, tool_retry_policy=FILE_POLICY)

    assert settings["a"] == (300, (7, 50))
    assert settings["b"] == (60, None)  # declares nothing: only the default limit
    assert shared is None  # the two agents have different limits


@pytest.mark.parametrize("quoted, limit", [("300", 300), ("0", 0), ("0.5", 0.5)])
def test_a_quoted_limit_counts(monkeypatch, quoted, limit):
    settings, _ = _settings(_cli_config(monkeypatch), tool_timeout=quoted)

    assert settings["a"][0] == limit


def test_the_defaults_apply_to_a_file_without_settings(monkeypatch):
    settings, shared = _settings(_cli_config(monkeypatch))

    assert settings == {"a": (60, None), "b": (60, None)}
    assert shared == 60


@pytest.mark.parametrize("flags, expected", [
    (("--tool-timeout", "5"), (5, (7, 50))),
    (("--tool-timeout", "60"), (60, (7, 50))),  # typed, although it is the default
    (("--tool-retry-attempts", "2"), (300, (2, 50))),
    (("--tool-retry-attempts", "3"), (300, (3, 50))),
])
def test_a_typed_option_wins_over_the_file(monkeypatch, flags, expected):
    settings, _ = _settings(_cli_config(monkeypatch, *flags), tool_timeout=300, tool_retry_policy=FILE_POLICY)

    assert settings["a"] == expected


def test_python_use_without_the_parser():
    from praisonai_code.cli.legacy.praison_ai import PraisonAI

    app = PraisonAI()
    app.args = type("Args", (), {})()
    settings, _ = _settings(app._extract_cli_config_for_yaml(), tool_timeout=300, tool_retry_policy=FILE_POLICY)

    assert settings["a"] == (300, (7, 50))


def test_a_value_given_in_python_still_wins():
    settings, shared = _settings({"tool_timeout": 60}, tool_timeout=300)

    assert settings["a"][0] == 60 and shared == 60


@pytest.mark.parametrize("policy, warned", [
    ({"max_attempts": 7, "initial_delay_ms": 50, "jitter": True}, True), (FILE_POLICY, False)])
def test_an_unknown_key_is_named(caplog, policy, warned):
    with caplog.at_level(logging.WARNING):
        PraisonAIAdapter._translate_tool_planning_web({"tool_retry_policy": policy}, {}, {}, "researcher")

    text = "\n".join(r.getMessage() for r in caplog.records)
    assert ("'initial_delay_ms', 'jitter'" in text and "delay and max_delay are in seconds" in text) is warned
