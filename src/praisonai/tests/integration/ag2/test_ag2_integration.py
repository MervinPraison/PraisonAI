"""Offline coverage of AG2 dispatch through the wrapper and its adapter registry."""

import sys
from importlib.metadata import EntryPoint

import pytest

from praisonai.framework_adapters import registry as registry_module
from praisonai.framework_adapters.autogen_adapter import AG2Adapter

pytestmark = [pytest.mark.integration, pytest.mark.offline]


class ThirdPartyAG2Adapter(AG2Adapter):
    install_hint = "pip install example-ag2-adapter"

    def is_available(self):
        return True

    def run(
        self, config, llm_config, topic, *, tools_dict=None,
        agent_callback=None, task_callback=None, cli_config=None,
    ):
        return f"AG2 processed {topic}"


@pytest.fixture
def agents_file(tmp_path):
    path = tmp_path / "agents.yaml"
    path.write_text(
        "framework: ag2\n"
        "topic: Test\n"
        "roles:\n"
        "  helper:\n"
        "    role: Helper\n"
        "    goal: Help\n"
        "    backstory: A helpful agent\n"
        "    tasks:\n"
        "      help:\n"
        "        description: Help with the task\n"
        "        expected_output: Done\n",
        encoding="utf-8",
    )
    return path


def _generator(agents_file, registry):
    from praisonai.agents_generator import AgentsGenerator

    return AgentsGenerator(
        str(agents_file),
        framework=None,
        config_list=[{"model": "gpt-4o-mini", "api_key": "test"}],
        adapter_registry=registry,
    )


@pytest.mark.parametrize("stub_distribution", [None, "wrapper", "frameworks"])
def test_unimplemented_ag2_reports_alternatives(
    stub_distribution, agents_file, monkeypatch, capsys,
):
    from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
    from praisonai.framework_adapters.validators import assert_framework_available

    registry = registry_module.FrameworkAdapterRegistry(discover_entry_points=False)
    if stub_distribution == "frameworks":
        monkeypatch.setattr(AG2Adapter, "__module__", "praisonai_frameworks.autogen.adapter_ag2")
    if stub_distribution:
        registry.register("ag2", AG2Adapter)
    monkeypatch.setattr(registry_module.FrameworkAdapterRegistry, "default", lambda: registry)

    assert "ag2" not in registry_module.list_framework_choices(include_unavailable=True)
    with pytest.raises(ImportError, match="requires an implemented adapter") as exc:
        assert_framework_available("ag2")
    assert "Registered alternatives: praisonai" in str(exc.value)
    assert "pip install" not in str(exc.value)

    monkeypatch.setattr(sys, "argv", ["praisonai", "--framework", "ag2", str(agents_file)])
    with pytest.raises(SystemExit) as exit_code:
        build_argument_parser(in_test_env=False)
    assert exit_code.value.code == 2
    assert "requires an implemented adapter" in capsys.readouterr().err

    with _generator(agents_file, registry) as generator:
        with pytest.raises(ValueError, match="requires an implemented adapter"):
            generator.generate_crew_and_kickoff()

    registry.register("ag2", ThirdPartyAG2Adapter)
    assert_framework_available("ag2", registry=registry)


def test_third_party_ag2_dispatches_by_entry_point(agents_file, monkeypatch):
    from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser

    group = "praisonai.framework_adapters"
    entry_point = EntryPoint("ag2", f"{__name__}:ThirdPartyAG2Adapter", group)
    monkeypatch.setattr(
        "praisonaiagents.plugins.registry.entry_points",
        lambda *, group: [entry_point] if group == entry_point.group else [],
    )
    registry = registry_module.FrameworkAdapterRegistry()
    monkeypatch.setattr(registry_module.FrameworkAdapterRegistry, "default", lambda: registry)

    assert "ag2" in registry_module.list_framework_choices()
    assert "ag2" in registry_module.list_framework_choices(include_unavailable=True)
    monkeypatch.setattr(sys, "argv", ["praisonai", "--framework", "ag2", str(agents_file)])
    args, _, _ = build_argument_parser(in_test_env=False)
    assert args.framework == "ag2"

    with _generator(agents_file, registry) as generator:
        assert generator.generate_crew_and_kickoff() == "AG2 processed Test"


def test_third_party_ag2_keeps_its_dependency_hint(monkeypatch):
    from praisonai.framework_adapters.validators import assert_framework_available

    registry = registry_module.FrameworkAdapterRegistry(discover_entry_points=False)
    registry.register("ag2", ThirdPartyAG2Adapter)
    monkeypatch.setattr(registry_module.FrameworkAdapterRegistry, "default", lambda: registry)
    monkeypatch.setattr(ThirdPartyAG2Adapter, "is_available", lambda self: False)

    with pytest.raises(ImportError, match="pip install example-ag2-adapter"):
        assert_framework_available("ag2")
