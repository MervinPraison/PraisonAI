"""The YAML validator names the missing package of a tool instead of calling the tool unknown."""

import types

from praisonai.config.validator import ConfigValidator


def test_tool_with_missing_package_is_a_warning():
    resolver = types.SimpleNamespace(
        resolve=lambda name: None,
        _load_errors={"wiki_page": "wikipedia package is not available. Please install it using: pip install wikipedia"},
    )
    validator = ConfigValidator(tool_resolver=resolver)
    agent = types.SimpleNamespace(tools=["wiki_page", "nonsense"], toolsets=None, planning_tools=None)
    config = types.SimpleNamespace(
        agents={"a": agent}, roles=None, tasks=None, tools=None, toolsets=None
    )
    errors, warnings = validator._validate_tools(config, "")
    assert len(warnings) == 1 and "pip install wikipedia" in warnings[0]
    assert len(errors) == 1 and "Unknown tool 'nonsense'" in errors[0]



def test_dependency_lookup_can_translate_legacy_names():
    resolver = types.SimpleNamespace(
        resolve=lambda name: None,
        _load_error_for=lambda name: "pip install wikipedia" if name == "wiki-page" else None,
    )
    validator = ConfigValidator(tool_resolver=resolver)
    agent = types.SimpleNamespace(tools=["wiki-page", "nonsense"], toolsets=None, planning_tools=None)
    config = types.SimpleNamespace(
        agents={"a": agent}, roles=None, tasks=None, tools=None, toolsets=None
    )

    errors, warnings = validator._validate_tools(config, "")
    assert len(warnings) == 1 and "pip install wikipedia" in warnings[0]
    assert len(errors) == 1 and "Unknown tool 'nonsense'" in errors[0]
