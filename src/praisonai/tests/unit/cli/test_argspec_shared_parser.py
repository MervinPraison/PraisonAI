"""Shared permissive CLI parser used by recipe, endpoints and registry handlers."""

import pytest

from praisonai.cli.features._argspec import parse_spec_args
from praisonai.cli.features.endpoints import EndpointsHandler
from praisonai.cli.features.recipe import RecipeHandler
from praisonai.cli.features.registry import RegistryHandler


SPEC = {
    "name": {"positional": True, "default": ""},
    "input": {"short": "-i", "default": None},
    "json": {"flag": True, "default": False},
    "verbose": {"short": "-v", "flag": True, "default": False},
    "dry_run": {"flag": True, "default": False},
}


@pytest.mark.parametrize("list_key", ["multi", "repeatable"])
def test_list_option_aliases_collect_values(list_key):
    spec = dict(SPEC, var={list_key: True, "default": []})
    parsed = parse_spec_args(
        ["my-recipe", "--var", "a=1", "-i", "in.json", "--var", "b=2", "-v", "--dry-run", "extra"],
        spec,
    )
    assert parsed == {
        "name": "my-recipe",
        "input": "in.json",
        "json": False,
        "verbose": True,
        "dry_run": True,
        "var": ["a=1", "b=2"],
    }


def test_defaults_unknown_options_and_missing_value():
    spec = dict(SPEC, var={"repeatable": True, "default": []})
    first = parse_spec_args(["--unknown", "--input"], spec)
    assert first == {
        "name": "", "input": None, "json": False, "verbose": False,
        "dry_run": False, "var": [],
    }
    # Each call gets a fresh list; the spec default is never mutated.
    parse_spec_args(["--var", "x"], spec)
    assert parse_spec_args([], spec)["var"] == []
    assert spec["var"]["default"] == []


@pytest.mark.parametrize("handler_cls", [RecipeHandler, EndpointsHandler, RegistryHandler])
def test_handlers_delegate_to_shared_parser(handler_cls):
    args = ["--json", "--tags", "a,b", "--dir", "/tmp/reg"]
    spec = {
        "dir": {"default": None},
        "tags": {"default": None},
        "json": {"flag": True, "default": False},
    }
    assert handler_cls()._parse_args(args, spec) == parse_spec_args(args, spec)
    assert parse_spec_args(args, spec) == {"dir": "/tmp/reg", "tags": "a,b", "json": True}
