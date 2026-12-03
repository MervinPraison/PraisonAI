"""Configurable TUI keybindings and command-palette matching (Issue #6908)."""

import pytest

from praisonai_code.cli.configuration.resolver import validate_config_data
from praisonai_code.cli.interactive.async_tui import (
    DEFAULT_KEYBINDINGS,
    AsyncTUI,
    _fuzzy_match,
    resolve_keybindings,
)


def test_defaults_used_when_no_config():
    resolved = resolve_keybindings(None)
    assert resolved == {a: (c,) for a, c in DEFAULT_KEYBINDINGS.items()}
    assert resolved["command_palette"] == ("c-k",)


def test_override_rebinds_unbinds_and_tolerates_bad_input():
    resolved = resolve_keybindings({
        "quit": "c-x",
        "command_palette": ["escape", "p"],
        "scroll_top": None,
        "no_such_action": "c-z",
        "interrupt": 42,
    })
    assert resolved["quit"] == ("c-x",)
    assert resolved["command_palette"] == ("escape", "p")
    assert "scroll_top" not in resolved
    assert "no_such_action" not in resolved
    assert resolved["interrupt"] == ("c-c",)


def test_non_mapping_section_falls_back_to_defaults():
    assert resolve_keybindings(["c-x"])["quit"] == ("c-q",)


def _bound(kb):
    return {b.handler: tuple(str(getattr(k, "value", k)) for k in b.keys) for b in kb.bindings}


def test_bind_keys_applies_override_and_falls_back_on_invalid_chord():
    kb_mod = pytest.importorskip("prompt_toolkit.key_binding")
    kb = kb_mod.KeyBindings()

    def quit_(event):
        pass

    def palette(event):
        pass

    def home(event):
        pass

    AsyncTUI._bind_keys(
        kb,
        {"quit": quit_, "command_palette": palette, "scroll_top": home},
        overrides={"quit": "c-x", "command_palette": "not-a-key", "scroll_top": ""},
    )
    bound = _bound(kb)
    assert bound[quit_] == ("c-x",)
    assert bound[palette] == ("c-k",)
    assert home not in bound


def test_fuzzy_match_for_palette():
    assert _fuzzy_match("gc", "git-commit")
    assert _fuzzy_match("SECREV", "security-review")
    assert not _fuzzy_match("xyz", "git-commit")


def test_keybindings_is_a_known_config_section():
    assert validate_config_data({"keybindings": {"quit": "c-x"}}, strict=True) == []
