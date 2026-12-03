"""Configurable TUI keybindings and command-palette matching (Issue #6908)."""

from types import SimpleNamespace

import pytest

from praisonai_code.cli.configuration import resolver
from praisonai_code.cli.interactive.async_tui import (
    DEFAULT_KEYBINDINGS,
    AsyncTUI,
    AsyncTUIConfig,
    _fuzzy_match,
    resolve_keybindings,
)


def test_defaults_used_when_no_config():
    resolved = resolve_keybindings(None)
    assert resolved == {a: (c,) for a, c in DEFAULT_KEYBINDINGS.items()}
    assert resolved["command_palette"] == ("f2",)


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
    assert bound[palette] == ("f2",)
    assert home not in bound


def test_fuzzy_match_for_palette():
    assert _fuzzy_match("gc", "git-commit")
    assert _fuzzy_match("SECREV", "security-review")
    assert not _fuzzy_match("xyz", "git-commit")


def test_keybindings_is_a_known_config_section():
    assert resolver.validate_config_data({"keybindings": {"quit": "c-x"}}, strict=True) == []


def test_project_keybindings_replace_chords_and_keep_other_actions(tmp_path, monkeypatch):
    config = resolver.ConfigResolver(cwd=tmp_path)
    monkeypatch.setattr(config, "_load_managed_config", lambda: None)
    monkeypatch.setattr(config, "_load_env_user_config", lambda: None)
    monkeypatch.setattr(config, "_load_global_config", lambda: {
        "_source": "global.yaml",
        "keybindings": {"command_palette": ["escape", "p"], "quit": "c-x"},
    })
    (tmp_path / "praisonai.yaml").write_text(
        "keybindings:\n  command_palette: [escape, k]\n", encoding="utf-8",
    )
    resolved = config.resolve().extra["keybindings"]
    assert resolved == {"command_palette": ["escape", "k"], "quit": "c-x"}


def test_palette_preserves_drafts_and_dispatches_custom_commands(tmp_path, monkeypatch):
    toolkit = pytest.importorskip("prompt_toolkit")
    from prompt_toolkit.buffer import Buffer

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(resolver, "resolve_config", resolver.ResolvedConfig)
    tui = AsyncTUI(AsyncTUIConfig(
        workspace=str(tmp_path), history_file=str(tmp_path / "history"), show_logo=False,
    ))
    custom = SimpleNamespace(name="custom-check", description="Run checks")
    monkeypatch.setattr(tui, "_get_registry", lambda: SimpleNamespace(list_commands=lambda: [custom]))
    handled, opened, app = [], [], {}
    monkeypatch.setattr(tui, "_handle_command", handled.append)
    monkeypatch.setattr(tui, "_refresh_usage_status", lambda: None)
    monkeypatch.setattr(tui, "_update_output", lambda: None)
    monkeypatch.setattr(Buffer, "start_completion", lambda self, **_: opened.append(self.text))

    def capture_app(**kwargs):
        app.update(kwargs)
        return SimpleNamespace(run=lambda: None)

    monkeypatch.setattr(toolkit, "Application", capture_app)
    tui._run_with_prompt_toolkit()
    bindings = _bound(app["key_bindings"])
    palette = next(handler for handler, keys in bindings.items() if keys == ("f2",))
    submit = next(handler for handler, keys in bindings.items() if keys == ("c-m",))
    buffer = next(
        control.buffer for control in app["layout"].find_all_controls()
        if getattr(getattr(control, "buffer", None), "name", None) == "input"
    )

    buffer.text = "unsent draft"
    palette(None)
    assert buffer.text == "unsent draft"
    assert opened == []

    buffer.reset()
    palette(None)
    assert opened == ["/"]
    names = [item.text for item in buffer.completer.get_completions(buffer.document, None)]
    assert "/help" in names
    buffer.text = "/cchk"
    buffer.cursor_position = len(buffer.text)
    matches = buffer.completer.get_completions(buffer.document, None)
    buffer.apply_completion(next(item for item in matches if item.text == "/custom-check"))
    submit(None)
    assert handled == ["/custom-check"]
