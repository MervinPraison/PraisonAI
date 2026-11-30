"""Regression tests for GitHub issue #6920: Windows cp1252 UTF-8 decoding.

Verifies that custom command, agent, skill, template, and config loaders
explicitly specify UTF-8 encoding rather than relying on the platform's
default locale (cp1252 on Windows), by intercepting ``open()`` / ``Path.read_text()``
calls without an explicit ``encoding`` and forcing ``encoding="cp1252"``.
"""

from __future__ import annotations

import ast
import builtins
import io
import logging
from pathlib import Path

import pytest

from praisonai_code.cli.features.custom_definitions import (
    CustomDefinitionsDiscovery,
    TemplateInterpolator,
)
from praisonai_code.cli.features.doctor.checks.skills_checks import _validate_skill_dir


# Contains UTF-8 byte sequences with bytes 0x81/0x8f/0x90/0x9d that raise
# UnicodeDecodeError under Windows cp1252 (e.g. "🚀" -> f0 9f 9a 80,
# "“”" -> e2 80 9c / e2 80 9d, "✅" -> e2 9c 85, "—" -> e2 80 94, "──" -> e2 94 80).
UTF8_RICHTEXT = (
    "Run the E2E checklist — “verify” smart quotes, box-drawing ──, "
    "and status ✅ 🚀."
)


@pytest.fixture()
def simulate_cp1252_locale(monkeypatch):
    """Force unencoded text opens and Path.read_text() calls to use cp1252.

    This deterministically reproduces Windows locale behaviour on macOS/Linux.
    """
    real_open = builtins.open
    real_io_open = io.open
    real_read_text = Path.read_text

    def cp1252_open(
        file,
        mode="r",
        buffering=-1,
        encoding=None,
        errors=None,
        newline=None,
        closefd=True,
        opener=None,
    ):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return real_open(
            file, mode, buffering, encoding, errors, newline, closefd, opener
        )

    def cp1252_io_open(
        file,
        mode="r",
        buffering=-1,
        encoding=None,
        errors=None,
        newline=None,
        closefd=True,
        opener=None,
    ):
        if "b" not in mode and encoding is None:
            encoding = "cp1252"
        return real_io_open(
            file, mode, buffering, encoding, errors, newline, closefd, opener
        )

    def cp1252_read_text(self, encoding=None, errors=None):
        if encoding is None:
            encoding = "cp1252"
        return real_read_text(self, encoding=encoding, errors=errors)

    monkeypatch.setattr(builtins, "open", cp1252_open)
    monkeypatch.setattr(io, "open", cp1252_io_open)
    monkeypatch.setattr(Path, "read_text", cp1252_read_text)


def test_claude_commands_utf8_loads_under_cp1252(
    tmp_path: Path, monkeypatch, caplog, simulate_cp1252_locale
):
    """UTF-8 markdown files in .claude/commands load with zero warnings under cp1252."""
    cmd_dir = tmp_path / ".claude" / "commands"
    cmd_dir.mkdir(parents=True)

    # Normal UTF-8 markdown with emojis, em-dash, smart quotes, box-drawing
    (cmd_dir / "checklist.md").write_text(
        f"---\ndescription: QA checklist — “Windows” ✅\n---\n{UTF8_RICHTEXT}\n",
        encoding="utf-8",
    )
    # UTF-8 with BOM (common from Windows editors like Notepad)
    (cmd_dir / "bom-cmd.md").write_bytes(
        b"\xef\xbb\xbf"
        + f"---\ndescription: BOM command 🚀\n---\n{UTF8_RICHTEXT}\n".encode("utf-8")
    )
    # Non-UTF-8 stray byte falls back gracefully via errors="replace"
    (cmd_dir / "legacy-bytes.md").write_bytes(
        b"---\ndescription: Legacy\n---\nCheck byte \x97 here.\n"
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        CustomDefinitionsDiscovery, "_get_user_dir", lambda self: tmp_path / "_home"
    )

    with caplog.at_level(logging.WARNING):
        discovery = CustomDefinitionsDiscovery()
        discovery.discover(force=True)

    warnings = [r.getMessage() for r in caplog.records if "Failed to load command" in r.getMessage()]
    assert warnings == []

    checklist = discovery.get_command("checklist")
    assert checklist is not None
    assert checklist.description == "QA checklist — “Windows” ✅"
    assert "✅ 🚀" in checklist.template

    bom_cmd = discovery.get_command("bom-cmd")
    assert bom_cmd is not None
    assert bom_cmd.description == "BOM command 🚀"
    assert "✅ 🚀" in bom_cmd.template

    legacy = discovery.get_command("legacy-bytes")
    assert legacy is not None
    assert legacy.description == "Legacy"
    assert "\ufffd" in legacy.template


def test_custom_agents_and_file_interpolation_utf8_under_cp1252(
    tmp_path: Path, monkeypatch, caplog, simulate_cp1252_locale
):
    """YAML/MD custom agents and @file template interpolation use UTF-8 under cp1252."""
    agents_dir = tmp_path / ".claude" / "agents"
    agents_dir.mkdir(parents=True)

    (agents_dir / "reviewer.yaml").write_text(
        f'role: "Code Reviewer — ✅"\ngoal: "{UTF8_RICHTEXT}"\n',
        encoding="utf-8",
    )
    (agents_dir / "helper.md").write_text(
        f"---\nrole: Helper 🚀\n---\n{UTF8_RICHTEXT}\n",
        encoding="utf-8",
    )
    ref_file = tmp_path / "notes.md"
    ref_file.write_text(UTF8_RICHTEXT, encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        CustomDefinitionsDiscovery, "_get_user_dir", lambda self: tmp_path / "_home"
    )

    with caplog.at_level(logging.WARNING):
        discovery = CustomDefinitionsDiscovery()
        discovery.discover(force=True)

    assert not [r for r in caplog.records if "Failed to load agent" in r.getMessage()]

    reviewer = discovery.get_agent("reviewer")
    assert reviewer is not None
    assert reviewer.role == "Code Reviewer — ✅"

    helper = discovery.get_agent("helper")
    assert helper is not None
    assert helper.role == "Helper 🚀"
    assert "✅ 🚀" in (helper.instructions or "")

    interpolated = TemplateInterpolator.interpolate(
        "Read: @notes.md", working_dir=tmp_path
    )
    assert "✅ 🚀" in interpolated
    assert "“verify”" in interpolated


def test_nearby_skill_and_config_loaders_utf8_under_cp1252(
    tmp_path: Path, simulate_cp1252_locale
):
    """Nearby SKILL.md validator and ConfigResolver read UTF-8 cleanly under cp1252."""
    skill_dir = tmp_path / ".claude" / "skills" / "demo-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: demo-skill\ndescription: Skill — “ready” ✅\n---\n{UTF8_RICHTEXT}\n",
        encoding="utf-8",
    )

    res = _validate_skill_dir(skill_dir)
    assert res["valid"] is True
    assert res["name"] == "demo-skill"
    assert "✅" in res["description"]

    cfg_file = tmp_path / ".praisonai" / "config.yaml"
    cfg_file.parent.mkdir(parents=True)
    cfg_file.write_text(
        f'agent:\n  instructions: "{UTF8_RICHTEXT}"\n',
        encoding="utf-8",
    )
    pytest.importorskip("toml")
    from praisonai_code.cli.configuration.resolver import ConfigResolver

    data = ConfigResolver()._read_config_file(cfg_file, project=True)
    assert data is not None
    assert "✅ 🚀" in data["agent"]["instructions"]


def test_custom_definitions_has_no_unencoded_text_opens():
    """Guard against re-introducing platform-locale open()/read_text() in custom_definitions.py."""
    import praisonai_code.cli.features.custom_definitions as mod

    src = Path(mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        kws = {kw.arg for kw in node.keywords}
        if name in ("read_text", "write_text") and "encoding" not in kws:
            offenders.append((node.lineno, name))
        elif name == "open":
            mode = None
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                mode = node.args[1].value
            for kw in node.keywords:
                if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    mode = kw.value.value
            if (mode is None or "b" not in mode) and "encoding" not in kws:
                offenders.append((node.lineno, f"open({mode!r})"))
    assert offenders == [], f"Unencoded text file calls found: {offenders}"
