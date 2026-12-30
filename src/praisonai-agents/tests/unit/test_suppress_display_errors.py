"""CLI machine-output mode must not render Rich error panels."""

from io import StringIO

import pytest


def test_display_error_suppressed_when_context_active(monkeypatch):
    from praisonaiagents import main as main_mod

    Console, Panel, Text, _Md = main_mod._rich()
    captured = StringIO()
    console = Console(file=captured, width=120)

    with main_mod.suppress_agent_display_errors(True):
        main_mod.display_error("synthetic failure for json mode", console=console)

    assert captured.getvalue() == ""