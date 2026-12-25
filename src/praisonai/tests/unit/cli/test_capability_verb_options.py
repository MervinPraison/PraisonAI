"""`praisonai videos`, `audio`, `images` ... receive the options typed after them.

The shared legacy parser has options with the same names (--model, --output,
--temperature) and used to take them, so the verb ran with its defaults.
"""

import sys
from unittest import mock

import pytest

import praisonai.__main__ as dispatcher
from praisonai_code.cli.features.capabilities import (
    CAPABILITY_HANDLERS,
    CapabilitiesHandler,
    run_capability,
)


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["praisonai", *argv])
    with pytest.raises(SystemExit) as stopped:
        dispatcher.main()
    return stopped.value.code


@pytest.mark.parametrize("argv", [
    ["videos", "a cat", "--model", "azure/sora-2", "--output", "cat.mp4"],
    ["audio", "speech", "hello", "--output", "hello.mp3"],
    ["images", "generate", "a cat", "--model", "gpt-image-1"],
    ["completions", "hi", "--max-tokens", "5", "--temperature", "0.2"],
    ["passthrough", "/v1/x", "--data", "{}"],
])
def test_verb_receives_its_own_options(monkeypatch, argv):
    with mock.patch.object(CapabilitiesHandler, CAPABILITY_HANDLERS[argv[0]], return_value=0) as handler:
        assert _run(monkeypatch, *argv) == 0
    assert handler.call_args.args[1] == argv[1:]


def test_exit_code_of_the_verb_is_kept(monkeypatch):
    with mock.patch.object(CapabilitiesHandler, "handle_embed", return_value=1):
        assert _run(monkeypatch, "embed", "hi") == 1


@pytest.mark.parametrize("argv, expected", [
    (["videos", "--help"], "usage: praisonai videos"),
    (["audio", "--help"], "Usage: praisonai audio <transcribe|speech>"),
    (["audio", "speech", "-h"], "usage: praisonai audio speech"),
])
def test_verb_prints_its_own_help(monkeypatch, capsys, argv, expected):
    assert _run(monkeypatch, *argv) == 0
    assert expected in capsys.readouterr().out


@pytest.mark.parametrize("verb", sorted(CAPABILITY_HANDLERS))
def test_every_verb_has_help(capsys, verb):
    assert run_capability(verb, ["--help"]) == 0
    assert "usage: praisonai" in capsys.readouterr().out.lower()


def test_typer_command_help_stays_with_typer(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["praisonai", "rag", "--help"])
    with mock.patch.object(dispatcher, "_run_typer") as typer, \
         mock.patch.object(dispatcher, "_run_legacy") as legacy:
        dispatcher.main()
    typer.assert_called_once()
    legacy.assert_not_called()
