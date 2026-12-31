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


def test_argv_of_a_program_using_the_library_is_not_a_command(monkeypatch):
    """``python app.py images`` runs the file given to PraisonAI, not ``praisonai images``."""
    from praisonai_code.cli.legacy import praison_ai

    class Generator:
        def __init__(self, agent_file, *_args, **_kwargs):
            self.agent_file = agent_file

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def generate_crew_and_kickoff(self):
            return f"ran {self.agent_file}"

    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sys, "argv", ["/srv/app.py", "images"])
    monkeypatch.setattr(praison_ai, "_get_agents_generator", lambda: Generator)
    monkeypatch.setattr(praison_ai.PraisonAI, "read_stdin_if_available", lambda self: None)
    with mock.patch.object(CapabilitiesHandler, "handle_images", return_value=0) as handler:
        result = praison_ai.PraisonAI(agent_file="team.yaml").run()
    handler.assert_not_called()
    assert result == "ran team.yaml"


@pytest.mark.parametrize("switch", ["--verbose", "--quiet", "-q", "-v", "-vv", "-qv"])
def test_display_switches_are_still_accepted(monkeypatch, switch):
    with mock.patch.object(CapabilitiesHandler, "handle_completions", return_value=0) as handler:
        assert _run(monkeypatch, "completions", "hi", switch, "--model", "m") == 0
    assert handler.call_args.args[1] == ["hi", "--model", "m"]


@pytest.mark.parametrize("argv, left", [
    (["transcribe", "a.wav", "-v"], ["transcribe", "a.wav"]),
    (["speech", "hi", "-v", "nova"], ["speech", "hi", "-v", "nova"]),
    (["--verbose", "speech", "hi", "-v", "nova"], ["speech", "hi", "-v", "nova"]),
])
def test_v_of_audio_is_the_voice_only_for_speech(monkeypatch, argv, left):
    with mock.patch.object(CapabilitiesHandler, "handle_audio", return_value=0) as handler:
        assert _run(monkeypatch, "audio", *argv) == 0
    assert handler.call_args.args[1] == left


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


@pytest.mark.parametrize("before", [["--quiet"], ["--verbose"], ["-q", "-vv"]])
def test_display_switches_may_stand_before_the_verb(monkeypatch, capsys, before):
    with mock.patch.object(CapabilitiesHandler, "handle_videos", return_value=0) as handler:
        assert _run(monkeypatch, *before, "videos", "a cat", "--output", "cat.mp4") == 0
    assert handler.call_args.args[1] == ["a cat", "--output", "cat.mp4"]
    assert _run(monkeypatch, *before, "videos", "--help") == 0
    assert "usage: praisonai videos" in capsys.readouterr().out


def test_images_keeps_its_short_quality_option(monkeypatch):
    with mock.patch.object(CapabilitiesHandler, "handle_images", return_value=0) as handler:
        assert _run(monkeypatch, "images", "generate", "a cat", "-q", "hd", "--quiet") == 0
    assert handler.call_args.args[1] == ["generate", "a cat", "-q", "hd"]


def test_text_after_a_double_dash_is_not_an_option(monkeypatch):
    with mock.patch.object(CapabilitiesHandler, "handle_moderate", return_value=1) as handler:
        assert _run(monkeypatch, "moderate", "--quiet", "--", "--quiet") == 1
        assert _run(monkeypatch, "moderate", "--", "--help") == 1
    assert [call.args[1] for call in handler.call_args_list] == [["--", "--quiet"], ["--", "--help"]]


@pytest.mark.parametrize("argv", [
    ["batches", "list"], ["assistants", "list"], ["fine-tuning", "list"], ["containers", "files"],
])
def test_help_of_a_subcommand_calls_no_provider(monkeypatch, capsys, argv):
    from praisonai_code.cli.features import capabilities

    provider = mock.Mock()
    monkeypatch.setattr(capabilities, "_cap", provider)
    assert _run(monkeypatch, *argv, "--help") == 0
    provider.assert_not_called()
    assert f"usage: praisonai {' '.join(argv)}" in capsys.readouterr().out.lower()


def test_failed_list_is_an_error(monkeypatch):
    from praisonai_code.cli.features import capabilities

    monkeypatch.setattr(capabilities, "_cap", lambda *_: mock.Mock(side_effect=RuntimeError("down")))
    assert _run(monkeypatch, "batches", "list") == 1


def test_help_with_a_praisonai_code_without_the_capability_table(monkeypatch):
    """The wrapper allows an older praisonai-code; help goes to Typer there, as before."""
    from praisonai_code.cli.features import capabilities

    monkeypatch.delattr(capabilities, "split_capability")
    for argv in (["videos", "--help"],):
        monkeypatch.setattr(sys, "argv", ["praisonai", *argv])
        with mock.patch.object(dispatcher, "_run_typer") as typer:
            dispatcher.main()
        typer.assert_called_once_with(argv)


@pytest.mark.parametrize("argv, left", [
    (["audio", "-v", "speech", "hi"], ["speech", "hi"]),
    (["images", "generate", "a cat", "-q"], ["generate", "a cat"]),
    (["images", "generate", "a cat", "-q", "hd"], ["generate", "a cat", "-q", "hd"]),
])
def test_a_display_switch_is_not_read_as_a_verb_option(monkeypatch, argv, left):
    with mock.patch.object(CapabilitiesHandler, f"handle_{argv[0]}", return_value=0) as handler:
        assert _run(monkeypatch, *argv) == 0
    assert handler.call_args.args[1] == left
