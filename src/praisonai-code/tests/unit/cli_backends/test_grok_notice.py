"""Grok's default arguments change in the next release: a run says so, unless the user has chosen."""

import warnings

import pytest

from praisonai_code.cli_backends.grok import DEFAULT_CONFIG, GrokBackend


def _notices(backend):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        command = backend._build_command("hi")
    return command, [str(w.message) for w in seen if w.category is FutureWarning]


def test_the_default_still_approves_and_says_that_it_will_change():
    command, notices = _notices(GrokBackend())
    assert "--always-approve" in command
    assert len(notices) == 1 and "PRAISONAI_GROK_BYPASS_PERMISSIONS=1" in notices[0]


@pytest.mark.parametrize("unsafe, variable, quiet", [(True, "1", True), (True, "0", False), (False, "1", False)])
def test_both_switches_keep_it_without_a_notice(monkeypatch, unsafe, variable, quiet):
    monkeypatch.setenv("PRAISONAI_GROK_BYPASS_PERMISSIONS", variable)
    command, notices = _notices(GrokBackend(unsafe=unsafe))
    assert "--always-approve" in command and (not notices) is quiet


@pytest.mark.parametrize("args", [["--output-format", "plain"], ["--always-approve"]])
def test_own_arguments_are_a_choice(args):
    backend = GrokBackend()
    backend.config.args = args
    command, notices = _notices(backend)
    assert command[1:1 + len(args)] == args and not notices
    assert "--always-approve" in DEFAULT_CONFIG.args
