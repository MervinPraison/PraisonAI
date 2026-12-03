"""Claude Code backend: model names reach ``claude --model`` usable.

The built-in aliases used to pin dated model ids (claude-sonnet-4-5,
claude-haiku-3-5) that the Claude CLI no longer serves. The CLI resolves its
own ``opus`` / ``sonnet`` / ``haiku`` aliases to the current models, so they
are passed through unchanged.
"""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from praisonai_code.cli_backends.claude import ClaudeCodeBackend, DEFAULT_CONFIG
from praisonaiagents.cli_backend.protocols import CliBackendConfig


def _model_arg(cmd):
    return cmd[cmd.index("--model") + 1]


@pytest.mark.parametrize("alias", ["opus", "sonnet", "haiku"])
def test_short_aliases_pass_through_to_cli(alias):
    cmd = ClaudeCodeBackend()._build_command("hi", model=alias)
    assert _model_arg(cmd) == alias


def test_no_dated_model_ids_in_default_aliases():
    for target in DEFAULT_CONFIG.model_aliases.values():
        assert target in {"opus", "sonnet", "haiku"}


def test_unknown_model_passes_through():
    cmd = ClaudeCodeBackend()._build_command("hi", model="claude-some-future-model")
    assert _model_arg(cmd) == "claude-some-future-model"


def test_provider_prefix_is_stripped():
    cmd = ClaudeCodeBackend()._build_command("hi", model="anthropic/claude-opus-5-5")
    assert _model_arg(cmd) == "claude-opus-5-5"


def test_custom_aliases_still_apply():
    cfg = CliBackendConfig(
        command="claude", model_arg="--model", model_aliases={"fast": "haiku"}
    )
    cmd = ClaudeCodeBackend(config=cfg)._build_command("hi", model="fast")
    assert _model_arg(cmd) == "haiku"


def test_provider_qualified_custom_alias_wins():
    cfg = CliBackendConfig(
        command="claude", model_arg="--model",
        model_aliases={"anthropic/sonnet": "pinned-model", "sonnet": "sonnet"},
    )
    cmd = ClaudeCodeBackend(config=cfg)._build_command("hi", model="anthropic/sonnet")
    assert _model_arg(cmd) == "pinned-model"


def test_no_model_no_flag():
    assert "--model" not in ClaudeCodeBackend()._build_command("hi")


@pytest.mark.asyncio
async def test_cancelled_execute_reaps_subprocess(monkeypatch):
    communicating = asyncio.Event()

    async def communicate(_input):
        communicating.set()
        await asyncio.Event().wait()

    process = Mock(returncode=None, communicate=communicate, wait=AsyncMock())
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    task = asyncio.create_task(ClaudeCodeBackend().execute("hi"))
    await communicating.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    process.kill.assert_called_once_with()
    process.wait.assert_awaited_once_with()
