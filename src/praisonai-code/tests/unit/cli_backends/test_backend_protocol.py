"""Every built-in CLI backend object is accepted wherever its name is accepted."""

import asyncio

import pytest

from praisonai_code.cli_backends import resolve_cli_backend, resolve_cli_backend_config
from praisonai_code.cli_backends.registry import _get_builtin_cli_backend_loaders
from praisonaiagents.cli_backend.protocols import CliBackendProtocol
from praisonaiagents.runtime.capabilities import RuntimeCapabilityMatrix

BUILTINS = sorted(_get_builtin_cli_backend_loaders())


@pytest.mark.parametrize("name", BUILTINS)
def test_builtin_backend_object_is_accepted(name):
    backend = resolve_cli_backend(name)

    assert isinstance(backend, CliBackendProtocol)
    assert resolve_cli_backend_config(backend) is backend
    assert isinstance(backend.capabilities(), RuntimeCapabilityMatrix)
    assert backend.capabilities().basic_chat is True


@pytest.mark.parametrize("name", ["codex-cli", "gemini-cli", "grok-cli"])
def test_capabilities_match_what_the_backend_does(name, monkeypatch):
    backend = resolve_cli_backend(name)

    async def answer(cmd, **kwargs):
        return "one two three"

    monkeypatch.setattr(backend, "_execute_subprocess", answer)

    async def collect():
        return [delta async for delta in backend.stream("hi")]

    matrix = backend.capabilities()
    assert matrix.streaming_deltas is (len(asyncio.run(collect())) > 1)
    assert matrix.multi_modal is ("pic.png" in backend._build_command("hi", images=["pic.png"]))
    assert matrix.session_persistence is False
