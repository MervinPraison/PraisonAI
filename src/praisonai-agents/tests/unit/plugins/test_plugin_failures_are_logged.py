"""Failures swallowed in ``praisonaiagents/plugins/`` leave a debug trace (T-08).

Each of these used to be ``except Exception: pass``. Behaviour is unchanged,
but a debug record with the traceback now says what went wrong.
"""

import logging

from praisonaiagents.hooks.registry import HookRegistry
from praisonaiagents.hooks.types import HookEvent
from praisonaiagents.plugins import manager as manager_mod
from praisonaiagents.plugins.manager import PluginManager, _write_back
from praisonaiagents.plugins.plugin import Plugin, PluginHook, PluginInfo
from tests.source_scan import silent_handlers

LOGGER = manager_mod.logger.name

# (file, function) pairs deliberately left as broad silent handlers. None.
KEPT_SILENT = set()


def _debug_records_with_traceback(caplog):
    return [r for r in caplog.records
            if r.name == LOGGER and r.levelno == logging.DEBUG and r.exc_info]


def test_logger_is_the_module_logger():
    assert LOGGER == "praisonaiagents.plugins.manager"


def test_only_deliberate_silent_handlers_remain():
    assert {(file, function) for file, function, _ in silent_handlers("plugins")} == KEPT_SILENT


class _FrozenPayload:
    """A hook payload that refuses new attribute values."""

    def __init__(self):
        object.__setattr__(self, "credentials", None)

    def __setattr__(self, key, value):
        # Like a frozen pydantic model, echo the rejected value in the error.
        raise AttributeError(f"frozen, input_value={value!r}")


def test_write_back_failure_is_logged_without_leaking_values(caplog):
    data = _FrozenPayload()
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert _write_back(data, "credentials", {"token": "s3cr3t"}) is None
    assert data.credentials is None
    records = [r for r in caplog.records
               if r.name == LOGGER and r.levelno == logging.DEBUG]
    assert records and "credentials" in records[0].getMessage()
    assert all(not r.exc_info for r in records)
    assert "s3cr3t" not in caplog.text


class _MarkerRefusingPlugin(Plugin):
    """A plugin object that refuses the wiring bookkeeping attributes."""

    @property
    def info(self):
        return PluginInfo(name="refuser", hooks=[PluginHook.BEFORE_TOOL])

    def before_tool(self, tool_name, args):
        return args

    def __setattr__(self, key, value):
        if key in ("_wired_into_registry", "_wired_hook_ids"):
            raise AttributeError("read-only")
        object.__setattr__(self, key, value)


def test_wiring_record_failure_is_logged_and_hooks_still_wired(caplog):
    mgr = PluginManager()
    mgr.register(_MarkerRefusingPlugin())
    registry = HookRegistry()
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        assert mgr.wire_into_hook_registry(registry) == 1
    assert registry.has_hooks(HookEvent.BEFORE_TOOL)
    records = _debug_records_with_traceback(caplog)
    assert records and "refuser" in records[0].getMessage()
