"""Swallowed failures in telemetry queueing, the token usage sink, AG-UI state
conversion and the workflow ``on_step_error`` hook leave a debug trace (T-08).

Each block used to be ``except Exception: pass``. The fallbacks are unchanged;
these tests pin that, and that a debug record with a traceback is written.
Two blocks stay silent on purpose and are pinned below.
"""

import logging

import pytest

from praisonaiagents import Workflow
from praisonaiagents.task.task import Task
from praisonaiagents.telemetry import token_collector
from praisonaiagents.telemetry.token_collector import TokenCollector, TokenMetrics
from praisonaiagents.ui.agui import conversion
from praisonaiagents.workflows import workflows as workflows_mod
from praisonaiagents.workflows.workflow_configs import WorkflowHooksConfig
from tests.source_scan import silent_handlers

_FILES = [
    "telemetry/integration.py",
    "telemetry/token_collector.py",
    "ui/agui/conversion.py",
    "workflows/workflows.py",
]

# Deliberately silent:
# - _atexit_cleanup runs from atexit (registered in _get_telemetry_executor);
#   logging there can hit closed streams during interpreter shutdown.
# - _isolate_value's deepcopy attempt is a probe: it fails by design for every
#   un-copyable value (clients, open files, live agents) and falls back to
#   sharing that node, so a log would fire on normal parallel/loop runs.
_KEPT_SILENT = {
    ("telemetry/integration.py", "_atexit_cleanup"),
    ("workflows/workflows.py", "_isolate_value"),
}


@pytest.mark.parametrize("rel", _FILES)
def test_only_the_pinned_handlers_stay_silent(rel):
    expected = {k for k in _KEPT_SILENT if k[0] == rel}
    assert {(file, function) for file, function, _ in silent_handlers(rel)} == expected


def _debug_records(caplog, logger_name):
    return [r for r in caplog.records
            if r.name == logger_name and r.levelno == logging.DEBUG and r.exc_info]


def test_token_sink_failure_is_logged_and_usage_still_counted(caplog):
    class _BrokenSink:
        def persist(self, **kwargs):
            raise RuntimeError("sink broke")

    collector = TokenCollector()
    collector.set_sink(_BrokenSink())

    with caplog.at_level(logging.DEBUG, logger=token_collector.__name__):
        collector.track_tokens(model="gpt-4o-mini", agent="writer",
                               metrics=TokenMetrics(input_tokens=7, output_tokens=5))

    summary = collector.get_session_summary()
    assert summary["total_interactions"] == 1
    assert summary["total_tokens"] == 12
    assert _debug_records(caplog, token_collector.__name__)


def test_state_to_dict_failure_is_logged_and_state_ignored(caplog):
    class _State:
        def to_dict(self):
            raise RuntimeError("to_dict broke")

    with caplog.at_level(logging.DEBUG, logger=conversion.logger.name):
        result = conversion.validate_state(_State(), "thread-1")

    assert result is None
    assert _debug_records(caplog, conversion.logger.name)


def test_on_step_error_hook_failure_is_logged_and_run_still_fails(caplog):
    class _FailingAgent:
        name = "Writer"

        def chat(self, action, **kwargs):
            raise RuntimeError("model down")

    def _hook(*args):
        raise RuntimeError("hook broke")

    wf = Workflow(
        name="hook-flow",
        steps=[Task(name="write", agent=_FailingAgent(), action="Write", max_retries=0)],
        hooks=WorkflowHooksConfig(on_step_error=_hook),
    )

    with caplog.at_level(logging.DEBUG, logger=workflows_mod.logger.name):
        result = wf.start("go")

    assert result["status"] == "failed"
    records = _debug_records(caplog, workflows_mod.logger.name)
    assert any("on_step_error" in r.getMessage() for r in records)
