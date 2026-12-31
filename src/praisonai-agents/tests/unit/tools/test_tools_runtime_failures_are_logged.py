"""Failures swallowed by the circuit breaker, subagent, code bridge and crawl tools are logged (T-08).

These blocks are best-effort: behaviour must not change when they fail. Before,
the failure left no trace at all (a health check that always raised looked the
same as one that returned False). Now each one leaves a debug record with the
traceback.
"""

import asyncio
import logging

from tests.source_scan import silent_handlers


# Covered by the sibling change for file/edit/LSP/artifact/resolver tools
# (test_tools_failures_are_logged.py); this guard covers every other file.
OTHER_GUARD = {"artifact_tools.py", "edit_tools.py", "file_tools.py", "lsp_tools.py", "resolver.py"}

# Kept silent on purpose: _kill_process_tree runs from the atexit hook
# ShellTools._stop_all_background (via _terminate_background on Windows), where
# logging during interpreter shutdown can fail. Two handlers: taskkill and
# process.kill().
KEPT_SILENT = [("shell_tools.py", "_kill_process_tree")] * 2


def test_only_the_deliberate_silent_handlers_remain_in_tools():
    found = [(file.removeprefix("tools/"), function) for file, function, _ in silent_handlers("tools")]
    found = [pair for pair in found if pair[0] not in OTHER_GUARD]
    assert sorted(found) == sorted(KEPT_SILENT), (
        f"Silent 'except Exception: pass' blocks in tools/: {sorted(found)}. "
        "Log them with logger.debug(..., exc_info=True), or document why one must stay silent."
    )


def _records(caplog, text):
    return [r for r in caplog.records if text in r.getMessage() and r.exc_info]


def test_failing_health_check_is_logged_and_circuit_stays_open(caplog):
    from praisonaiagents.tools.circuit_breaker import CircuitBreaker, CircuitBreakerConfig, CircuitState

    calls = []

    async def health_check():
        calls.append(1)
        raise RuntimeError("probe exploded")

    async def failing():
        raise RuntimeError("service down")

    async def scenario():
        breaker = CircuitBreaker(
            "db",
            CircuitBreakerConfig(failure_threshold=1, recovery_timeout=60,
                                 health_check_interval=0.01),
            health_check=health_check,
        )
        try:
            await breaker.acall(failing)
        except RuntimeError:
            pass
        for _ in range(500):
            if len(calls) >= 2:
                break
            await asyncio.sleep(0.01)
        state = breaker.state
        # Close the circuit so the probe loop ends on its own (cancelling it
        # while OPEN makes it schedule a replacement probe).
        task = breaker._health_check_task
        breaker.reset()
        if task is not None:
            await asyncio.wait_for(task, timeout=5)
        return state

    with caplog.at_level(logging.DEBUG, logger="praisonaiagents.tools.circuit_breaker"):
        state = asyncio.run(scenario())

    assert len(calls) >= 2  # the loop kept probing after the first failure
    assert state == CircuitState.OPEN
    recs = _records(caplog, "health check raised")
    assert recs and "'db'" in recs[0].getMessage()
    assert "probe exploded" in str(recs[0].exc_info[1])


def test_unresolvable_link_is_logged_and_kept_as_written(caplog):
    from praisonaiagents.tools.web_crawl_tools import _html_to_markdown

    html = '<p><a href="http://[bad/x">go</a> <a href="/ok">ok</a></p>'
    with caplog.at_level(logging.DEBUG, logger="praisonaiagents.tools.web_crawl_tools"):
        markdown, _ = _html_to_markdown(html, "https://example.com/a/")

    assert markdown == "[go](http://[bad/x) [ok](https://example.com/ok)"
    recs = _records(caplog, "Could not resolve link")
    assert recs and "http://[bad/x" in recs[0].getMessage()
    assert isinstance(recs[0].exc_info[1], ValueError)
