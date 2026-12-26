"""A timeout must end the wait, not only report it."""

import asyncio
import threading

from praisonai_code.cli.features import agent_tools, interactive_tools
from praisonai_code.cli.features.doctor.engine import DoctorEngine
from praisonai_code.cli.features.doctor.models import CheckStatus, DoctorConfig


def test_doctor_does_not_wait_for_a_check_that_timed_out():
    release, waited = threading.Event(), threading.Event()

    def hanging_check(config):
        if not release.wait(20):
            waited.set()

    try:
        result = DoctorEngine(DoctorConfig()).run_check("hanging", hanging_check, timeout=0.1)
        assert not waited.is_set()
        assert result.status is CheckStatus.ERROR
        assert "timed out after 0.1s" in result.message
    finally:
        release.set()


def test_cleanup_runtime_does_not_wait_for_a_runtime_that_hangs(monkeypatch):
    release, waited, timeouts = threading.Event(), threading.Event(), []

    class HangingRuntime:
        async def stop(self):
            if not release.wait(20):
                waited.set()

    real = agent_tools._run_sync

    def run_sync(coro, *, timeout):
        timeouts.append(timeout)
        return real(coro, timeout=0.1)

    monkeypatch.setattr(agent_tools, "_run_sync", run_sync)

    async def main():
        interactive_tools._runtime_var.set((HangingRuntime(), []))
        interactive_tools.cleanup_runtime()
        return interactive_tools._runtime_var.get()

    try:
        assert asyncio.run(main()) is None
        assert not waited.is_set()
        assert timeouts == [5]
    finally:
        release.set()
