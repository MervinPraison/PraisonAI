#!/usr/bin/env python3
"""Tests for gateway readiness (/ready) and liveness (/live) probe helpers."""

import asyncio
import sys
from pathlib import Path

# Resolve from the repository root so direct execution finds the packages.
REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))

from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.gateway.supervisor import ChannelState, ChannelStatus


def _make_gateway():
    return WebSocketGateway()


class _FakeBot:
    def __init__(self, is_running=True):
        self.is_running = is_running


def test_readiness_startup_pending_before_start():
    """Not started yet -> readiness reports startup-pending and is not ready."""
    gw = _make_gateway()
    failing = asyncio.run(gw._readiness_failures())
    assert "startup-pending" in failing
    assert failing  # not ready


def test_readiness_ready_when_running():
    """Running and not draining -> ready (no failures)."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    failing = asyncio.run(gw._readiness_failures())
    assert failing == []


def test_readiness_draining_flag():
    """Draining -> readiness reports draining and is not ready."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = True
    failing = asyncio.run(gw._readiness_failures())
    assert "draining" in failing


def test_readiness_failed_channel():
    """A FAILED channel surfaces as channel:<name> in readiness failures."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    failing = asyncio.run(gw._readiness_failures())
    assert "channel:telegram" in failing


def test_failed_channel_degraded_while_another_serves():
    """Issue #8521: one FAILED channel must not 503 a serving gateway."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=True)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:discord"]
    assert asyncio.run(gw._readiness_failures()) == []


def test_all_channels_failed_is_hard_failure():
    """No serving channel left -> hard failure, not degraded."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.PAUSED
    )
    failing, degraded = asyncio.run(gw._readiness_state())
    assert "channel:telegram" in failing
    assert "all-channels-down" in failing
    assert degraded == []


def test_credential_and_skipped_channels_are_degraded_not_failing():
    """Credential-unavailable / skipped channels surface as degraded."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["slack"] = ChannelStatus(
        state=ChannelState.CREDENTIAL_UNAVAILABLE
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=True)
    gw._degraded_channels["discord"] = "credential unavailable"
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:slack", "channel:discord"]


def test_supervisor_error_fails_closed():
    """Uninspectable supervision stays a hard failure."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False

    def _boom():
        raise RuntimeError("supervisor down")

    gw._channel_supervisor.get_all_status = _boom
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == ["channel:supervisor-error"]
    assert degraded == []


def test_paused_channel_does_not_block_readiness():
    """A PAUSED channel does not block readiness."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["slack"] = ChannelStatus(
        state=ChannelState.PAUSED
    )
    failing = asyncio.run(gw._readiness_failures())
    assert failing == []


def test_event_loop_responsive_true():
    """A free event loop is reported responsive."""
    gw = _make_gateway()
    assert asyncio.run(gw._event_loop_responsive()) is True


def test_unhealthy_channels_lists_failed_only():
    gw = _make_gateway()
    gw._channel_supervisor._channels["a"] = ChannelStatus(state=ChannelState.FAILED)
    gw._channel_supervisor._channels["b"] = ChannelStatus(state=ChannelState.RUNNING)
    names = [n for n, _ in gw._unhealthy_channels()]
    assert names == ["a"]


def test_draining_does_not_report_startup_pending():
    """After shutdown, readiness reports only draining, not startup-pending."""
    gw = _make_gateway()
    gw._draining = True
    gw._is_running = False
    failing = asyncio.run(gw._readiness_failures())
    assert "draining" in failing
    assert "startup-pending" not in failing


def test_draining_reset_clears_ready_after_restart():
    """Re-running start()'s reset on a stopped instance clears the draining flag."""
    gw = _make_gateway()
    gw._is_running = False
    gw._draining = True
    # Emulate the reset performed at the top of start().
    gw._draining = False
    gw._is_running = True
    failing = asyncio.run(gw._readiness_failures())
    assert failing == []


def test_health_includes_channel_reason_and_last_inbound():
    """Per-channel /health rows expose reason, ok, and gateway last_inbound_at."""
    import time

    gw = _make_gateway()
    gw._is_running = True
    gw._started_at = time.time()
    gw._last_inbound_ts = time.time()

    class _FakeBot:
        platform = "slack"
        is_running = True
        _started_at = time.time()
        _last_inbound_activity = time.time()

        def _active_run_count(self):
            return 0

    gw._channel_bots["slack"] = _FakeBot()
    health = gw.health()

    assert "last_inbound_at" in health
    ch = health["channels"]["slack"]
    assert "reason" in ch
    assert "ok" in ch
    assert "last_activity" in ch



def test_running_supervision_without_transport_is_not_serving():
    """RUNNING is set before transport start and kept through backoff.

    A channel whose bot never came up must not mask another channel's
    hard failure: readiness stays 503-tier.
    """
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert "channel:discord" in failing
    assert "all-channels-down" in failing
    assert degraded == []


def test_prune_degraded_channels_drops_removed_only():
    """Reload removing a skipped channel clears its degraded marker."""
    gw = _make_gateway()
    gw._degraded_channels["discord"] = "credential unavailable"
    gw._degraded_channels["slack"] = "credential unavailable"
    gw._prune_degraded_channels({"slack": {}})
    assert gw._degraded_channels == {"slack": "credential unavailable"}


def test_redact_readiness_hides_channel_names():
    """Unauthenticated /ready keeps the verdict, not channel names."""
    failing, degraded = WebSocketGateway._redact_readiness(
        ["channel:discord", "all-channels-down"],
        ["channel:slack", "channel:discord"],
    )
    assert failing == ["channel", "all-channels-down"]
    assert degraded == ["channel"]


def test_single_running_channel_without_transport_is_not_ready():
    """Only channel RUNNING but transport down -> 503 tier, not ready.

    Supervision marks RUNNING before the transport starts and keeps it
    through recoverable-error backoff; with nothing serving, /ready
    must not report 200 just because no channel is FAILED yet.
    """
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == ["channel:telegram", "all-channels-down"]
    assert degraded == []


def test_not_serving_channel_degraded_while_another_serves():
    """A backoff channel stays visible as degraded, gateway keeps 200."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=True)
    gw._channel_bots["discord"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:discord"]


if __name__ == "__main__":
    # Discover every test in this file so direct execution can never
    # silently skip tests added below (or above) the runner.
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
    print("All readiness/liveness tests passed")
