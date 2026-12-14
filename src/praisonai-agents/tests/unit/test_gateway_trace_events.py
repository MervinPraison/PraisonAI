"""Tests for the EventBus-backed gateway trace hook (Issue #7293)."""

import asyncio

import pytest

from praisonaiagents.bus import EventBus
from praisonaiagents.gateway.protocols import GatewayTraceHook
from praisonaiagents.gateway.trace_events import (
    GATEWAY_STAGE_ENDED,
    GATEWAY_STAGE_STARTED,
    EventBusGatewayTraceHook,
)


def _recording_bus():
    bus = EventBus()
    events = []
    bus.subscribe(events.append, [GATEWAY_STAGE_STARTED, GATEWAY_STAGE_ENDED])
    return bus, events


def test_satisfies_protocol_and_lazy_export():
    from praisonaiagents import gateway

    assert isinstance(EventBusGatewayTraceHook(EventBus()), GatewayTraceHook)
    assert gateway.EventBusGatewayTraceHook is EventBusGatewayTraceHook


def test_stage_publishes_start_and_end_with_metadata():
    bus, events = _recording_bus()
    hook = EventBusGatewayTraceHook(bus)

    with hook.stage("agent.run", correlation_id="cid-1", session="s1", agent=object()):
        pass

    assert [e.type for e in events] == [GATEWAY_STAGE_STARTED, GATEWAY_STAGE_ENDED]
    start, end = (e.data for e in events)
    assert start["stage"] == end["stage"] == "agent.run"
    assert start["span_id"] == end["span_id"]
    assert start["trace_id"] == end["trace_id"]
    assert len(start["trace_id"]) == 32 and len(start["span_id"]) == 16
    assert start["parent_span_id"] is None
    assert end["correlation_id"] == "cid-1"
    # Non-primitive attributes are reduced to a type name (metadata only).
    assert end["attrs"] == {"session": "s1", "agent": "object"}
    assert end["outcome"] == "ok" and end["error_type"] is None
    assert end["duration_ms"] >= 0
    assert events[0].source == "gateway"


def test_nested_stage_is_child_of_open_stage():
    bus, events = _recording_bus()
    hook = EventBusGatewayTraceHook(bus)

    with hook.stage("agent.run") as outer:
        with hook.stage("tool.call", tool="search") as inner:
            pass

    assert inner["trace_id"] == outer["trace_id"]
    assert inner["parent_span_id"] == outer["span_id"]
    assert [e.data["stage"] for e in events if e.type == GATEWAY_STAGE_ENDED] == [
        "tool.call",
        "agent.run",
    ]


def test_error_outcome_records_type_not_message_and_reraises():
    bus, events = _recording_bus()
    hook = EventBusGatewayTraceHook(bus)

    with pytest.raises(ValueError):
        with hook.stage("llm.call"):
            raise ValueError("secret user text")

    end = events[-1].data
    assert end["outcome"] == "error"
    assert end["error_type"] == "ValueError"
    assert "secret user text" not in repr(end)


def test_cancellation_is_recorded_as_cancelled():
    bus, events = _recording_bus()
    hook = EventBusGatewayTraceHook(bus)

    async def _run():
        with hook.stage("agent.run"):
            await asyncio.sleep(10)

    async def _main():
        task = asyncio.ensure_future(_run())
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_main())
    assert events[-1].data["outcome"] == "cancelled"


def test_parent_carrier_continues_upstream_trace_and_inject_round_trips():
    bus, _events = _recording_bus()
    hook = EventBusGatewayTraceHook(bus)
    trace_id, parent_id = "a" * 32, "b" * 16
    carrier = hook.extract_carrier(
        {"Traceparent": f"00-{trace_id}-{parent_id}-01", "tracestate": "k=v"}
    )
    assert carrier == {"traceparent": f"00-{trace_id}-{parent_id}-01"}

    with hook.stage("agent.run", parent_carrier=carrier) as span:
        headers = {}
        hook.inject_context(headers)

    assert span["trace_id"] == trace_id
    assert span["parent_span_id"] == parent_id
    assert headers == {"traceparent": f"00-{trace_id}-{span['span_id']}-01"}

    # Outside any stage, inject is a no-op.
    headers = {}
    hook.inject_context(headers)
    assert headers == {}


@pytest.mark.parametrize(
    "value",
    [None, "", "garbage", "00-" + "0" * 32 + "-" + "b" * 16 + "-01", "00-zz-yy-01"],
)
def test_extract_carrier_rejects_invalid_traceparent(value):
    hook = EventBusGatewayTraceHook(EventBus())
    assert hook.extract_carrier({"traceparent": value} if value is not None else {}) is None


def test_publish_failure_never_breaks_the_stage():
    class _BrokenBus:
        def publish(self, *args, **kwargs):
            raise RuntimeError("bus down")

    hook = EventBusGatewayTraceHook(_BrokenBus())
    with hook.stage("delivery"):
        result = "delivered"
    assert result == "delivered"


def test_nested_stages_keep_sampling_and_replace_stale_headers():
    hook = EventBusGatewayTraceHook(EventBus())
    trace_id = "a" * 32
    inbound = {"TraceParent": f"00-{trace_id}-{'b' * 16}-00", "TraceState": "vendor=in"}
    outbound = {"TraceParent": "old", "tracestate": "vendor=old", "X-Other": "keep"}

    with hook.stage("agent.run", parent_carrier=inbound) as turn:
        with hook.stage("tool.call") as tool:
            hook.inject_context(outbound)
            assert outbound == {
                "traceparent": f"00-{trace_id}-{tool['span_id']}-00",
                "X-Other": "keep",
            }
        hook.inject_context(outbound)
        assert outbound["traceparent"] == f"00-{trace_id}-{turn['span_id']}-00"


def test_new_trace_clears_vendor_state_only_during_stage():
    hook = EventBusGatewayTraceHook(EventBus())
    headers = {"TraceState": "stale=value"}
    hook.inject_context(headers)
    assert headers == {"TraceState": "stale=value"}
    with hook.stage("run"):
        hook.inject_context(headers)
    assert set(headers) == {"traceparent"}


def test_separate_hooks_do_not_inherit_each_others_context():
    one, two = EventBusGatewayTraceHook(EventBus()), EventBusGatewayTraceHook(EventBus())
    with one.stage("first") as first:
        with two.stage("second") as second:
            assert second["parent_span_id"] is None
            assert first["trace_id"] != second["trace_id"]


def test_concurrent_turns_have_independent_roots():
    hook = EventBusGatewayTraceHook(EventBus())

    async def run_turn():
        with hook.stage("run") as turn:
            await asyncio.sleep(0)
            with hook.stage("tool") as child:
                assert child["parent_span_id"] == turn["span_id"]
                return child["trace_id"]

    async def run_both():
        return await asyncio.gather(run_turn(), run_turn())

    assert len(set(asyncio.run(run_both()))) == 2


def test_system_exit_is_not_task_cancellation():
    bus, events = _recording_bus()
    with pytest.raises(SystemExit):
        with EventBusGatewayTraceHook(bus).stage("run"):
            raise SystemExit(1)
    assert events[-1].data["outcome"] == "error"
