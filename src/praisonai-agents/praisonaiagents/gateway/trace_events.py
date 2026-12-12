"""Structured gateway diagnostics events driven by the ``GatewayTraceHook`` seam.

:class:`EventBusGatewayTraceHook` is a dependency-free adapter for
:class:`~praisonaiagents.gateway.protocols.GatewayTraceHook`. Each pipeline
stage the gateway wraps with ``trace.stage(...)`` is published to an
:class:`~praisonaiagents.bus.EventBus` as a ``gateway.stage.started`` /
``gateway.stage.ended`` pair. The events carry only metadata: W3C ids, timing,
outcome and primitive attributes. Pass only non-sensitive metadata as attributes.
String values, including session identifiers, are published verbatim.
Subscribers run inline and should enqueue work instead of performing I/O.

This diagnostics adapter continues version 00 traceparent IDs and flags.
Vendor-specific tracestate handling belongs to the exporter plugin.

An exporter, such as an OpenTelemetry/OTLP plugin, subscribes to these two
event types and maps each pair to a span. No OpenTelemetry import lives here.
Pass the hook as ``WebSocketGateway(trace_hook=...)``. When no hook is passed,
the gateway keeps the zero-cost no-op default.
"""

import asyncio
import re
import secrets
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Mapping, MutableMapping, Optional, Tuple

from .._logging import get_logger

logger = get_logger(__name__)

GATEWAY_STAGE_STARTED = "gateway.stage.started"
GATEWAY_STAGE_ENDED = "gateway.stage.ended"

_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")
_ZERO_TRACE = "0" * 32
_ZERO_SPAN = "0" * 16

_Span = Tuple[str, str, str]  # trace ID, span ID, trace flags


def _parse_traceparent(value: Any) -> Optional[_Span]:
    if not isinstance(value, str):
        return None
    match = _TRACEPARENT_RE.match(value.strip().lower())
    if not match:
        return None
    trace_id, span_id, flags = match.groups()
    if trace_id == _ZERO_TRACE or span_id == _ZERO_SPAN:
        return None
    return trace_id, span_id, flags


def _safe_attrs(attrs: Mapping[str, Any]) -> Dict[str, Any]:
    """Keep primitive attribute values. Other values are reduced to their type name."""
    out: Dict[str, Any] = {}
    for key, value in attrs.items():
        if value is None or isinstance(value, (str, int, float, bool)):
            out[key] = value
        else:
            out[key] = type(value).__name__
    return out


class EventBusGatewayTraceHook:
    """A ``GatewayTraceHook`` that publishes stage events to an ``EventBus``.

    Args:
        bus: Any object exposing ``publish(event_type, data, source=...)``.
            Defaults to the process-wide bus from
            :func:`praisonaiagents.bus.get_default_bus`.
        source: The ``source`` recorded on each event.

    Example::

        from praisonaiagents.bus import EventBus
        from praisonaiagents.gateway.trace_events import (
            EventBusGatewayTraceHook, GATEWAY_STAGE_ENDED,
        )

        bus = EventBus()
        bus.subscribe(lambda e: print(e.data), GATEWAY_STAGE_ENDED)
        gateway = WebSocketGateway(trace_hook=EventBusGatewayTraceHook(bus))
    """

    def __init__(self, bus: Any = None, *, source: str = "gateway") -> None:
        if bus is None:
            from ..bus import get_default_bus

            bus = get_default_bus()
        self._bus = bus
        self._source = source
        self._active_span: ContextVar[Optional[_Span]] = ContextVar(
            "praisonai_gateway_active_span", default=None
        )

    def _publish(self, event_type: str, data: Dict[str, Any]) -> None:
        # Tracing must never break a turn: a failed publish is only logged.
        try:
            self._bus.publish(event_type, data, source=self._source)
        except Exception as exc:
            logger.debug("Gateway trace event %s not published: %s", event_type, exc)

    @contextmanager
    def stage(
        self,
        name: str,
        *,
        correlation_id: "Optional[str]" = None,
        parent_carrier: "Optional[Mapping[str, str]]" = None,
        **attrs: Any,
    ) -> "Iterator[Dict[str, Any]]":
        """Publish start/end events around a stage and nest it under its parent.

        The parent is the stage that is open in the current context. If no
        stage is open, a valid ``traceparent`` in ``parent_carrier`` is used.
        Otherwise the stage starts a new trace.
        """
        parent = self._active_span.get()
        if parent is None and parent_carrier:
            parent = _parse_traceparent(self._traceparent(parent_carrier))
        flags = parent[2] if parent else "01"
        trace_id = parent[0] if parent else secrets.token_hex(16)
        span_id = secrets.token_hex(8)
        base: Dict[str, Any] = {
            "stage": name,
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_span_id": parent[1] if parent else None,
            "correlation_id": correlation_id,
            "attrs": _safe_attrs(attrs),
        }
        start_wall = time.time()
        start = time.perf_counter()
        self._publish(GATEWAY_STAGE_STARTED, {**base, "start_time": start_wall})

        token = self._active_span.set((trace_id, span_id, flags))
        outcome, error_type = "ok", None
        try:
            yield base
        except asyncio.CancelledError as exc:
            outcome, error_type = "cancelled", type(exc).__name__
            raise
        except BaseException as exc:
            outcome, error_type = "error", type(exc).__name__
            raise
        finally:
            self._active_span.reset(token)
            self._publish(
                GATEWAY_STAGE_ENDED,
                {
                    **base,
                    "start_time": start_wall,
                    "duration_ms": (time.perf_counter() - start) * 1000.0,
                    "outcome": outcome,
                    "error_type": error_type,
                },
            )

    def inject_context(self, carrier: "MutableMapping[str, str]") -> None:
        """Write the open stage's W3C ``traceparent`` into ``carrier``."""
        active = self._active_span.get()
        if active is not None:
            for key in list(carrier):
                if key.lower() in ("traceparent", "tracestate"):
                    del carrier[key]
            carrier["traceparent"] = f"00-{active[0]}-{active[1]}-{active[2]}"

    @staticmethod
    def _traceparent(carrier: Mapping[str, str]) -> Optional[str]:
        return next((v for k, v in carrier.items() if k.lower() == "traceparent"), None)

    def extract_carrier(
        self, carrier: "Mapping[str, str]"
    ) -> "Optional[Mapping[str, str]]":
        """Extract a valid traceparent only, without forwarding vendor state."""
        value = self._traceparent(carrier) if carrier else None
        if value is None or _parse_traceparent(value) is None:
            return None
        return {"traceparent": value.strip().lower()}


__all__ = [
    "GATEWAY_STAGE_STARTED",
    "GATEWAY_STAGE_ENDED",
    "EventBusGatewayTraceHook",
]
