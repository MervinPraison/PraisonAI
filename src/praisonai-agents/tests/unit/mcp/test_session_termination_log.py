"""Streamable HTTP teardown warnings are scoped to the SDK context we close."""

import asyncio
import logging

import pytest

from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPClient, logger as teardown_logger

SDK_LOGGER = "mcp.client.streamable_http"
TERMINATION_WARNING = "Session termination failed: 404"


@pytest.mark.parametrize("status, warns", [(404, False), (405, False), (410, False), (401, True), (500, True)])
@pytest.mark.asyncio
async def test_actual_sdk_session_delete_warning(caplog, status, warns):
    httpx = pytest.importorskip("httpx")
    sdk = pytest.importorskip(SDK_LOGGER)
    transport = sdk.StreamableHTTPTransport("https://mcp.example.invalid/")
    transport.session_id = "test-session"
    requests = []

    async def respond(request):
        requests.append((request.method, request.headers["Mcp-Session-Id"]))
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        class Streams:
            async def __aexit__(self, *exc):
                await transport.terminate_session(client)

        caplog.set_level(logging.WARNING, logger=SDK_LOGGER)
        caplog.set_level(logging.DEBUG, logger=teardown_logger.name)
        await HTTPStreamMCPClient._exit_contexts(None, Streams())

    assert requests == [("DELETE", "test-session")]
    warnings = [r.getMessage() for r in caplog.records if r.name == SDK_LOGGER]
    assert warnings == ([f"Session termination failed: {status}"] if warns else [])
    debug = [r.getMessage() for r in caplog.records
             if r.name == teardown_logger.name and r.levelno == logging.DEBUG]
    assert debug == ([f"MCP session teardown skipped (Session termination failed: {status})"]
                     if status in (404, 410) else [])


@pytest.mark.asyncio
async def test_filter_ignores_other_tasks_and_restores_context(caplog):
    sdk_logger = logging.getLogger(SDK_LOGGER)
    filters_before = list(sdk_logger.filters)
    entered = asyncio.Event()
    proceed = asyncio.Event()

    class Streams:
        async def __aexit__(self, *exc):
            entered.set()
            await proceed.wait()
            sdk_logger.warning(TERMINATION_WARNING)
            sdk_logger.warning("Session termination failed: cannot schedule new futures after shutdown")
            raise asyncio.CancelledError

    with caplog.at_level(logging.WARNING, logger=SDK_LOGGER):
        teardown = asyncio.create_task(HTTPStreamMCPClient._exit_contexts(None, Streams()))
        try:
            await asyncio.wait_for(entered.wait(), timeout=3)
            sdk_logger.warning(TERMINATION_WARNING)
        finally:
            proceed.set()
            with pytest.raises(asyncio.CancelledError):
                await teardown

        sdk_logger.warning(TERMINATION_WARNING)

    assert sdk_logger.filters == filters_before
    assert [r.getMessage() for r in caplog.records if r.name == SDK_LOGGER] == [
        TERMINATION_WARNING,
        "Session termination failed: cannot schedule new futures after shutdown",
        TERMINATION_WARNING,
    ]
