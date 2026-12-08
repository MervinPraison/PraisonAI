"""
Tests for MCP HTTP Stream Transport features.

Tests the HTTPStreamTransport implementation including:
- Protocol version header (Mcp-Protocol-Version)
- Session management (Mcp-Session-Id)
- Resumability (Last-Event-ID, retry delay)
- Session termination (HTTP DELETE)
- SSE event parsing
"""

import asyncio
import logging
import threading
from contextlib import closing, contextmanager
from unittest.mock import patch

import pytest

# Skip all tests in this module if MCP is not installed
pytest.importorskip("mcp", reason="MCP module not installed. Install with: pip install praisonaiagents[mcp]")


class TestHTTPStreamTransportInit:
    """Test HTTPStreamTransport initialization."""
    
    def test_transport_has_protocol_version_header(self):
        """Test that transport includes Mcp-Protocol-Version header."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        
        assert 'Mcp-Protocol-Version' in transport.headers
        assert transport.headers['Mcp-Protocol-Version'] == '2025-03-26'
    
    def test_transport_default_protocol_version(self):
        """Test default protocol version for backward compatibility."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        assert HTTPStreamTransport.DEFAULT_PROTOCOL_VERSION == '2025-03-26'
    
    def test_transport_custom_protocol_version(self):
        """Test custom protocol version via options."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport(
            'https://api.example.com/mcp',
            options={'protocol_version': '2025-11-25'}
        )
        
        assert transport.headers['Mcp-Protocol-Version'] == '2025-11-25'
    
    def test_transport_has_accept_header(self):
        """Test that transport includes correct Accept header."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        
        assert 'Accept' in transport.headers
        assert 'application/json' in transport.headers['Accept']
        assert 'text/event-stream' in transport.headers['Accept']
    
    def test_transport_has_session_id_when_provided(self):
        """Test that transport includes session ID when provided."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport(
            'https://api.example.com/mcp',
            session_id='test-session-123'
        )
        
        assert 'Mcp-Session-Id' in transport.headers
        assert transport.headers['Mcp-Session-Id'] == 'test-session-123'
    
    def test_transport_no_session_id_when_not_provided(self):
        """Test that transport doesn't include session ID when not provided."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        
        assert 'Mcp-Session-Id' not in transport.headers


class TestHTTPStreamTransportResumability:
    """Test HTTPStreamTransport resumability features."""
    
    def test_transport_has_last_event_id_tracking(self):
        """Test that transport tracks last event ID."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        
        assert hasattr(transport, 'last_event_id')
        assert transport.last_event_id is None
    
    def test_transport_has_retry_delay_tracking(self):
        """Test that transport tracks retry delay."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        
        assert hasattr(transport, '_retry_delay_ms')
        assert transport._retry_delay_ms == 3000  # Default 3 seconds
    
    def test_transport_updates_last_event_id(self):
        """Test that last_event_id can be updated."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        transport.last_event_id = 'event-123'
        
        assert transport.last_event_id == 'event-123'
    
    def test_transport_updates_retry_delay(self):
        """Test that retry delay can be updated."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        transport._retry_delay_ms = 5000
        
        assert transport._retry_delay_ms == 5000


class TestHTTPStreamTransportSessionTermination:
    """Test HTTPStreamTransport session termination."""
    
    def test_transport_has_terminate_session_method(self):
        """Test that transport has terminate_session method."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        
        assert hasattr(transport, 'terminate_session')
        assert callable(transport.terminate_session)
    
    @pytest.mark.asyncio
    async def test_terminate_session_returns_false_without_session(self):
        """Test that terminate_session returns False without session."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport('https://api.example.com/mcp')
        
        # No session, should return False
        result = await transport.terminate_session()
        assert result is False
    
    @pytest.mark.asyncio
    async def test_terminate_session_returns_false_without_client_session(self):
        """Test that terminate_session returns False without aiohttp session."""
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamTransport
        
        transport = HTTPStreamTransport(
            'https://api.example.com/mcp',
            session_id='test-session'
        )
        # _session is None (not initialized)
        
        result = await transport.terminate_session()
        assert result is False


class TestHTTPStreamClientTeardown:
    """Test HTTPStreamMCPClient benign 404/410 teardown and synchronous close()."""

    def test_init_and_close_exit_real_anyio_stream_and_session_contexts_on_owner_task(self, caplog, monkeypatch, tmp_path):
        import gc
        import weakref
        import anyio
        from praisonaiagents.mcp import mcp_http_stream as mod

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        exited, enter_tasks, exit_tasks, child_alive = [], {}, {}, set()
        exit_done = threading.Event()

        class _AnyIOCtx:
            def __init__(self, name, value, gate=None, gate_reached=None, with_child=False):
                self.name, self.value, self.gate, self.gate_reached = name, value, gate, gate_reached
                self.with_child, self._tg = with_child, None

            async def __aenter__(self):
                enter_tasks[self.name] = asyncio.current_task()
                self._tg = anyio.create_task_group()
                await self._tg.__aenter__()
                if self.with_child:
                    async def _child(*, task_status=anyio.TASK_STATUS_IGNORED):
                        child_alive.add(self.name)
                        task_status.started()
                        try:
                            await anyio.sleep_forever()
                        finally:
                            child_alive.discard(self.name)
                    await self._tg.start(_child)
                return self.value

            async def __aexit__(self, et, ev, tb):
                exit_tasks[self.name] = asyncio.current_task()
                if self.gate is not None:
                    if self.gate_reached is not None:
                        self.gate_reached.set()
                    await self.gate
                self._tg.cancel_scope.cancel()
                await self._tg.__aexit__(et, ev, tb)
                exited.append(self.name)
                if len(exited) == 2:
                    exit_done.set()

        class _FakeSession:
            async def initialize(self): return None
            async def list_tools(self): return type("_R", (), {"tools": [], "nextCursor": None})()

        with (
            caplog.at_level(logging.DEBUG, logger=mod.logger.name),
            patch.object(mod, "streamablehttp_client", lambda **kw: _AnyIOCtx("streams", (None, None, None), with_child=True)),
            patch.object(mod, "ClientSession", lambda r, w: _AnyIOCtx("session", _FakeSession())),
        ):
            client = mod.HTTPStreamMCPClient("https://api.example.com/mcp", options={"oauth": False})
            assert "streams" in child_alive
            client.close(wait=True)

            assert exited == ["session", "streams"] and not child_alive
            assert enter_tasks["streams"] is exit_tasks["streams"] is enter_tasks["session"] is exit_tasks["session"]
            assert client._closed and not any("context exit failed" in r.getMessage() for r in caplog.records)

            # Dropping last caller ref with an active AnyIO child must trigger GC teardown.
            exited.clear()
            exit_done.clear()
            child_alive.clear()
            gc_client = mod.HTTPStreamMCPClient("https://api.example.com/mcp", options={"oauth": False})
            gc_ref = weakref.ref(gc_client)
            assert "streams" in child_alive
            del gc_client
            gc.collect()
            assert gc_ref() is None
            assert exit_done.wait(2.0) and exited == ["session", "streams"] and not child_alive
            assert not any("context exit failed" in r.getMessage() for r in caplog.records)

            # Sync close(wait=True) waits on an in-flight direct aclose().
            exited.clear()
            exit_done.clear()
            aclose_gate, gate_reached = client._loop.create_future(), threading.Event()
            with patch.object(mod, "streamablehttp_client", lambda **kw: _AnyIOCtx("streams", (None, None, None), aclose_gate, gate_reached)):
                c2 = mod.HTTPStreamMCPClient("https://api.example.com/mcp", options={"oauth": False})
            try:
                t = threading.Thread(target=lambda: asyncio.run(c2.aclose()), daemon=True)
                t.start()
                assert gate_reached.wait(2.0) and c2._closed
                orig_wait, waited = c2._wait_close_future, []
                c2._wait_close_future = lambda fut: (waited.append(True), c2._loop.call_soon_threadsafe(lambda: None if aclose_gate.done() else aclose_gate.set_result(None)), orig_wait(fut))
                c2.close(wait=True)
                assert waited == [True] and exited == ["session", "streams"]
                t.join(2)
            finally:
                c2._loop.call_soon_threadsafe(lambda: None if aclose_gate.done() else aclose_gate.set_result(None))

            exited.clear()
            exit_done.clear()
            paused_loop = asyncio.new_event_loop()
            try:
                stopped_client = object.__new__(mod.HTTPStreamMCPClient)
                stopped_client.base_url, stopped_client.timeout, stopped_client.options = "https://api.example.com/mcp", 5, {"oauth": False}
                stopped_client.max_response_bytes, stopped_client.session, stopped_client.tools, stopped_client.transport, stopped_client._closed, stopped_client._loop = None, None, [], None, False, paused_loop
                with patch.object(mod, "get_event_loop", return_value=paused_loop):
                    stopped_client._initialize()
                paused_loop.call_soon_threadsafe(paused_loop.stop)
                stopped_client.loop_thread.join(2)
                stopped_client.close(wait=True)
                assert stopped_client._closed and exited == []
                paused_loop.run_until_complete(asyncio.wrap_future(stopped_client._lifecycle_future, loop=paused_loop))
                assert exited == ["session", "streams"]
            finally:
                paused_loop.close()

            exited.clear()
            exit_done.clear()
            child_alive.clear()
            stopped_gc_loop = asyncio.new_event_loop()
            try:
                with patch.object(mod, "get_event_loop", return_value=stopped_gc_loop):
                    stopped_gc = mod.HTTPStreamMCPClient("https://api.example.com/mcp", options={"oauth": False})
                stopped_gc_ref = weakref.ref(stopped_gc)
                loop_thread = stopped_gc.loop_thread
                stopped_gc_loop.call_soon_threadsafe(stopped_gc_loop.stop)
                loop_thread.join(2)
                assert not stopped_gc_loop.is_running() and "streams" in child_alive
                del stopped_gc
                gc.collect()
                assert stopped_gc_ref() is None and exited == []
                async def _drain():
                    while not exit_done.is_set():
                        await asyncio.sleep(0.01)
                stopped_gc_loop.run_until_complete(asyncio.wait_for(_drain(), timeout=2.0))
                assert exited == ["session", "streams"] and not child_alive
            finally:
                stopped_gc_loop.close()

            exited.clear()
            exit_done.clear()
            with patch.object(mod, "wait_for_mcp_startup", side_effect=lambda fut, t: (fut.result(2.0), (_ for _ in ()).throw(TimeoutError("late")))[1]):
                with pytest.raises(TimeoutError):
                    mod.HTTPStreamMCPClient("https://api.example.com/mcp", options={"oauth": False})
                assert exit_done.wait(2.0) and exited == ["session", "streams"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status,expect_warning", [(404, False), (410, False), (401, True), (500, True)])
    async def test_cleanup_contexts_downgrades_only_benign_teardown_statuses(self, status, expect_warning, caplog):
        from praisonaiagents.mcp import mcp_http_stream as mod
        sdk_logger = logging.getLogger("mcp.client.streamable_http")
        before = len(sdk_logger.filters)
        async def _exit(self, *a): sdk_logger.warning(f"Session termination failed: {status}")
        client = self._client(None, None, type("_S", (), {"__aexit__": _exit})())
        with caplog.at_level(logging.DEBUG), caplog.at_level(logging.DEBUG, logger=mod.logger.name):
            await client._cleanup_contexts()
        assert len(sdk_logger.filters) == before
        assert bool([r for r in caplog.records if r.levelno >= logging.WARNING]) is expect_warning
        if not expect_warning:
            assert any(f"Session termination failed: {status}" in r.getMessage() for r in caplog.records)

    @pytest.mark.asyncio
    async def test_cleanup_contexts_keeps_exception_404_and_concurrent_caller_warnings(self, caplog):
        from praisonaiagents.mcp import mcp_http_stream as mod

        sdk_logger = logging.getLogger("mcp.client.streamable_http")
        entered, release = asyncio.Event(), asyncio.Event()

        async def _exit_with_pause(self, *a):
            entered.set()
            await release.wait()
            sdk_logger.warning("Session termination failed: 404")

        concurrent_client = self._client(None, None, type("_S", (), {"__aexit__": _exit_with_pause})())
        with caplog.at_level(logging.WARNING):
            task = asyncio.create_task(concurrent_client._cleanup_contexts())
            await entered.wait()
            sdk_logger.warning("Session termination failed: 404")
            release.set()
            await task
        assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1

        caplog.clear()
        hook_client = self._client(None, None, type("_S", (), {"__aexit__": lambda self, *a: _emit_404()})())
        async def _emit_404():
            sdk_logger.warning("Session termination failed: 404")
        owner = hook_client._get_owner()
        owner._delete_hook_installed = True
        owner._last_delete_status = None
        with caplog.at_level(logging.WARNING):
            await hook_client._cleanup_contexts()
        assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1

        caplog.clear()
        ok_client = self._client(None, None, type("_S", (), {"__aexit__": lambda self, *a: _emit_404()})())
        ok_owner = ok_client._get_owner()
        ok_owner._delete_hook_installed = True
        async def _set_404_and_warn(self, *a):
            ok_owner._last_delete_status = 404
            sdk_logger.warning("Session termination failed: 404")
        ok_client._streams_context = type("_S", (), {"__aexit__": _set_404_and_warn})()
        with caplog.at_level(logging.WARNING):
            await ok_client._cleanup_contexts()
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

        import httpx
        caplog.clear()
        redir_client = self._client(None)
        redir_owner = redir_client._get_owner()

        def _redirect_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "DELETE":
                return httpx.Response(303, headers={"Location": "https://api.example.com/done"})
            return httpx.Response(404)

        wrapped_factory = mod._wrap_httpx_factory_for_teardown(
            lambda headers=None, timeout=None, auth=None: httpx.AsyncClient(
                transport=httpx.MockTransport(_redirect_handler), follow_redirects=True
            ),
            redir_owner,
        )
        http_client = wrapped_factory()

        async def _exit_redirect(self, *a):
            async with http_client:
                resp = await http_client.delete("https://api.example.com/mcp")
                sdk_logger.warning(f"Session termination failed: {resp.status_code}")

        redir_client._streams_context = type("_S", (), {"__aexit__": _exit_redirect})()
        with caplog.at_level(logging.WARNING):
            await redir_client._cleanup_contexts()
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_wait_teardown_validates_timeout_and_preserves_pending_errors(self):
        import concurrent.futures
        with self._owner_loop() as owner:
            client = self._client(owner)
            fut = concurrent.futures.Future()
            client._closed = True
            client._close_future = fut
            for bad_timeout in (-1, threading.TIMEOUT_MAX + 1, float("inf"), float("nan"), True):
                with pytest.raises(ValueError):
                    client.wait_teardown(timeout=bad_timeout)
            assert client.teardown_pending

            bad_future = type(
                "_BadFuture",
                (),
                {"done": lambda self: False, "result": lambda self, timeout=None: (_ for _ in ()).throw(OverflowError("boom"))},
            )()
            client._close_future = bad_future
            with pytest.raises(OverflowError):
                client.wait_teardown(timeout=0.5)
            assert client.teardown_pending
            client._close_future = fut
            fut.set_result(None)
            assert client.wait_teardown(timeout=0.5) is True

    @staticmethod
    @contextmanager
    def _owner_loop():
        owner, ready = asyncio.new_event_loop(), threading.Event()
        owner.call_soon_threadsafe(ready.set)
        t = threading.Thread(target=owner.run_forever, daemon=True)
        t.start()
        assert ready.wait(2.0), "owner loop did not start"
        try: yield owner
        finally:
            owner.call_soon_threadsafe(owner.stop)
            t.join(2)
            owner.close()

    @staticmethod
    def _client(loop, s_ctx=None, st_ctx=None):
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPClient
        c = object.__new__(HTTPStreamMCPClient)
        c._closed, c._loop, c._session_context, c._streams_context = False, loop, s_ctx, st_ctx
        return c

    def test_close_waits_for_aclose_and_guards_loops(self):
        def _bind(c, done_ev, gate=None, started_ev=None):
            async def _aclose():
                c._closed = True
                if started_ev: started_ev.set()
                if gate: await gate
                done_ev.set()
            c.aclose = _aclose
            return c

        with self._owner_loop() as owner:
            gate, same_gate, other_gate = owner.create_future(), owner.create_future(), owner.create_future()
            started, finished, same_started, same_done, other_done = (threading.Event() for _ in range(5))
            client = _bind(self._client(owner), finished, gate, started)
            releaser = threading.Thread(target=lambda: started.wait(2.0) and owner.call_soon_threadsafe(gate.set_result, None), daemon=True)
            releaser.start()
            client.close()
            assert finished.is_set(), "close(wait=True) returned before aclose() finished"
            releaser.join(2.0)

            same = _bind(self._client(owner), same_done, same_gate, same_started)
            try:
                owner.call_soon_threadsafe(lambda: same.close(wait=True))
                assert same_started.wait(2.0) and same._closed and not same_done.is_set()
                owner.call_soon_threadsafe(same_gate.set_result, None)
                same.close(wait=True)
                assert same_done.is_set(), "sync close(wait=True) did not wait for owner-loop close task"
            finally:
                if not same_gate.done(): owner.call_soon_threadsafe(same_gate.set_result, None)

            waited_other = []
            other = _bind(self._client(owner), other_done, other_gate)
            other._wait_close_future = lambda fut: waited_other.append(fut)
            async def close_from_other_loop():
                other.close(wait=True)
                assert not other_done.is_set(), "close(wait=True) blocked a different running event loop"
                assert waited_other == []
                owner.call_soon_threadsafe(other_gate.set_result, None)
            asyncio.run(close_from_other_loop())
            assert other_done.wait(2.0) and other._closed

        with closing(asyncio.new_event_loop()) as idle:
            idle_client = self._client(idle)
            idle_client.close(wait=True)
            assert idle_client._closed

    def test_close_skips_finalization_and_finishes_cleanup_after_wait_timeout(self, monkeypatch):
        from praisonaiagents.mcp import mcp_http_stream as mod
        with closing(asyncio.new_event_loop()) as loop:
            client, scheduled = self._client(loop), []
            with monkeypatch.context() as m:
                m.setattr(mod.sys, "is_finalizing", lambda: True)
                m.setattr(mod.asyncio, "run_coroutine_threadsafe", lambda coro, lp: scheduled.append(coro))
                client.close(wait=False)
            assert client._closed and scheduled == []
        def _ctx(name, out, done_ev, gate=None):
            async def _aexit(self, *a):
                if gate is not None: await gate
                out.append(name)
                if len(out) == 2: done_ev.set()
            return type("_Ctx", (), {"__aexit__": _aexit})()
        with self._owner_loop() as owner:
            exited_slow, done_slow, slow_gate = [], threading.Event(), owner.create_future()
            def release_slow():
                if not slow_gate.done(): slow_gate.set_result(None)
            try:
                monkeypatch.setattr(mod.HTTPStreamMCPClient, "_CLOSE_WAIT_TIMEOUT", 0.05)
                slow = self._client(owner, _ctx("session", exited_slow, done_slow, slow_gate), _ctx("streams", exited_slow, done_slow))
                slow.close(wait=True)
                assert exited_slow == []
                monkeypatch.setattr(mod.HTTPStreamMCPClient, "_CLOSE_WAIT_TIMEOUT", 2.0)
                owner.call_soon_threadsafe(release_slow)
                slow.close(wait=True)
                assert done_slow.is_set() and exited_slow == ["session", "streams"] and slow._closed
            finally: owner.call_soon_threadsafe(release_slow)
            exited_busy, done_busy, entered, resume = [], threading.Event(), threading.Event(), threading.Event()
            try:
                monkeypatch.setattr(mod.HTTPStreamMCPClient, "_CLOSE_WAIT_TIMEOUT", 0.05)
                owner.call_soon_threadsafe(lambda: (entered.set(), resume.wait()))
                assert entered.wait(2.0)
                busy = self._client(owner, _ctx("session", exited_busy, done_busy), _ctx("streams", exited_busy, done_busy))
                busy.close(wait=True)
                busy._force_cleanup()
                assert not busy._closed and exited_busy == []
            finally: resume.set()
            assert done_busy.wait(2.0) and exited_busy == ["session", "streams"] and busy._closed


class TestHTTPStreamTransportAutoDetection:
    """Test transport auto-detection in MCP class."""
    
    def test_http_url_uses_http_stream_transport(self):
        """Test that HTTP URLs use HTTPStreamTransport."""
        from praisonaiagents.mcp.mcp_transport import get_transport_type
        
        assert get_transport_type('http://localhost:8080/mcp') == 'http_stream'
        assert get_transport_type('https://api.example.com/mcp') == 'http_stream'
    
    def test_sse_url_uses_sse_transport(self):
        """Test that SSE URLs use SSE transport."""
        from praisonaiagents.mcp.mcp_transport import get_transport_type
        
        assert get_transport_type('http://localhost:8080/sse') == 'sse'
        assert get_transport_type('https://api.example.com/sse') == 'sse'
    
    def test_websocket_url_uses_websocket_transport(self):
        """Test that WebSocket URLs use WebSocket transport."""
        from praisonaiagents.mcp.mcp_transport import get_transport_type
        
        assert get_transport_type('ws://localhost:8080/mcp') == 'websocket'
        assert get_transport_type('wss://api.example.com/mcp') == 'websocket'
    
    def test_command_string_uses_stdio_transport(self):
        """Test that command strings use stdio transport."""
        from praisonaiagents.mcp.mcp_transport import get_transport_type
        
        assert get_transport_type('npx @modelcontextprotocol/server-memory') == 'stdio'
        assert get_transport_type('python3 server.py') == 'stdio'


class TestHTTPStreamClientURLPreserved:
    """Test that HTTPStreamMCPClient uses the server URL exactly as provided.

    Regression test for issue #3032: a bare-host URL was silently rewritten to
    append '/mcp', which POSTed to a non-existent endpoint (HTTP 404) that the
    official SDK surfaces as "Session terminated" during initialize().
    """

    def _make_client(self, url):
        from unittest.mock import patch
        from praisonaiagents.mcp.mcp_http_stream import HTTPStreamMCPClient

        # Skip the network handshake performed in __init__ so we can inspect
        # the resolved base_url without contacting a real server.
        with patch.object(HTTPStreamMCPClient, '_initialize', lambda self: None):
            return HTTPStreamMCPClient(url)

    def test_bare_host_url_not_rewritten(self):
        """A bare-host URL must be used verbatim (no '/mcp' suffix)."""
        client = self._make_client('https://mcp.transform.unstructured.io')
        assert client.base_url == 'https://mcp.transform.unstructured.io'

    def test_path_url_preserved(self):
        """A URL that already has a path must be preserved unchanged."""
        client = self._make_client('https://api.example.com/custom')
        assert client.base_url == 'https://api.example.com/custom'

    def test_mcp_path_url_preserved(self):
        """A URL ending in /mcp must be preserved unchanged."""
        client = self._make_client('https://api.example.com/mcp')
        assert client.base_url == 'https://api.example.com/mcp'


class TestSSEEventParsing:
    """Test SSE event parsing for resumability."""
    
    def test_parse_sse_event_with_id(self):
        """Test parsing SSE event with id field."""
        from praisonaiagents.mcp.mcp_session import parse_sse_event
        
        event_text = "id: event-123\ndata: {\"test\": true}"
        result = parse_sse_event(event_text)
        
        assert result['id'] == 'event-123'
        assert result['data'] == '{"test": true}'
    
    def test_parse_sse_event_with_retry(self):
        """Test parsing SSE event with retry field."""
        from praisonaiagents.mcp.mcp_session import parse_sse_event
        
        event_text = "retry: 5000\ndata: {\"test\": true}"
        result = parse_sse_event(event_text)
        
        assert result['retry'] == 5000
        assert result['data'] == '{"test": true}'
    
    def test_parse_sse_event_with_all_fields(self):
        """Test parsing SSE event with all fields."""
        from praisonaiagents.mcp.mcp_session import parse_sse_event
        
        event_text = "id: event-456\nretry: 3000\ndata: {\"jsonrpc\": \"2.0\"}"
        result = parse_sse_event(event_text)
        
        assert result['id'] == 'event-456'
        assert result['retry'] == 3000
        assert result['data'] == '{"jsonrpc": "2.0"}'
    
    def test_parse_sse_event_multiline_data(self):
        """Test parsing SSE event with multiline data."""
        from praisonaiagents.mcp.mcp_session import parse_sse_event
        
        event_text = "data: line1\ndata: line2"
        result = parse_sse_event(event_text)
        
        assert result['data'] == 'line1\nline2'


class TestResumabilityManager:
    """Test ResumabilityManager for SSE stream recovery."""
    
    def test_manager_tracks_event_ids(self):
        """Test that manager tracks event IDs per stream."""
        from praisonaiagents.mcp.mcp_session import ResumabilityManager
        
        manager = ResumabilityManager()
        manager.set_last_event_id('stream1', 'event-100')
        manager.set_last_event_id('stream2', 'event-200')
        
        assert manager.get_last_event_id('stream1') == 'event-100'
        assert manager.get_last_event_id('stream2') == 'event-200'
    
    def test_manager_returns_none_for_unknown_stream(self):
        """Test that manager returns None for unknown stream."""
        from praisonaiagents.mcp.mcp_session import ResumabilityManager
        
        manager = ResumabilityManager()
        
        assert manager.get_last_event_id('unknown') is None
    
    def test_manager_generates_resume_headers(self):
        """Test that manager generates Last-Event-ID header."""
        from praisonaiagents.mcp.mcp_session import ResumabilityManager
        
        manager = ResumabilityManager()
        manager.set_last_event_id('stream1', 'event-123')
        
        headers = manager.get_resume_headers('stream1')
        
        assert 'Last-Event-ID' in headers
        assert headers['Last-Event-ID'] == 'event-123'
    
    def test_manager_tracks_retry_delay(self):
        """Test that manager tracks retry delay."""
        from praisonaiagents.mcp.mcp_session import ResumabilityManager
        
        manager = ResumabilityManager()
        manager.set_retry_delay(5000)
        
        assert manager.get_retry_delay() == 5000
    
    def test_manager_default_retry_delay(self):
        """Test default retry delay."""
        from praisonaiagents.mcp.mcp_session import ResumabilityManager
        
        manager = ResumabilityManager()
        
        # Default should be 3000ms
        assert manager.get_retry_delay() == 3000


class TestEventStore:
    """Test EventStore for message replay."""
    
    def test_store_events(self):
        """Test storing events."""
        from praisonaiagents.mcp.mcp_session import EventStore
        
        store = EventStore(max_events=100)
        store.store('stream1', 'event-1', {'data': 'test1'})
        store.store('stream1', 'event-2', {'data': 'test2'})
        
        events = store.get_all_events('stream1')
        assert len(events) == 2
    
    def test_get_events_after_id(self):
        """Test getting events after specific ID."""
        from praisonaiagents.mcp.mcp_session import EventStore
        
        store = EventStore(max_events=100)
        store.store('stream1', 'event-1', {'data': 'test1'})
        store.store('stream1', 'event-2', {'data': 'test2'})
        store.store('stream1', 'event-3', {'data': 'test3'})
        
        events = store.get_events_after('stream1', 'event-1')
        assert len(events) == 2
        assert events[0]['data'] == 'test2'
        assert events[1]['data'] == 'test3'
    
    def test_store_respects_max_events(self):
        """Test that store respects max_events limit."""
        from praisonaiagents.mcp.mcp_session import EventStore
        
        store = EventStore(max_events=3)
        for i in range(5):
            store.store('stream1', f'event-{i}', {'data': f'test{i}'})
        
        events = store.get_all_events('stream1')
        assert len(events) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
