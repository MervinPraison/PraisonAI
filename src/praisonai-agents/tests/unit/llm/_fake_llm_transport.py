"""A minimal LLMTransportProtocol (stdlib http.client) and a stub server for fast-path tests."""

import asyncio
import http.client
import socket
from urllib.parse import urlsplit

from praisonaiagents.llm.protocols import LLMTransportError


class FakeLLMTransport:
    def __init__(self):
        self.calls = []

    def send(self, method, url, headers, json_body, timeout):
        self.calls.append((method, url, dict(headers), json_body, timeout))
        parts = urlsplit(url)
        connect, read = timeout
        conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parts.hostname, parts.port, timeout=connect)
        try:
            try:
                conn.connect()
            except socket.timeout as e:
                raise LLMTransportError("connect_timeout", str(e)) from e
            except OSError as e:
                raise LLMTransportError("connect", str(e)) from e
            conn.sock.settimeout(read)
            try:
                conn.request(method, parts.path, body=json_body, headers=headers)
                response = conn.getresponse()
                body = response.read()
            except socket.timeout as e:
                raise LLMTransportError("read_timeout", str(e)) from e
            except OSError as e:
                raise LLMTransportError("read", str(e)) from e
            return response.status, response.getheaders(), body
        finally:
            conn.close()

    async def asend(self, method, url, headers, json_body, timeout):
        return await asyncio.to_thread(self.send, method, url, headers, json_body, timeout)


def recording(transport_cls):
    """``transport_cls`` that also records each call in ``.calls`` (as FakeLLMTransport does)."""
    class Recording(transport_cls):
        def __init__(self):
            super().__init__()
            self.calls = []

        def send(self, method, url, headers, json_body, timeout):
            self.calls.append((method, url, dict(headers), json_body, timeout))
            return super().send(method, url, headers, json_body, timeout)

        async def asend(self, method, url, headers, json_body, timeout):
            self.calls.append((method, url, dict(headers), json_body, timeout))
            return await super().asend(method, url, headers, json_body, timeout)
    return Recording


class ScriptedServer:
    """A local OpenAI-shaped stub: answers ``script`` in order (the last one repeats)."""

    def __init__(self, script):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.script, self.requests = list(script), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("content-length", 0)))
                outer.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, json.loads(raw)))
                status, headers, body = outer.script[min(len(outer.requests), len(outer.script)) - 1]
                payload = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                for name, value in {"content-type": "application/json", **headers}.items():
                    self.send_header(name, value)
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def completion(content="hello", tool_calls=None, usage=(11, 7)):
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1700000000, "model": "gpt-4o-mini",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage),
                  "prompt_tokens_details": {"cached_tokens": 3}},
    }
