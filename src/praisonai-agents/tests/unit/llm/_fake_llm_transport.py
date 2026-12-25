"""A minimal LLMTransportProtocol (stdlib http.client) and a stub server for fast-path tests."""

import asyncio
import functools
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

    def __init__(self, script, tls=None):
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
        scheme = "http"
        if tls:  # (cert, key)
            import ssl
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(*tls)
            self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True)
            scheme = "https"
        self.url = f"{scheme}://127.0.0.1:{self.server.server_address[1]}/v1"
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


class LocalProxy:
    """A loopback HTTP proxy: CONNECT tunnels and absolute-form forwarding.

    Records ``(method, target, Proxy-Authorization)`` for the first request on
    each client connection; later bytes on that connection are piped as-is.
    """

    def __init__(self):
        import socket
        import threading
        self.seen = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(64)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        import threading
        while True:
            try:
                client, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(client,), daemon=True).start()

    def _handle(self, client):
        import socket
        import threading
        from urllib.parse import urlsplit
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = client.recv(65536)
            if not chunk:
                client.close()
                return
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        method, target, version = lines[0].split(" ", 2)
        headers = [line for line in lines[1:] if line]
        auth = next((h.split(":", 1)[1].strip() for h in headers if h.lower().startswith("proxy-authorization:")), None)
        self.seen.append((method, target, auth))
        if method == "CONNECT":
            host, port = target.rsplit(":", 1)
            upstream = socket.create_connection((host, int(port)))
            client.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
        else:
            parts = urlsplit(target)
            upstream = socket.create_connection((parts.hostname, parts.port or 80))
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            kept = [h for h in headers if not h.lower().startswith("proxy-")]
            upstream.sendall(f"{method} {path} {version}\r\n".encode() + "\r\n".join(kept).encode() + b"\r\n\r\n")
        if rest:
            upstream.sendall(rest)

        def pipe(src, dst):
            try:
                while True:
                    data = src.recv(65536)
                    if not data:
                        break
                    dst.sendall(data)
            except OSError:
                pass
            finally:
                for s in (src, dst):
                    try:
                        s.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
        threading.Thread(target=pipe, args=(upstream, client), daemon=True).start()
        pipe(client, upstream)

    def close(self):
        self.sock.close()


def tls_files(directory, host="localhost"):
    """``(ca.pem, server.pem, server.key)`` in ``directory`` for 127.0.0.1 and ``host``."""
    from pathlib import Path
    paths = [Path(directory, name) for name in ("ca.pem", "server.pem", "server.key")]
    for path, data in zip(paths, _tls_material(host)):
        path.write_bytes(data)
    return tuple(map(str, paths))


@functools.lru_cache(maxsize=None)  # RSA keys take long to make; one set per host serves every test
def _tls_material(host):
    """The contents of those files, made with the openssl CLI."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    if not shutil.which("openssl"):
        import pytest
        pytest.skip("openssl CLI not available")
    run = lambda *a: subprocess.run(["openssl", *a], check=True, capture_output=True)  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        ext = f"{d}/ext.cnf"
        with open(ext, "w") as f:
            f.write(f"subjectAltName=IP:127.0.0.1,DNS:{host}\nbasicConstraints=critical,CA:FALSE\n"
                    "keyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n"
                    "authorityKeyIdentifier=keyid\nsubjectKeyIdentifier=hash\n")
        run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=test-ca",
            "-keyout", f"{d}/ca.key", "-out", f"{d}/ca.pem",
            "-addext", "basicConstraints=critical,CA:TRUE", "-addext", "keyUsage=critical,keyCertSign,cRLSign")
        run("req", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost", "-keyout", f"{d}/server.key",
            "-out", f"{d}/server.csr")
        run("x509", "-req", "-in", f"{d}/server.csr", "-CA", f"{d}/ca.pem", "-CAkey", f"{d}/ca.key",
            "-CAcreateserial", "-days", "2", "-extfile", ext, "-out", f"{d}/server.pem")
        return tuple(Path(d, name).read_bytes() for name in ("ca.pem", "server.pem", "server.key"))
