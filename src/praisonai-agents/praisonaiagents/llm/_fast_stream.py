"""A chat completion or responses stream of the fast path: stands in for ``openai.Stream`` / ``AsyncStream``.

Server-sent events are read from a transport body and yielded as views, so
that streaming imports the openai SDK only when something goes wrong or an event
needs an SDK object.
"""

import json
import socket

from ._fast_views import parse_chunk
from .protocols import LLMTransportError

_DONE = object()


class _Events:
    """Splits bytes into the data of each server-sent event."""

    def __init__(self):
        self._tail, self._data, self._eat_lf = [], [], False  # unfinished line, unfinished event, pending CRLF

    def feed(self, chunk):
        """The data of the events that ``chunk`` completes; ``b""`` is the end of the stream.

        As in the SDK, an event whose blank line never arrived is dropped.
        """
        if self._eat_lf and chunk:
            self._eat_lf = False
            if chunk[:1] == b"\n":
                chunk = chunk[1:]
                if not chunk:
                    return []
        if chunk and b"\n" not in chunk and b"\r" not in chunk:
            self._tail.append(chunk)  # joined once the line ends, so a long line is scanned once
            return []
        lines = (b"".join(self._tail) + chunk).splitlines(keepends=True)
        self._tail = []
        if chunk and lines:
            if not lines[-1].endswith((b"\n", b"\r")):  # half a line
                self._tail = [lines.pop()]
            elif lines[-1].endswith(b"\r"):  # standalone CR, or first half of a split CRLF
                self._eat_lf = True
        found = []
        data = self._data
        for line in lines:
            line = line.rstrip(b"\r\n")
            if not line:
                if data:
                    if len(data) == 1:
                        found.append(data[0].decode("utf-8", "replace"))
                    else:
                        found.append(b"\n".join(data).decode("utf-8", "replace"))
                    data.clear()
                continue
            if line.startswith(b"data: "):
                data.append(line[6:])
            elif line.startswith(b"data:"):
                data.append(line[5:])
            elif line == b"data":
                data.append(b"")
        return found


def _sdk_error(url, error):
    """The exception the installed SDK raises when reading a stream fails."""
    from ._fast_client import _HTTPX_ERRORS, _sdk_tools
    tools = _sdk_tools()
    hx, openai = tools.hx, tools.openai
    cause = getattr(hx, _HTTPX_ERRORS.get(error.kind, "ReadError"))(str(error))
    cause.__cause__ = error.__cause__ or error
    if not hasattr(openai._streaming, "request_exceptions"):
        return cause  # an SDK that lets the http client's error through
    wrapped = openai.APITimeoutError if error.kind.endswith("_timeout") else openai.APIConnectionError
    exc = wrapped(request=hx.Request("POST", url))
    exc.__cause__ = cause
    return exc


def _chunk(url, text, parse=parse_chunk):
    """The item an event holds, ``_DONE`` at the end marker; raises the SDK's error event."""
    if text.startswith("[DONE]"):
        return _DONE
    data = json.loads(text)
    if isinstance(data, dict) and "error" in data and data["error"]:
        from ._fast_client import _sdk_tools
        tools = _sdk_tools()
        error = data["error"]
        message = error.get("message") if isinstance(error, dict) else None
        if not message or not isinstance(message, str):
            message = "An error occurred during streaming"
        raise tools.openai.APIError(message=message, request=tools.hx.Request("POST", url), body=error)
    return parse(data)


class _WakeSocket:
    """Proxy for ``get_extra_info("socket")`` that signals the wake event before ``shutdown``."""

    def __init__(self, sock, wake):
        self._sock, self._wake = sock, wake

    def shutdown(self, how):
        self._wake.set()
        return self._sock.shutdown(how)

    def __getattr__(self, name):
        return getattr(self._sock, name)


class _Socket:
    """``response.extensions["network_stream"]``, which ``utils.turn_limit`` uses to wake a blocked read."""

    def __init__(self, sock, wake=None):
        self._sock = _WakeSocket(sock, wake) if wake is not None else sock

    def get_extra_info(self, name):
        return self._sock if name == "socket" else None


class _Response:
    """The parts of the SDK stream's ``.response`` that are read here."""

    http_version = "HTTP/1.1"

    def __init__(self, status, headers, body):
        self.status_code = status
        self.headers = {name.lower(): value for name, value in headers}
        sock = getattr(body, "sock", None)
        wake = getattr(body, "_wake", None)
        self.extensions = {"network_stream": _Socket(sock, wake)} if isinstance(sock, socket.socket) else {}


class FastStream:
    """Stands in for ``openai.Stream``."""

    def __init__(self, url, status, headers, body, parse=parse_chunk):
        self.response = _Response(status, headers, body)
        self._body = body
        self._iterator = self._read(url, body, parse)  # holds no reference to self: no cycle

    @staticmethod
    def _read(url, body, parse=parse_chunk):
        events = _Events()
        try:
            while True:
                try:
                    data = body.read_chunk()
                except LLMTransportError as e:
                    error = _sdk_error(url, e)
                    raise error from error.__cause__
                for text in events.feed(data):
                    chunk = _chunk(url, text, parse)
                    if chunk is _DONE:
                        body.drain()
                        return
                    yield chunk
                if not data:
                    return
        finally:
            body.close()

    def __next__(self):
        return next(self._iterator)

    def __iter__(self):
        for chunk in self._iterator:  # not ``yield from``: leaving this loop must not close the stream
            yield chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        """Release the connection; safe from another thread while a read is blocked."""
        self._body.close()

    def __del__(self):
        body = getattr(self, "_body", None)
        if body is not None:
            body.close()


class AsyncFastStream:
    """Stands in for ``openai.AsyncStream``."""

    def __init__(self, url, status, headers, body, parse=parse_chunk):
        self.response = _Response(status, headers, body)
        self._body = body
        self._iterator = self._read(url, body, parse)

    @staticmethod
    async def _read(url, body, parse=parse_chunk):
        events = _Events()
        try:
            while True:
                try:
                    data = await body.read_chunk()
                except LLMTransportError as e:
                    error = _sdk_error(url, e)
                    raise error from error.__cause__
                for text in events.feed(data):
                    chunk = _chunk(url, text, parse)
                    if chunk is _DONE:
                        await body.drain()
                        return
                    yield chunk
                if not data:
                    return
        finally:
            body.close()

    async def __anext__(self):
        return await self._iterator.__anext__()

    async def __aiter__(self):
        async for chunk in self._iterator:
            yield chunk

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        await self.close()

    async def close(self):
        self._body.close()

    async def aclose(self):
        await self.close()
