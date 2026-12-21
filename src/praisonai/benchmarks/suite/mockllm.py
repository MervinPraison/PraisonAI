"""Instant OpenAI-compatible mock LLM server for benchmarks (stdlib only).

Answers ``POST /v1/chat/completions`` immediately, so every millisecond a
benchmark measures is framework or SDK time, never model time.

Behaviour
- No ``tools`` in the request, or the last message is a tool result:
  returns the text ``"Hello world"`` (JSON, or SSE when ``stream`` is true).
- ``tools`` present and no tool result yet: returns one tool call to the
  first tool, with arguments ``{"city": "Paris-<n>"}`` (n = request count). Each tool round trip is
  therefore exactly two requests, which lets the suite count redundant calls.
- ``GET /stats`` returns ``{"requests": n}``; ``POST /reset`` zeroes it and
  the capture log; ``POST /reset?chunks=N`` also sets the number of content
  chunks per streamed reply. ``GET /captured`` returns the request bodies captured since
  the last reset (only the most recent 2,000 are kept).

Live mode (``--upstream https://api.openai.com/v1``) relays every request to
the real provider instead, still counting requests and summing the provider's
reported token usage, so the same workloads give end-to-end numbers.

Used as ``HTTP(S)_PROXY`` for the benchmarked process, it refuses and counts
every other outbound connection (``outbound`` in ``/stats``), which exposes
telemetry or update checks a framework makes during a run.

Also serves ``POST /v1/responses`` minimally for SDKs that default to the
Responses API, so a misconfigured adapter fails loudly instead of hanging.

Run: ``python mockllm.py --port 18080``. It uses ``asyncio.start_server``
with a 4,096-connection backlog: the stdlib ``ThreadingHTTPServer`` has a
backlog of 5, which capped earlier concurrency measurements at ~30 req/s.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import deque

REPLY = "Hello world"
STATE = {"requests": 0, "captured": deque(maxlen=2000), "chunks": 2, "outbound": {},
         "upstream": None, "upstream_key": None, "usage": {"input_tokens": 0, "output_tokens": 0},
         "upstream_errors": 0}


def _forward(path: str, raw: bytes, stream: bool) -> tuple[bytes, str, str]:
    """Live mode: relay the request to the real provider and record token usage."""
    import urllib.request
    import urllib.error
    url = STATE["upstream"].rstrip("/") + "/" + path.split("/v1/", 1)[1]
    req = urllib.request.Request(url, data=raw, method="POST", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {STATE['upstream_key']}"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            out, ctype, status = r.read(), r.headers.get("Content-Type", "application/json"), "200 OK"
    except urllib.error.HTTPError as e:
        STATE["upstream_errors"] += 1
        return e.read(), "application/json", f"{e.code} Upstream Error"
    try:
        if stream:
            for line in out.decode().splitlines():
                if line.startswith("data: {") and '"usage"' in line:
                    u = json.loads(line[6:]).get("usage") or {}
                    STATE["usage"]["input_tokens"] += u.get("prompt_tokens", 0) or 0
                    STATE["usage"]["output_tokens"] += u.get("completion_tokens", 0) or 0
        else:
            u = json.loads(out).get("usage") or {}
            STATE["usage"]["input_tokens"] += u.get("prompt_tokens", u.get("input_tokens", 0)) or 0
            STATE["usage"]["output_tokens"] += u.get("completion_tokens", u.get("output_tokens", 0)) or 0
    except Exception:
        pass
    return out, ctype, status


def _completion(model: str, message: dict, finish: str) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


def _chunk(model: str, delta: dict, finish=None, usage=None) -> bytes:
    body = {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}],
    }
    if usage is not None:
        body["usage"] = usage
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def _wants_tool_call(body: dict) -> bool:
    tools = body.get("tools") or []
    if not tools:
        return False
    msgs = body.get("messages") or []
    return not any(m.get("role") == "tool" for m in msgs)


def _tool_name(body: dict) -> str:
    tool = (body.get("tools") or [{}])[0]
    return (tool.get("function") or {}).get("name") or tool.get("name") or "tool"


def _chat(body: dict) -> tuple[bytes, str]:
    model = body.get("model") or "gpt-4o-mini"
    stream = bool(body.get("stream"))
    if _wants_tool_call(body):
        call = {
            "id": "call_mock_1",
            "type": "function",
            # A distinct city per call: identical repeated arguments trip loop
            # detectors (PraisonAI's doom-loop guard counts across tasks).
            "function": {"name": _tool_name(body), "arguments": json.dumps({"city": f"Paris-{STATE['requests']}"})},
        }
        if not stream:
            msg = {"role": "assistant", "content": None, "tool_calls": [call]}
            return json.dumps(_completion(model, msg, "tool_calls")).encode(), "application/json"
        parts = [
            _chunk(model, {"role": "assistant", "content": None,
                           "tool_calls": [{"index": 0, "id": call["id"], "type": "function",
                                           "function": {"name": call["function"]["name"], "arguments": ""}}]}),
            _chunk(model, {"tool_calls": [{"index": 0, "function": {"arguments": call["function"]["arguments"]}}]}),
            _chunk(model, {}, "tool_calls"),
        ]
        return b"".join(parts) + b"data: [DONE]\n\n", "text/event-stream"
    if not stream:
        msg = {"role": "assistant", "content": REPLY}
        return json.dumps(_completion(model, msg, "stop")).encode(), "application/json"
    n = STATE["chunks"]
    pieces = [_chunk(model, {"role": "assistant", "content": ""})]
    words = ["Hello", " world"] if n <= 2 else [" tok"] * n
    for w in words:
        pieces.append(_chunk(model, {"content": w}))
    pieces.append(_chunk(model, {}, "stop"))
    so = body.get("stream_options") or {}
    if so.get("include_usage"):
        pieces.append(b"data: " + json.dumps({
            "id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": int(time.time()),
            "model": model, "choices": [],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}).encode() + b"\n\n")
    return b"".join(pieces) + b"data: [DONE]\n\n", "text/event-stream"


def _responses(body: dict) -> bytes:
    return json.dumps({
        "id": "resp_mock", "object": "response", "created_at": int(time.time()), "status": "completed",
        "model": body.get("model") or "gpt-4o-mini",
        "output": [{"type": "message", "id": "msg_mock", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": REPLY, "annotations": []}]}],
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }).encode()


async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while True:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin-1").split("\r\n")
            method, path, _ = lines[0].split(" ", 2)
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            raw = b""
            if "content-length" in headers:
                raw = await reader.readexactly(int(headers["content-length"]))
            elif headers.get("transfer-encoding", "").lower() == "chunked":
                buf = bytearray()
                while True:
                    size = int((await reader.readuntil(b"\r\n")).strip().split(b";")[0], 16)
                    if size == 0:
                        await reader.readuntil(b"\r\n")
                        break
                    buf += await reader.readexactly(size)
                    await reader.readexactly(2)
                raw = bytes(buf)
            status, ctype = "200 OK", "application/json"
            if method == "CONNECT" or path.startswith("http://") or path.startswith("https://"):
                # Used as HTTP(S)_PROXY: record and refuse any non-mock outbound call
                # (telemetry, version checks), so they show up in results.
                host = path.split("://", 1)[-1].split("/", 1)[0]
                STATE["outbound"][host] = STATE["outbound"].get(host, 0) + 1
                writer.write(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
                break
            path, _, query = path.partition("?")
            if STATE["upstream"] and method == "POST" and path.startswith("/v1/"):
                body = json.loads(raw or b"{}")
                STATE["requests"] += 1
                STATE["captured"].append(body)
                out, ctype, status = await asyncio.to_thread(_forward, path, raw, bool(body.get("stream")))
            elif method == "POST" and path.endswith("/chat/completions"):
                body = json.loads(raw or b"{}")
                STATE["requests"] += 1
                STATE["captured"].append(body)
                out, ctype = _chat(body)
            elif method == "POST" and path.endswith("/responses"):
                body = json.loads(raw or b"{}")
                STATE["requests"] += 1
                STATE["captured"].append(body)
                out = _responses(body)
            elif path == "/stats":
                out = json.dumps({"requests": STATE["requests"], "outbound": STATE["outbound"],
                                  "usage": STATE["usage"], "upstream_errors": STATE["upstream_errors"]}).encode()
            elif path == "/captured":
                out = json.dumps(list(STATE["captured"])).encode()
            elif path == "/reset":
                if "chunks=" in query:
                    STATE["chunks"] = int(query.split("chunks=", 1)[1].split("&", 1)[0])
                STATE["requests"] = 0
                STATE["captured"].clear()
                STATE["usage"] = {"input_tokens": 0, "output_tokens": 0}
                out = b'{"ok": true}'
            elif path.endswith("/models"):
                out = json.dumps({"object": "list", "data": [{"id": "gpt-4o-mini", "object": "model"}]}).encode()
            else:
                status, out = "404 Not Found", b'{"error": {"message": "not found"}}'
            keep = headers.get("connection", "").lower() != "close"
            writer.write(
                f"HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {len(out)}\r\n"
                f"Connection: {'keep-alive' if keep else 'close'}\r\n\r\n".encode() + out
            )
            await writer.drain()
            if not keep:
                break
    except (asyncio.IncompleteReadError, ConnectionError, ValueError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def main(host: str, port: int) -> None:
    server = await asyncio.start_server(_handle, host, port, backlog=4096, limit=2**24)
    print(f"mockllm listening on http://{host}:{port}/v1", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--chunks", type=int, default=2, help="content chunks per streamed reply")
    ap.add_argument("--upstream", help="live mode: relay to this OpenAI-compatible base URL")
    ap.add_argument("--upstream-key-env", default="OPENAI_API_KEY")
    a = ap.parse_args()
    STATE["chunks"] = a.chunks
    if a.upstream:
        import os
        STATE["upstream"], STATE["upstream_key"] = a.upstream, os.environ.get(a.upstream_key_env, "")
    try:
        import uvloop  # optional, faster when present
        uvloop.install()
    except Exception:
        pass
    asyncio.run(main(a.host, a.port))
