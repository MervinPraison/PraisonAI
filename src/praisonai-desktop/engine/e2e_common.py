"""Shared by the manual E2E scripts: start the engine and call its HTTP API."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

ENGINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")
PORT_MARKER = "PRAISONAI_PORT="


def req(port: int, path: str, payload=None, method=None, *, timeout: float = 60, headers=None):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method or ("POST" if data is not None else "GET"),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        body = resp.read().decode()
        return resp.status, json.loads(body) if body else {}


def req_or_error(port: int, path: str, payload=None, method=None, *, timeout: float = 60, error_chars=None):
    """Like ``req`` from the app's origin, but an HTTP error is returned, not raised."""
    try:
        return req(port, path, payload, method, timeout=timeout, headers={"Origin": "http://tauri.localhost"})
    except urllib.error.HTTPError as exc:
        body = exc.read().decode()
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"error": body[:error_chars]}


def start_engine(data: str, exited: str = "FAIL engine exited"):
    """Return ``(process, port)``; the port is None when none is announced in 90 s."""
    proc = subprocess.Popen(
        [sys.executable, "-u", ENGINE],
        env=dict(os.environ, PRAISONAI_DESKTOP_HOME=data),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.time() + 90
    while time.time() < deadline:
        line = proc.stdout.readline()
        if not line:
            print(exited)
            proc.wait()
            raise SystemExit(1)
        if PORT_MARKER in line:
            return proc, int(line.split(PORT_MARKER, 1)[1].strip())
    return proc, None
