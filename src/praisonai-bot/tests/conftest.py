"""Pytest configuration for praisonai-bot package tests."""

from __future__ import annotations

import asyncio
import os
import selectors
import sys
import time
from pathlib import Path

import pytest

_BOT_ROOT = Path(__file__).resolve().parents[1]
_MONOREPO_SRC = _BOT_ROOT.parent

for _pkg in ("praisonai-agents", "praisonai-code", "praisonai-bot"):
    _path = str(_MONOREPO_SRC / _pkg)
    if _path not in sys.path:
        sys.path.insert(0, _path)

# LiteLLM reads its bundled price list instead of fetching one, as in praisonai-agents.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


@pytest.fixture(autouse=True)
def _keep_registered_secrets_per_test():
    """Forget the secrets a test registered, or they mask later tests' output.

    The registry is process-wide: a key such as ``test`` would mask that
    word in every log that follows.
    """
    def registry():
        return getattr(sys.modules.get("praisonaiagents.secrets"), "redaction_values", set())

    before = set(registry())
    yield
    registry().intersection_update(before)


_fingerprints: dict = {}


@pytest.fixture(autouse=True)
def _fingerprint_the_packages_once(monkeypatch):
    """Read the fingerprint of the installed packages once per run.

    Every session manager runs ``git`` and walks both packages for it, and the
    packages do not change while the tests run. Other directories are read each time.
    """
    commands = sys.modules.get("praisonai_bot.bots._commands")
    if commands is None:
        return
    real = commands._fingerprint_dir
    packages = {os.path.dirname(os.path.abspath(module.__file__))
                for name in ("praisonai_bot", "praisonaiagents")
                if getattr(module := sys.modules.get(name), "__file__", None)}

    def fingerprint(directory):
        if directory not in packages:
            return real(directory)
        if not _fingerprints.get(directory):
            _fingerprints[directory] = real(directory)
        return _fingerprints[directory]

    monkeypatch.setattr(commands, "_fingerprint_dir", fingerprint)


@pytest.fixture
def advance_time(monkeypatch):
    """``advance_time(seconds)`` moves ``time.time()`` on instead of sleeping."""
    real, offset = time.time, [0.0]
    monkeypatch.setattr(time, "time", lambda: real() + offset[0])

    def advance(seconds):
        offset[0] += seconds

    return advance


@pytest.fixture
def skip_waits(monkeypatch):
    """An event loop with nothing to do jumps to its next timer.

    ``loop.time()`` and ``time.monotonic()`` move on by the skipped time, so
    code sees the full wait. A loop that uses a thread pool waits as usual.
    """
    monotonic, select = time.monotonic, selectors.DefaultSelector.select
    offset = [0.0]

    def skipping_select(self, timeout=None):
        loop = asyncio._get_running_loop()
        if not timeout or loop is None or loop._default_executor is not None:
            return select(self, timeout)
        events = select(self, 0)
        if not events:
            offset[0] += timeout
        return events

    monkeypatch.setattr(time, "monotonic", lambda: monotonic() + offset[0])
    monkeypatch.setattr(selectors.DefaultSelector, "select", skipping_select)


@pytest.fixture(scope="module")
def _catalogue_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("catalogue")


@pytest.fixture
def model_catalogue_cache(monkeypatch, _catalogue_dir):
    """Share the on-disk model catalogue between the tests of a module.

    With a new home for each test, every test would build and write it again.
    """
    try:
        from praisonai_code.llm import catalogue
    except ImportError:
        return  # praisonai-code is optional here, and without it nothing is cached
    monkeypatch.setattr(catalogue, "_default_cache_dir", lambda: _catalogue_dir)


@pytest.fixture
def is_gone():
    """``is_gone(pid)``: the process can no longer do anything."""
    def check(pid):
        if os.name != "posix":
            return False  # signal 0 would end the process on Windows
        try:
            os.kill(pid, 0)
            # Killed, but its new parent has not collected it yet.
            return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] == "Z"
        except ProcessLookupError:
            return True
        except FileNotFoundError:
            # Collected between the signal and the read. Without /proc, this says nothing.
            return os.path.isdir("/proc/self")
        except OSError:
            return False

    return check


@pytest.fixture
def provider(monkeypatch):
    """A model provider that rejects every request, first because of the key.

    ``answers`` are the messages it sends before that.
    """
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Provider(BaseHTTPRequestHandler):
        status, code, text = 401, "invalid_api_key", "token expired"
        answers: list = []

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            reply, status = {"error": {"message": self.text, "code": self.code}}, self.status
            if self.answers:
                message = {"role": "assistant", "content": None, **self.answers.pop(0)}
                reply, status = {"id": "1", "object": "chat.completion", "created": 1, "model": "m", "choices": [
                    {"index": 0, "message": message, "finish_reason": "stop"}]}, 200
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("retry-after", "7200")
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1")
    yield Provider
    server.shutdown()
    server.server_close()
