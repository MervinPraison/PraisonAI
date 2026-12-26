"""download_file must leave the saved file with normal permissions."""
import contextlib
import os
import stat
import sys

import pytest

pytest.importorskip("httpx")

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")


class _Response:
    headers = {"content-length": "5"}
    on_chunk = None

    def raise_for_status(self):
        pass

    def iter_bytes(self, chunk_size=8192):
        if self.on_chunk:
            self.on_chunk()
        yield b"hello"


@pytest.fixture
def tools(monkeypatch, tmp_path):
    from praisonaiagents.approval import (
        get_approval_registry,
        reset_yaml_approved_tools,
        set_yaml_approved_tools,
    )
    from praisonaiagents.tools import url_safety
    from praisonaiagents.tools.file_tools import FileTools

    @contextlib.contextmanager
    def fake_stream(url, **kwargs):
        yield _Response()

    monkeypatch.setenv("PRAISONAI_MAX_DOWNLOAD_BYTES", "1000")
    monkeypatch.setattr(url_safety, "is_safe_http_url", lambda url, **kw: True)
    monkeypatch.setattr(url_safety, "safe_stream", fake_stream)
    ft = FileTools()
    monkeypatch.setattr(ft, "_require_workspace_access", lambda write=False: None)
    monkeypatch.setattr(ft, "_validate_path", lambda p: str(tmp_path / p))
    registry = get_approval_registry()
    approved = registry._approved_context.set(None)
    token = set_yaml_approved_tools(["download_file"])
    try:
        yield ft
    finally:
        reset_yaml_approved_tools(token)
        registry._approved_context.reset(approved)


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_new_download_follows_umask(tools, tmp_path, umask_022):
    result = tools.download_file("https://example.com/a.txt", "a.txt")
    assert result["success"], result
    assert (tmp_path / "a.txt").read_bytes() == b"hello"
    assert _mode(tmp_path / "a.txt") == 0o644


def test_download_over_existing_file_keeps_its_mode(tools, tmp_path):
    target = tmp_path / "run.sh"
    target.write_text("old")
    os.chmod(target, 0o755)
    result = tools.download_file("https://example.com/run.sh", "run.sh")
    assert result["success"], result
    assert target.read_bytes() == b"hello"
    assert _mode(target) == 0o755


def test_partial_download_is_private(tools, tmp_path, monkeypatch, umask_022):
    target = tmp_path / "secret.txt"
    target.write_text("old")
    os.chmod(target, 0o600)
    seen = {}

    def check_temp_file():
        for entry in tmp_path.iterdir():
            if entry != target:
                seen[entry.name] = _mode(entry)

    monkeypatch.setattr(_Response, "on_chunk", staticmethod(check_temp_file))
    result = tools.download_file("https://example.com/secret.txt", "secret.txt")
    assert result["success"], result
    assert seen and set(seen.values()) == {0o600}, seen
    assert _mode(target) == 0o600


def test_long_destination_name(tools, tmp_path):
    name = "a" * 240 + ".txt"
    result = tools.download_file("https://example.com/f", name)
    assert result["success"], result
    assert (tmp_path / name).read_bytes() == b"hello"
