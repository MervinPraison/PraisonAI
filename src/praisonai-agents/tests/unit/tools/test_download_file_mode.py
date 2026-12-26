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

    def raise_for_status(self):
        pass

    def iter_bytes(self, chunk_size=8192):
        yield b"hello"


@pytest.fixture
def tools(monkeypatch, tmp_path):
    from praisonaiagents.approval import reset_yaml_approved_tools, set_yaml_approved_tools
    from praisonaiagents.tools import url_safety
    from praisonaiagents.tools.file_tools import FileTools

    @contextlib.contextmanager
    def fake_stream(url, **kwargs):
        yield _Response()

    monkeypatch.setattr(url_safety, "is_safe_http_url", lambda url, **kw: True)
    monkeypatch.setattr(url_safety, "safe_stream", fake_stream)
    ft = FileTools()
    monkeypatch.setattr(ft, "_require_workspace_access", lambda write=False: None)
    monkeypatch.setattr(ft, "_validate_path", lambda p: str(tmp_path / p))
    token = set_yaml_approved_tools(["download_file"])
    try:
        yield ft
    finally:
        reset_yaml_approved_tools(token)


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def test_new_download_follows_umask(tools, tmp_path):
    old = os.umask(0o022)
    try:
        result = tools.download_file("https://example.com/a.txt", "a.txt")
    finally:
        os.umask(old)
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
