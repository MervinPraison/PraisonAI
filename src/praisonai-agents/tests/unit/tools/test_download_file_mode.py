"""download_file must leave the saved file with normal permissions."""
import contextlib
import errno
import os
import stat
import struct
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


def test_setuid_bits_are_not_copied(tools, tmp_path):
    target = tmp_path / "tool"
    target.write_text("old")
    os.chmod(target, 0o6755)
    if _mode(target) != 0o6755:
        pytest.skip("filesystem does not keep setuid/setgid bits")
    result = tools.download_file("https://example.com/tool", "tool")
    assert result["success"], result
    assert _mode(target) == 0o755


def test_new_file_mode_does_not_touch_umask(tools, tmp_path, monkeypatch, umask_022):
    calls = []
    real_umask = os.umask
    monkeypatch.setattr(os, "umask", lambda m: calls.append(m) or real_umask(m))
    result = tools.download_file("https://example.com/b.txt", "b.txt")
    assert result["success"], result
    assert calls == []
    assert _mode(tmp_path / "b.txt") == 0o644
    assert sorted(p.name for p in tmp_path.iterdir()) == ["b.txt"]


def _acl_xattr(entries):
    # Binary system.posix_acl_* format, version 2: (tag, perm, id) entries.
    entry = struct.Struct("<HHI")
    return struct.pack("<I", 2) + b"".join(entry.pack(*e) for e in entries)


def _access_acl(path):
    try:
        return os.getxattr(str(path), "system.posix_acl_access")
    except OSError:
        return None


@pytest.mark.parametrize("named", [None, 12345])
def test_replacing_keeps_the_old_access_acl(tools, tmp_path, umask_022, named):
    # The directory grants uid 54321 rw by default; the old file does not.
    any_id = 0xFFFFFFFF
    try:
        os.setxattr(str(tmp_path), "system.posix_acl_default", _acl_xattr(
            [(0x01, 6, any_id), (0x02, 6, 54321), (0x04, 4, any_id),
             (0x10, 6, any_id), (0x20, 0, any_id)]))
    except (AttributeError, OSError):
        pytest.skip("POSIX ACLs not supported here")
    target = tmp_path / "shared.txt"
    target.write_text("old")
    if named is None:
        os.removexattr(str(target), "system.posix_acl_access")
    else:
        os.setxattr(str(target), "system.posix_acl_access", _acl_xattr(
            [(0x01, 6, any_id), (0x02, 4, named), (0x04, 4, any_id),
             (0x10, 4, any_id), (0x20, 0, any_id)]))
    os.chmod(target, 0o640)
    before = _access_acl(target)
    result = tools.download_file("https://example.com/shared.txt", "shared.txt")
    assert result["success"], result
    assert target.read_bytes() == b"hello"
    assert _access_acl(target) == before
    assert _mode(target) == 0o640


def test_replacing_keeps_the_old_group(tools, tmp_path):
    other = [g for g in os.getgroups() if g != os.getegid()]
    if not other or not hasattr(os, "chown"):
        pytest.skip("needs a second group")
    target = tmp_path / "group.txt"
    target.write_text("old")
    os.chown(target, -1, other[0])
    os.chmod(target, 0o640)
    result = tools.download_file("https://example.com/group.txt", "group.txt")
    assert result["success"], result
    assert os.stat(target).st_gid == other[0]
    assert _mode(target) == 0o640


def test_group_bits_dropped_if_group_cannot_be_kept(tools, tmp_path, monkeypatch):
    other = [g for g in os.getgroups() if g != os.getegid()]
    if not other or not hasattr(os, "fchown"):
        pytest.skip("needs a second group")
    target = tmp_path / "group.txt"
    target.write_text("old")
    os.chown(target, -1, other[0])
    os.chmod(target, 0o664)

    def fchown(fd, uid, gid):
        raise PermissionError(errno.EPERM, "not allowed")

    monkeypatch.setattr(os, "fchown", fchown)
    result = tools.download_file("https://example.com/group.txt", "group.txt")
    assert result["success"], result
    assert os.stat(target).st_gid == os.getegid()
    assert _mode(target) == 0o604


def test_old_acl_not_installed_if_group_cannot_be_kept(tools, tmp_path, monkeypatch):
    other = [g for g in os.getgroups() if g != os.getegid()]
    if not other or not hasattr(os, "fchown"):
        pytest.skip("needs a second group")
    any_id = 0xFFFFFFFF
    target = tmp_path / "shared.txt"
    target.write_text("old")
    try:
        os.setxattr(str(target), "system.posix_acl_access", _acl_xattr(
            [(0x01, 6, any_id), (0x02, 4, 12345), (0x04, 6, any_id),
             (0x10, 6, any_id), (0x20, 0, any_id)]))
    except (AttributeError, OSError):
        pytest.skip("POSIX ACLs not supported here")
    os.chown(target, -1, other[0])
    os.chmod(target, 0o660)

    def fchown(fd, uid, gid):
        raise PermissionError(errno.EPERM, "not allowed")

    # The old ACL's mask would give our group rw on the staging file.
    installed = []
    real_setxattr = os.setxattr
    monkeypatch.setattr(os, "fchown", fchown)
    monkeypatch.setattr(os, "setxattr", lambda p, n, *a, **kw: (
        installed.append(n), real_setxattr(p, n, *a, **kw)))
    result = tools.download_file("https://example.com/shared.txt", "shared.txt")
    assert result["success"], result
    assert installed == []
    assert _access_acl(target) is None
    assert _mode(target) == 0o600


def test_replacing_reads_acl_from_the_opened_file(tools, tmp_path, monkeypatch):
    if not hasattr(os, "getxattr"):
        pytest.skip("no xattr support")
    target = tmp_path / "f.txt"
    target.write_text("old")
    os.chmod(target, 0o640)
    sources = []
    real_getxattr = os.getxattr

    def getxattr(p, n, *a, **kw):
        sources.append(p)
        return real_getxattr(p, n, *a, **kw)

    monkeypatch.setattr(os, "getxattr", getxattr)
    result = tools.download_file("https://example.com/f.txt", "f.txt")
    assert result["success"], result
    assert sources and all(isinstance(p, int) for p in sources), sources
    assert _mode(target) == 0o640


def test_symlinked_destination_is_treated_as_new(tools, tmp_path, umask_022):
    real = tmp_path / "real.sh"
    real.write_text("old")
    os.chmod(real, 0o755)
    os.symlink(real, tmp_path / "link.sh")
    result = tools.download_file("https://example.com/link.sh", "link.sh")
    assert result["success"], result
    link = tmp_path / "link.sh"
    assert not link.is_symlink()
    assert link.read_bytes() == b"hello"
    assert _mode(link) == 0o644
    assert real.read_text() == "old"


def _acl_entries(blob):
    entry = struct.Struct("<HHI")
    return {(tag, uid): perm for tag, perm, uid in entry.iter_unpack(blob[4:])}


def test_unreadable_destination_stays_private(tools, tmp_path, monkeypatch, umask_022):
    from praisonaiagents.tools import file_tools
    # The directory grants uid 54321 rw by default, which the staging file
    # inherits; keeping it 0600 must leave that entry masked.
    any_id = 0xFFFFFFFF
    try:
        os.setxattr(str(tmp_path), "system.posix_acl_default", _acl_xattr(
            [(0x01, 6, any_id), (0x02, 6, 54321), (0x04, 4, any_id),
             (0x10, 6, any_id), (0x20, 0, any_id)]))
    except (AttributeError, OSError):
        pytest.skip("POSIX ACLs not supported here")
    target = tmp_path / "wo.txt"
    target.write_text("old")
    os.chmod(target, 0o200)
    real_open = os.open

    def deny(path, flags, *a, **kw):
        # Root can open anything, so refuse reads of the old file here.
        if os.fspath(path) == str(target) and not flags & (os.O_WRONLY | os.O_RDWR):
            raise PermissionError(errno.EACCES, "denied")
        return real_open(path, flags, *a, **kw)

    monkeypatch.setattr(file_tools.os, "open", deny)
    result = tools.download_file("https://example.com/wo.txt", "wo.txt")
    assert result["success"], result
    assert target.read_bytes() == b"hello"
    assert _mode(target) == 0o600
    acl = _access_acl(target)
    assert acl is not None
    entries = _acl_entries(acl)
    assert entries[(0x02, 54321)] == 6
    assert entries[(0x10, any_id)] == 0


def test_new_download_honours_default_acl(tools, tmp_path, umask_022):
    # Default ACL user::rw-,group::---,other::--- (binary xattr format v2).
    entry = struct.Struct("<HHI")
    acl = struct.pack("<I", 2) + b"".join(
        entry.pack(tag, perm, 0xFFFFFFFF) for tag, perm in ((0x01, 6), (0x04, 0), (0x20, 0))
    )
    try:
        os.setxattr(str(tmp_path), "system.posix_acl_default", acl)
    except (AttributeError, OSError):
        pytest.skip("POSIX ACLs not supported here")
    result = tools.download_file("https://example.com/e.txt", "e.txt")
    assert result["success"], result
    assert _mode(tmp_path / "e.txt") == 0o600


def test_data_is_flushed_before_mode_is_widened(tools, tmp_path, monkeypatch, umask_022):
    if not hasattr(os, "fchmod"):
        pytest.skip("no os.fchmod")
    sizes = []
    real_fchmod = os.fchmod

    def fchmod(fd, mode):
        sizes.append(os.fstat(fd).st_size)
        real_fchmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", fchmod)
    result = tools.download_file("https://example.com/f.txt", "f.txt")
    assert result["success"], result
    assert sizes == [5]


def test_data_is_flushed_before_old_acl_is_copied(tools, tmp_path, monkeypatch):
    from praisonaiagents.tools import file_tools
    target = tmp_path / "g.txt"
    target.write_text("old")
    sizes = []
    real_match = file_tools._match_existing_file

    def match(fd, *args):
        sizes.append(os.fstat(fd).st_size)
        return real_match(fd, *args)

    monkeypatch.setattr(file_tools, "_match_existing_file", match)
    result = tools.download_file("https://example.com/g.txt", "g.txt")
    assert result["success"], result
    assert sizes == [5]


def test_mode_is_set_on_the_descriptor(tools, tmp_path, monkeypatch, umask_022):
    if not hasattr(os, "fchmod"):
        pytest.skip("no os.fchmod")
    chmods = []
    monkeypatch.setattr(os, "chmod", lambda *a, **kw: chmods.append(a))
    result = tools.download_file("https://example.com/c.txt", "c.txt")
    assert result["success"], result
    assert chmods == []
    assert _mode(tmp_path / "c.txt") == 0o644


def test_falls_back_to_chmod_without_fchmod(tools, tmp_path, monkeypatch, umask_022):
    monkeypatch.delattr(os, "fchmod", raising=False)
    result = tools.download_file("https://example.com/d.txt", "d.txt")
    assert result["success"], result
    assert _mode(tmp_path / "d.txt") == 0o644
