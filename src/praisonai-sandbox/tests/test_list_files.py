"""The local sandboxes list files the same way: paths relative to the sandbox folder."""
import asyncio
import os
import sys
from unittest.mock import Mock, patch

import pytest


def _subprocess_sandbox():
    from praisonai_sandbox.subprocess import SubprocessSandbox

    return SubprocessSandbox()


def _sandlock_sandbox():
    fake = Mock()
    fake.landlock_abi_version.return_value = 6
    fake.min_landlock_abi.return_value = 6
    sys.modules.pop("praisonai_sandbox.sandlock", None)
    with patch.dict("sys.modules", {"sandlock": fake}):
        from praisonai_sandbox.sandlock import SandlockSandbox
        return SandlockSandbox()


def _docker_sandbox():
    from praisonai_sandbox.docker import DockerSandbox

    return DockerSandbox()


BACKENDS = {"docker": _docker_sandbox, "sandlock": _sandlock_sandbox, "subprocess": _subprocess_sandbox}


@pytest.fixture(params=sorted(BACKENDS))
def sandbox(request, tmp_path):
    root = tmp_path / "box"
    (root / "sub" / "deeper").mkdir(parents=True)
    (root / "empty").mkdir()
    for name in ("a.txt", "sub/b.txt", "sub/deeper/c.txt"):
        (root / name).write_text("x")
    box = BACKENDS[request.param]()
    box._temp_dir = str(root)
    return box


def _listed(sandbox, *args):
    return sorted(asyncio.run(sandbox.list_files(*args)))


ALL = ["/a.txt", "/sub/b.txt", "/sub/deeper/c.txt"]


def test_nested_files(sandbox):
    assert _listed(sandbox) == ALL


@pytest.mark.parametrize("start", ["empty", "missing", "a.txt"])
def test_nothing_to_list(sandbox, start):
    assert _listed(sandbox, start) == []


@pytest.mark.parametrize("start", ["sub", "/sub", "sub/"])
def test_sub_folder_as_start(sandbox, start):
    assert _listed(sandbox, start) == ["/sub/b.txt", "/sub/deeper/c.txt"]


def test_a_start_outside_the_sandbox_is_refused_with_one_warning(sandbox, caplog):
    assert _listed(sandbox, "../../etc") == []
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert [r.getMessage() for r in warnings] == ["Path traversal attempt blocked: ../../etc"]


def test_a_link_to_a_file_outside_is_listed_by_its_own_name(sandbox, tmp_path):
    (tmp_path / "outside.txt").write_text("x")
    os.symlink(tmp_path / "outside.txt", os.path.join(sandbox._temp_dir, "link.txt"))
    assert _listed(sandbox) == sorted(ALL + ["/link.txt"])


def test_a_link_to_a_folder_outside_is_not_followed(sandbox, tmp_path):
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "o.txt").write_text("x")
    os.symlink(tmp_path / "other", os.path.join(sandbox._temp_dir, "out"))
    assert _listed(sandbox) == ALL
    assert _listed(sandbox, "out") == []


def test_a_sandbox_folder_behind_a_link(sandbox, tmp_path):
    """On macOS the temporary folder is always one (/var -> /private/var)."""
    link = tmp_path / "elsewhere" / "box_link"
    link.parent.mkdir()
    os.symlink(sandbox._temp_dir, link)
    sandbox._temp_dir = str(link)
    assert _listed(sandbox) == ALL
    assert _listed(sandbox, "sub") == ["/sub/b.txt", "/sub/deeper/c.txt"]


def test_names_that_start_with_two_dots(sandbox):
    root = sandbox._temp_dir
    os.mkdir(os.path.join(root, "..cache"))
    for name in ("..notes", "..cache/d.txt"):
        with open(os.path.join(root, name), "w") as handle:
            handle.write("x")
    assert _listed(sandbox) == sorted(ALL + ["/..cache/d.txt", "/..notes"])


def test_docker_accepts_the_mounted_spelling(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("x")
    box = _docker_sandbox()
    box._temp_dir = str(tmp_path)
    assert _listed(box, "/sandbox/sub") == ["/sub/b.txt"]
    assert _listed(box, "/sandbox") == ["/sub/b.txt"]
