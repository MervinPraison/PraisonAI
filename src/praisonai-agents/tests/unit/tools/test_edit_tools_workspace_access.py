"""``access`` of a workspace holds for the edit tools as for the file tools."""

import contextvars

import pytest

from praisonaiagents.tools.edit_tools import create_edit_tools
from praisonaiagents.tools.file_tools import create_file_tools
from praisonaiagents.workspace import Workspace

PATCH = "*** Begin Patch\n*** Add File: new.txt\n+x\n*** End Patch"


@pytest.mark.parametrize("access, writes, reads", [("rw", True, True), ("ro", False, True), ("none", False, False)])
def test_access(tmp_path, monkeypatch, access, writes, reads):
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    (tmp_path / "a.txt").write_text("one")
    tools = create_edit_tools(workspace=Workspace(root=tmp_path, access=access))
    assert (tools.read_file("a.txt")[0] == "one") is reads
    assert ("a.txt" in tools.search_files(".", "one")) is reads
    files = create_file_tools(workspace=Workspace(root=tmp_path, access=access))
    assert ("one" in files.read_file("a.txt")) is reads
    assert ("size" in files.get_file_info("a.txt")) is reads
    assert (files.list_files(".")[0].get("name") == "a.txt") is reads

    def change():
        return tools.edit_file("a.txt", "one", "two"), tools.apply_patch(PATCH)

    edited, patched = contextvars.copy_context().run(change)  # the approvals end with it
    assert (tmp_path / "a.txt").read_text() == ("two" if writes else "one")
    assert (tmp_path / "new.txt").exists() is writes
    assert writes or "Workspace" in edited and "Workspace" in patched
