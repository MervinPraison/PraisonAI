"""File tools accept file names that merely contain '..'."""

import pytest

from praisonaiagents.approval import (
    get_approval_registry,
    reset_yaml_approved_tools,
    set_yaml_approved_tools,
)
from praisonaiagents.tools.file_tools import FileTools


@pytest.fixture
def tools(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    registry = get_approval_registry()
    cache_token = registry._approved_context.set(None)
    token = set_yaml_approved_tools(["write_file"])
    try:
        yield FileTools()
    finally:
        reset_yaml_approved_tools(token)
        registry._approved_context.reset(cache_token)


def test_dotted_name_inside_cwd_is_read_and_written(tools, tmp_path):
    (tmp_path / "v1..2.md").write_text("notes\n")

    assert tools.read_file("v1..2.md", line_numbers=False) == "notes\n"
    assert tools.get_file_info("v1..2.md")["name"] == "v1..2.md"
    assert tools.write_file("release..notes.txt", "ok") is True
    assert (tmp_path / "release..notes.txt").read_text() == "ok"


@pytest.mark.parametrize(
    "path", ["../outside.txt", "sub/../../outside.txt", "sub\\..\\..\\outside.txt"]
)
def test_parent_components_are_still_rejected(tools, tmp_path, path):
    (tmp_path / "sub").mkdir()
    assert "Path traversal detected" in tools.read_file(path)
