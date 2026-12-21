"""write_file must keep an existing file's line endings."""

from __future__ import annotations

from praisonai.code.tools.write_file import write_file


def test_overwrite_keeps_crlf_line_endings(tmp_path):
    target = tmp_path / "run.bat"
    target.write_bytes(b"@echo off\r\necho one\r\n")

    result = write_file("run.bat", "@echo off\necho two\n", workspace=str(tmp_path))

    assert result["success"] is True
    assert target.read_bytes() == b"@echo off\r\necho two\r\n"


def test_overwrite_keeps_lf_line_endings(tmp_path):
    target = tmp_path / "run.sh"
    target.write_bytes(b"echo one\n")

    result = write_file("run.sh", "echo two\r\necho three\r\n", workspace=str(tmp_path))

    assert result["success"] is True
    assert target.read_bytes() == b"echo two\necho three\n"

def test_overwrite_keeps_cr_line_endings(tmp_path):
    target = tmp_path / "legacy.txt"
    target.write_bytes(b"one\rtwo\r")

    result = write_file("legacy.txt", "new\ntext\n", workspace=str(tmp_path))

    assert result["success"] is True
    assert target.read_bytes() == b"new\rtext\r"
