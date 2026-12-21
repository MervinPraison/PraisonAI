"""Tests for multiedit tool."""
import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _cwd_is_tempdir(monkeypatch):
    """workspace_root may only narrow the cwd; these files live in the temp dir."""
    monkeypatch.chdir(tempfile.gettempdir())


class TestMultieditTool:
    """Tests for the multiedit tool."""
    
    def test_multiedit_single_file(self):
        """Multiedit can apply multiple edits to a single file."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("def hello():\n    print('hello')\n\ndef world():\n    print('world')\n")
            filepath = f.name
        
        try:
            edits = [
                {"old": "print('hello')", "new": "print('Hello!')"},
                {"old": "print('world')", "new": "print('World!')"},
            ]
            
            result = multiedit(filepath, edits, workspace_root=os.path.dirname(filepath))
            
            assert result["success"] is True
            assert result["edits_applied"] == 2
            
            # Verify file content
            with open(filepath) as f:
                content = f.read()
            
            assert "print('Hello!')" in content
            assert "print('World!')" in content
        finally:
            os.unlink(filepath)
    
    def test_multiedit_with_line_hints(self):
        """Multiedit can use line number hints for faster matching."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("line1\nline2\nline3\nline4\nline5\n")
            filepath = f.name
        
        try:
            edits = [
                {"old": "line2", "new": "LINE2", "line": 2},
                {"old": "line4", "new": "LINE4", "line": 4},
            ]
            
            result = multiedit(filepath, edits, workspace_root=os.path.dirname(filepath))
            
            assert result["success"] is True
            
            with open(filepath) as f:
                content = f.read()
            
            assert "LINE2" in content
            assert "LINE4" in content
        finally:
            os.unlink(filepath)
    
    def test_multiedit_preserves_indentation(self):
        """Multiedit preserves indentation."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("def foo():\n    x = 1\n    y = 2\n")
            filepath = f.name
        
        try:
            edits = [
                {"old": "x = 1", "new": "x = 10"},
            ]
            
            result = multiedit(filepath, edits, workspace_root=os.path.dirname(filepath))
            
            with open(filepath) as f:
                content = f.read()
            
            # Indentation should be preserved
            assert "    x = 10" in content
        finally:
            os.unlink(filepath)
    
    def test_multiedit_partial_failure(self):
        """Multiedit reports partial failures."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("hello world\n")
            filepath = f.name
        
        try:
            edits = [
                {"old": "hello", "new": "HELLO"},
                {"old": "nonexistent", "new": "NOPE"},  # This won't match
            ]
            
            result = multiedit(filepath, edits, workspace_root=os.path.dirname(filepath))
            
            assert result["edits_applied"] == 1
            assert result["edits_failed"] == 1
        finally:
            os.unlink(filepath)
    
    def test_multiedit_dry_run(self):
        """Multiedit dry run doesn't modify file."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("original content\n")
            filepath = f.name
        
        try:
            edits = [
                {"old": "original", "new": "modified"},
            ]
            
            result = multiedit(filepath, edits, dry_run=True, workspace_root=os.path.dirname(filepath))
            
            assert result["success"] is True
            assert result["dry_run"] is True
            
            # File should be unchanged
            with open(filepath) as f:
                content = f.read()
            
            assert "original content" in content
        finally:
            os.unlink(filepath)
    
    def test_multiedit_returns_diff(self):
        """Multiedit returns diff of changes."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("old text\n")
            filepath = f.name
        
        try:
            edits = [
                {"old": "old text", "new": "new text"},
            ]
            
            result = multiedit(filepath, edits, workspace_root=os.path.dirname(filepath))
            
            assert "diff" in result
            assert "-old text" in result["diff"] or "old text" in result["diff"]
        finally:
            os.unlink(filepath)


    def test_multiedit_atomic_write_preserves_mode(self):
        """Atomic replace keeps the original file mode (not mkstemp's 0600)."""
        import stat as _stat
        from praisonai.tools.multiedit import multiedit

        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("value = 1\n")
            filepath = f.name

        try:
            os.chmod(filepath, 0o644)
            edits = [{"old": "value = 1", "new": "value = 2"}]
            result = multiedit(filepath, edits, workspace_root=os.path.dirname(filepath))

            assert result["success"] is True
            mode = _stat.S_IMODE(os.stat(filepath).st_mode)
            assert mode == 0o644, f"mode not preserved: {oct(mode)}"
            with open(filepath) as f:
                assert "value = 2" in f.read()
        finally:
            os.unlink(filepath)


class TestMultieditValidation:
    """Tests for multiedit input validation."""
    
    def test_multiedit_requires_file(self):
        """Multiedit requires a valid file path."""
        from praisonai.tools.multiedit import multiedit
        
        result = multiedit("/nonexistent/file.py", [{"old": "x", "new": "y"}])
        
        assert result["success"] is False
        assert "error" in result
    
    def test_multiedit_requires_edits(self):
        """Multiedit requires at least one edit."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("content\n")
            filepath = f.name
        
        try:
            result = multiedit(filepath, [], workspace_root=os.path.dirname(filepath))
            
            assert result["success"] is False
            assert "error" in result
        finally:
            os.unlink(filepath)
    
    def test_multiedit_validates_edit_format(self):
        """Multiedit validates edit format."""
        from praisonai.tools.multiedit import multiedit
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write("content\n")
            filepath = f.name
        
        try:
            # Missing 'new' key
            result = multiedit(
                filepath, [{"old": "content"}], workspace_root=os.path.dirname(filepath)
            )
            
            assert result["success"] is False
        finally:
            os.unlink(filepath)


class TestMultieditLineEndings:
    """multiedit must not rewrite a file's line endings."""

    def test_multiedit_keeps_crlf_line_endings(self, tmp_path, monkeypatch):
        from praisonai.tools.multiedit import multiedit

        monkeypatch.chdir(tmp_path)
        target = tmp_path / "run.bat"
        target.write_bytes(b"@echo off\r\necho one\r\necho keep\r\n")

        result = multiedit("run.bat", [{"old": "echo one", "new": "echo two"}])

        assert result["success"] is True
        assert target.read_bytes() == b"@echo off\r\necho two\r\necho keep\r\n"

    def test_multiedit_matches_multiline_old_text_in_crlf_file(self, tmp_path, monkeypatch):
        from praisonai.tools.multiedit import multiedit

        monkeypatch.chdir(tmp_path)
        target = tmp_path / "a.py"
        target.write_bytes(b"x = 1\r\ny = 2\r\nz = 3\r\n")

        result = multiedit("a.py", [{"old": "x = 1\ny = 2", "new": "x = 10\ny = 20"}])

        assert result["success"] is True
        assert target.read_bytes() == b"x = 10\r\ny = 20\r\nz = 3\r\n"
        assert "\r" not in result["diff"]

    def test_multiedit_normalizes_replacement_before_later_edits(self, tmp_path, monkeypatch):
        from praisonai.tools.multiedit import multiedit

        monkeypatch.chdir(tmp_path)
        target = tmp_path / "example.txt"
        target.write_bytes(b"one\ntwo\nthree\n")

        result = multiedit(
            "example.txt",
            [
                {"old": "one", "new": "before\r\nafter"},
                {"old": "after\r\ntwo", "new": "replacement"},
            ],
        )

        assert result["success"] is True
        assert target.read_bytes() == b"before\nreplacement\nthree\n"
        assert "\r" not in result["diff"]

    def test_multiedit_normalizes_replacement_in_diff(self, tmp_path, monkeypatch):
        from praisonai.tools.multiedit import multiedit

        monkeypatch.chdir(tmp_path)
        target = tmp_path / "example.txt"
        target.write_bytes(b"one\ntwo\n")

        result = multiedit("example.txt", [{"old": "one", "new": "first\r\nsecond"}])

        assert result["success"] is True
        assert target.read_bytes() == b"first\nsecond\ntwo\n"
        assert "+first\n+second\n" in result["diff"]
        assert "\r" not in result["diff"]

    def test_multiedit_keeps_cr_line_endings(self, tmp_path, monkeypatch):
        from praisonai.tools.multiedit import multiedit

        monkeypatch.chdir(tmp_path)
        target = tmp_path / "legacy.txt"
        target.write_bytes(b"one\rtwo\r")

        result = multiedit("legacy.txt", [{"old": "one", "new": "new\rtext"}])

        assert result["success"] is True
        assert target.read_bytes() == b"new\rtext\rtwo\r"
        assert "+new\n+text\n" in result["diff"]
        assert "\r" not in result["diff"]

    def test_multiedit_keeps_native_write_behavior_for_mixed_endings(self, tmp_path, monkeypatch):
        from praisonai.tools.multiedit import multiedit

        monkeypatch.chdir(tmp_path)
        target = tmp_path / "mixed.txt"
        target.write_bytes(b"one\ntwo\r\nthree\n")

        result = multiedit("mixed.txt", [{"old": "two", "new": "updated"}])

        assert result["success"] is True
        expected = os.linesep.join(("one", "updated", "three", "")).encode()
        assert target.read_bytes() == expected
