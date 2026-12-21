"""
Tests for praisonai.code.diff.diff_strategy module.
"""

import os
import tempfile


class TestValidateDiffFormat:
    """Tests for validate_diff_format function."""
    
    def test_valid_single_block(self):
        """Test valid single SEARCH/REPLACE block."""
        from praisonai.code.diff.diff_strategy import validate_diff_format
        
        diff = """<<<<<<< SEARCH
:start_line:1
-------
old content
=======
new content
>>>>>>> REPLACE"""
        
        is_valid, error = validate_diff_format(diff)
        assert is_valid is True
        assert error is None
    
    def test_valid_multiple_blocks(self):
        """Test valid multiple SEARCH/REPLACE blocks."""
        from praisonai.code.diff.diff_strategy import validate_diff_format
        
        diff = """<<<<<<< SEARCH
:start_line:1
-------
old1
=======
new1
>>>>>>> REPLACE

<<<<<<< SEARCH
:start_line:10
-------
old2
=======
new2
>>>>>>> REPLACE"""
        
        is_valid, error = validate_diff_format(diff)
        assert is_valid is True
    
    def test_missing_replace_marker(self):
        """Test missing REPLACE marker."""
        from praisonai.code.diff.diff_strategy import validate_diff_format
        
        diff = """<<<<<<< SEARCH
old content
=======
new content"""
        
        is_valid, error = validate_diff_format(diff)
        assert is_valid is False
        assert ">>>>>>> REPLACE" in error
    
    def test_missing_separator(self):
        """Test missing separator."""
        from praisonai.code.diff.diff_strategy import validate_diff_format
        
        diff = """<<<<<<< SEARCH
old content
>>>>>>> REPLACE"""
        
        is_valid, error = validate_diff_format(diff)
        assert is_valid is False


class TestParseDiffBlocks:
    """Tests for parse_diff_blocks function."""
    
    def test_parse_single_block(self):
        """Test parsing single block."""
        from praisonai.code.diff.diff_strategy import parse_diff_blocks
        
        diff = """<<<<<<< SEARCH
:start_line:5
-------
def old():
    pass
=======
def new():
    return True
>>>>>>> REPLACE"""
        
        blocks, error = parse_diff_blocks(diff)
        
        assert error is None
        assert len(blocks) == 1
        assert blocks[0].start_line == 5
        assert "def old():" in blocks[0].search_content
        assert "def new():" in blocks[0].replace_content
    
    def test_parse_multiple_blocks(self):
        """Test parsing multiple blocks."""
        from praisonai.code.diff.diff_strategy import parse_diff_blocks
        
        diff = """<<<<<<< SEARCH
:start_line:1
-------
first
=======
first_new
>>>>>>> REPLACE

<<<<<<< SEARCH
:start_line:10
-------
second
=======
second_new
>>>>>>> REPLACE"""
        
        blocks, error = parse_diff_blocks(diff)
        
        assert error is None
        assert len(blocks) == 2
        # Should be sorted by start_line
        assert blocks[0].start_line == 1
        assert blocks[1].start_line == 10
    
    def test_parse_block_without_start_line(self):
        """Test parsing block without start_line hint."""
        from praisonai.code.diff.diff_strategy import parse_diff_blocks
        
        diff = """<<<<<<< SEARCH
-------
old content
=======
new content
>>>>>>> REPLACE"""
        
        blocks, error = parse_diff_blocks(diff)
        
        assert error is None
        assert len(blocks) == 1
        assert blocks[0].start_line is None


class TestApplySearchReplaceDiff:
    """Tests for apply_search_replace_diff function."""
    
    def test_exact_match_replacement(self):
        """Test exact match replacement."""
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        
        original = """def hello():
    print("hello")

def world():
    print("world")"""
        
        diff = """<<<<<<< SEARCH
:start_line:1
-------
def hello():
    print("hello")
=======
def hello():
    print("Hello, World!")
>>>>>>> REPLACE"""
        
        result = apply_search_replace_diff(original, diff)
        
        assert result.success is True
        assert result.applied_count == 1
        assert 'print("Hello, World!")' in result.content
    
    def test_multiple_replacements(self):
        """Test multiple replacements in one diff."""
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        
        original = """line1
line2
line3
line4
line5"""
        
        diff = """<<<<<<< SEARCH
:start_line:1
-------
line1
=======
LINE1
>>>>>>> REPLACE

<<<<<<< SEARCH
:start_line:5
-------
line5
=======
LINE5
>>>>>>> REPLACE"""
        
        result = apply_search_replace_diff(original, diff)
        
        assert result.success is True
        assert result.applied_count == 2
        assert "LINE1" in result.content
        assert "LINE5" in result.content
    
    def test_fuzzy_matching(self):
        """Test fuzzy matching with threshold."""
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        
        original = """def hello():
    print("hello")"""
        
        # Slightly different content (extra space)
        diff = """<<<<<<< SEARCH
:start_line:1
-------
def hello():
    print("hello")
=======
def hello():
    print("goodbye")
>>>>>>> REPLACE"""
        
        # With exact matching, this should work
        result = apply_search_replace_diff(original, diff, fuzzy_threshold=1.0)
        
        assert result.success is True
        assert 'print("goodbye")' in result.content
    
    def test_no_match_found(self):
        """Test when no match is found."""
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        
        original = """def hello():
    print("hello")"""
        
        diff = """<<<<<<< SEARCH
:start_line:1
-------
def nonexistent():
    pass
=======
def new():
    pass
>>>>>>> REPLACE"""
        
        result = apply_search_replace_diff(original, diff)
        
        assert result.success is False
        assert len(result.failed_blocks) > 0
    
    def test_indentation_preservation(self):
        """Test that indentation is preserved."""
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        
        original = """class MyClass:
    def method(self):
        pass"""
        
        diff = """<<<<<<< SEARCH
:start_line:2
-------
    def method(self):
        pass
=======
    def method(self):
        return True
>>>>>>> REPLACE"""
        
        result = apply_search_replace_diff(original, diff)
        
        assert result.success is True
        # Check indentation is preserved
        lines = result.content.split('\n')
        assert lines[1].startswith('    ')  # Method should be indented
        assert lines[2].startswith('        ')  # Body should be double indented
    
    def test_identical_search_replace_error(self):
        """Test that identical search/replace is rejected."""
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        
        original = """def hello():
    pass"""
        
        diff = """<<<<<<< SEARCH
:start_line:1
-------
def hello():
    pass
=======
def hello():
    pass
>>>>>>> REPLACE"""
        
        result = apply_search_replace_diff(original, diff)
        
        # Should fail because search and replace are identical
        assert result.success is False


class TestDiffIntegration:
    """Integration tests for diff operations."""
    
    def test_apply_diff_to_file(self):
        """Test applying diff to an actual file."""
        from praisonai.code.tools.apply_diff import apply_diff
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test file
            file_path = os.path.join(temp_dir, "test.py")
            with open(file_path, 'w') as f:
                f.write("""def old_function():
    return "old"

def another():
    pass""")
            
            diff = """<<<<<<< SEARCH
:start_line:1
-------
def old_function():
    return "old"
=======
def new_function():
    return "new"
>>>>>>> REPLACE"""
            
            result = apply_diff(file_path, diff, workspace=temp_dir)
            
            assert result['success'] is True
            assert result['applied_count'] == 1
            
            # Verify file was modified
            with open(file_path, 'r') as f:
                content = f.read()
            
            assert "def new_function():" in content
            assert 'return "new"' in content


class TestLineEndingPreservation:
    """apply_search_replace_diff keeps the file's newline layout."""

    DIFF = """<<<<<<< SEARCH
:start_line:2
-------
b = 2
=======
b = 3
>>>>>>> REPLACE"""

    def test_trailing_newline_is_kept(self):
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff

        result = apply_search_replace_diff("a = 1\nb = 2\nc = 3\n", self.DIFF)

        assert result.success is True
        assert result.content == "a = 1\nb = 3\nc = 3\n"

    def test_no_trailing_newline_is_not_added(self):
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff

        result = apply_search_replace_diff("a = 1\nb = 2\nc = 3", self.DIFF)

        assert result.success is True
        assert result.content == "a = 1\nb = 3\nc = 3"

    def test_crlf_content_matches_and_keeps_crlf(self):
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff

        result = apply_search_replace_diff("a = 1\r\nb = 2\r\nc = 3\r\n", self.DIFF)

        assert result.success is True
        assert result.content == "a = 1\r\nb = 3\r\nc = 3\r\n"

    def test_apply_diff_tool_keeps_trailing_newline(self):
        from praisonai.code.tools.apply_diff import apply_diff

        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = os.path.join(temp_dir, "test.py")
            with open(file_path, 'w') as f:
                f.write("a = 1\nb = 2\nc = 3\n")

            result = apply_diff(file_path, self.DIFF, workspace=temp_dir)

            assert result['success'] is True
            with open(file_path, 'r') as f:
                assert f.read() == "a = 1\nb = 3\nc = 3\n"

    def test_crlf_search_replace_block_matches_crlf_file(self):
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        from praisonai.code.tools.apply_diff import create_diff_block

        patch = create_diff_block("a = 1\nb = 2", "a = 4\nb = 5", start_line=1)
        patch = patch.replace("\n", "\r\n") + "\r\n"

        result = apply_search_replace_diff("a = 1\r\nb = 2\r\n", patch)

        assert result.success is True
        assert result.content == "a = 4\r\nb = 5\r\n"

    def test_apply_diff_tool_preserves_crlf_file_and_backup(self, tmp_path):
        from pathlib import Path

        from praisonai.code.tools.apply_diff import apply_diff

        path = tmp_path / "example.py"
        original = b"a = 1\r\nb = 2\r\nc = 3\r\n"
        path.write_bytes(original)

        result = apply_diff("example.py", self.DIFF, workspace=str(tmp_path), backup=True)

        assert result["success"] is True
        assert path.read_bytes() == b"a = 1\r\nb = 3\r\nc = 3\r\n"
        assert Path(result["backup_path"]).read_bytes() == original

    def test_apply_diff_tool_preserves_mixed_line_endings(self, tmp_path):
        from praisonai.code.tools.apply_diff import apply_diff, create_diff_block

        path = tmp_path / "mixed.py"
        path.write_bytes(b"a = 1\nb = 2\r\nc = 3\rd = 4")
        patch = create_diff_block("b = 2", "b = 5\nb2 = 6", start_line=2)

        result = apply_diff("mixed.py", patch, workspace=str(tmp_path))

        assert result["success"] is True
        assert path.read_bytes() == b"a = 1\nb = 5\r\nb2 = 6\r\nc = 3\rd = 4"

    def test_apply_diff_tool_preserves_cr_line_endings(self, tmp_path):
        from praisonai.code.tools.apply_diff import apply_diff

        path = tmp_path / "legacy.py"
        path.write_bytes(b"a = 1\rb = 2\rc = 3\r")

        result = apply_diff("legacy.py", self.DIFF, workspace=str(tmp_path))

        assert result["success"] is True
        assert path.read_bytes() == b"a = 1\rb = 3\rc = 3\r"

    def test_delete_final_line_keeps_original_missing_newline(self):
        from praisonai.code.diff.diff_strategy import apply_search_replace_diff
        from praisonai.code.tools.apply_diff import create_diff_block

        patch = create_diff_block("c = 3", "", start_line=3)
        result = apply_search_replace_diff("a = 1\nb = 2\r\nc = 3", patch)

        assert result.success is True
        assert result.content == "a = 1\nb = 2"

    def test_apply_diff_tool_keeps_blank_line_after_cr_boundary(self, tmp_path):
        from praisonai.code.tools.apply_diff import apply_diff, create_diff_block

        path = tmp_path / "mixed.py"
        path.write_bytes(b"a = 1\rremove = 2\n\nc = 3")
        patch = create_diff_block("remove = 2", "", start_line=2)

        result = apply_diff("mixed.py", patch, workspace=str(tmp_path))

        assert result["success"] is True
        assert path.read_text() == "a = 1\n\nc = 3"
        assert path.read_bytes() == b"a = 1\r\r\nc = 3"

    def test_expanding_unterminated_final_line_uses_native_ending_for_mixed_file(self, tmp_path):
        from praisonai.code.tools.apply_diff import apply_diff, create_diff_block

        path = tmp_path / "mixed.py"
        patch = create_diff_block("c = 3", "c = 4\nd = 5", start_line=3)
        for prefix in (b"a = 1\r\nb = 2\n", b"a = 1\rb = 2\n"):
            path.write_bytes(prefix + b"c = 3")

            result = apply_diff("mixed.py", patch, workspace=str(tmp_path))

            assert result["success"] is True
            assert path.read_bytes() == prefix + b"c = 4" + os.linesep.encode() + b"d = 5"

    def test_apply_diff_preserves_literal_cr_in_replacement_payload(self, tmp_path):
        from praisonai.code.tools.apply_diff import apply_diff, create_diff_block

        path = tmp_path / "notes.txt"
        patch = create_diff_block("old", "replacement\rliteral", start_line=2)
        for delimiter in ("\n", "\r\n"):
            path.write_bytes(b"heading\nold\nfooter\n")

            result = apply_diff("notes.txt", patch.replace("\n", delimiter), workspace=str(tmp_path))

            assert result["success"] is True
            assert path.read_bytes() == b"heading\nreplacement\rliteral\nfooter\n"

    def test_expanding_mixed_ending_tail_preserves_matched_and_adds_native_boundary(self, tmp_path):
        from praisonai.code.tools.apply_diff import apply_diff, create_diff_block

        path = tmp_path / "notes.txt"
        patch = create_diff_block("old first\nold last", "new first\ninserted\nnew last", start_line=2)
        for prefix, matched in ((b"heading\n", b"\r\n"), (b"heading\r\n", b"\n")):
            path.write_bytes(prefix + b"old first" + matched + b"old last")

            result = apply_diff("notes.txt", patch, workspace=str(tmp_path))

            assert result["success"] is True
            expected = prefix + b"new first" + matched + b"inserted" + os.linesep.encode() + b"new last"
            assert path.read_bytes() == expected
