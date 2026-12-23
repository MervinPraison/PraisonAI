"""An existing path whose name contains glob metacharacters is a literal path."""

from praisonaiagents.knowledge.readers import detect_source_kind


def test_existing_file_with_brackets_is_a_file(tmp_path):
    path = tmp_path / "report [final].txt"
    path.write_text("hello", encoding="utf-8")

    assert detect_source_kind(str(path)) == "file"


def test_existing_directory_with_brackets_is_a_directory(tmp_path):
    path = tmp_path / "data[2024]"
    path.mkdir()

    assert detect_source_kind(str(path)) == "directory"


def test_non_existing_patterns_are_still_globs(tmp_path):
    assert detect_source_kind(str(tmp_path / "file[0-9].txt")) == "glob"
    assert detect_source_kind(str(tmp_path / "*.md")) == "glob"
    assert detect_source_kind(str(tmp_path / "file?.txt")) == "glob"
