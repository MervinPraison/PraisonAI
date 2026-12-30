"""Regression tests for ToolOutputStore.format_reference marker handling."""

from praisonaiagents.runtime.tool_output_store import ToolOutputStore


def _make_store(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "praisonaiagents.runtime.tool_output_store.get_cache_dir",
        lambda: tmp_path,
    )
    return ToolOutputStore(run_id="test-run")


def test_format_reference_preserves_literal_ellipsis_bracket_in_head(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    path = r"C:\Users\demo\tool_outputs\out.txt"
    metadata = {"path": path, "size": 5000}
    preview = (
        "log prefix ...[literal note]...\n"
        "...[5,000 chars, showing first/last portions]...\n"
        "log suffix"
    )

    formatted = store.format_reference(metadata, preview)

    assert "...[literal note]..." in formatted
    assert (
        f"\n...[5,000 chars, showing first/last portions | Full output stored at: {path}]...\n"
        in formatted
    )


def test_format_reference_prefers_outer_size_over_nested_truncation_marker(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    path = "/tmp/outer_output.txt"
    metadata = {"path": path, "size": 12000}
    nested = "\n...[500 chars, showing first/last portions]...\n"
    preview = (
        f"inner:{nested}continued\n"
        "...[12,000 chars, showing first/last portions]...\n"
        "tail"
    )

    formatted = store.format_reference(metadata, preview)

    assert nested in formatted
    assert (
        f"\n...[12,000 chars, showing first/last portions | Full output stored at: {path}]...\n"
        in formatted
    )


def test_format_reference_appends_when_no_truncation_marker_matches(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    path = "/tmp/raw_output.txt"
    metadata = {"path": path, "size": 250}
    preview = "raw excerpt containing ...[user data]... without truncation marker"

    formatted = store.format_reference(metadata, preview)

    assert formatted == (
        f"{preview}\n[Full output (250 chars) available at: {path}]"
    )


def test_format_reference_falls_back_to_last_structured_marker_without_size(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    path = "/tmp/no_size.txt"
    metadata = {"path": path}
    nested = "\n...[400 chars, showing first/last portions]...\n"
    preview = (
        f"head{nested}mid\n"
        "...[9,000 chars, showing first/last portions]...\n"
        "tail"
    )

    formatted = store.format_reference(metadata, preview)

    assert nested in formatted
    assert (
        f"\n...[9,000 chars, showing first/last portions | Full output stored at: {path}]...\n"
        in formatted
    )


def test_ambiguous_marker_in_literal_tail_is_preserved(tmp_path, monkeypatch):
    store = _make_store(tmp_path, monkeypatch)
    marker = "\n...[5,000 chars, showing first/last portions]...\n"
    preview = "x" * 800 + marker + "z" * 100 + marker
    result = store.format_reference({"size": 5000, "path": "/tmp/full"}, preview)
    assert result.startswith(preview)
    assert result.endswith("[Full output (5,000 chars) available at: /tmp/full]")
