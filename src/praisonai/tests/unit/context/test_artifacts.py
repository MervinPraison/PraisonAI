"""
Unit tests for Dynamic Context Discovery - Artifacts.

Tests:
- ArtifactRef creation and serialization
- FileSystemArtifactStore operations
- OutputQueue middleware (for queuing large outputs)
- Secret redaction
"""

import tempfile
import pytest
from pathlib import Path


class TestArtifactRef:
    """Tests for ArtifactRef dataclass."""
    
    def test_create_artifact_ref(self):
        """Test creating an ArtifactRef."""
        from praisonaiagents.context.artifacts import ArtifactRef
        
        ref = ArtifactRef(
            path="/tmp/test.json",
            summary="Test artifact",
            size_bytes=1024,
            mime_type="application/json",
        )
        
        assert ref.path == "/tmp/test.json"
        assert ref.summary == "Test artifact"
        assert ref.size_bytes == 1024
        assert ref.mime_type == "application/json"
    
    def test_to_inline(self):
        """Test inline representation."""
        from praisonaiagents.context.artifacts import ArtifactRef
        
        ref = ArtifactRef(
            path="/tmp/test.json",
            summary="API response data",
            size_bytes=50000,
            tool_name="api_call",
        )
        
        inline = ref.to_inline()
        assert "Artifact" in inline
        assert "api_call" in inline
        assert "/tmp/test.json" in inline
        assert "48.8 KB" in inline
    
    def test_to_dict_and_from_dict(self):
        """Test serialization round-trip."""
        from praisonaiagents.context.artifacts import ArtifactRef
        
        ref = ArtifactRef(
            path="/tmp/test.json",
            summary="Test",
            size_bytes=100,
            artifact_id="abc123",
            agent_id="agent1",
            run_id="run1",
        )
        
        data = ref.to_dict()
        restored = ArtifactRef.from_dict(data)
        
        assert restored.path == ref.path
        assert restored.artifact_id == ref.artifact_id
        assert restored.agent_id == ref.agent_id
    
    def test_format_size(self):
        """Test size formatting."""
        from praisonaiagents.context.artifacts import ArtifactRef
        
        assert ArtifactRef._format_size(500) == "500 B"
        assert ArtifactRef._format_size(1024) == "1.0 KB"
        assert ArtifactRef._format_size(1024 * 1024) == "1.0 MB"
        assert ArtifactRef._format_size(1024 * 1024 * 1024) == "1.0 GB"


class TestQueueConfig:
    """Tests for QueueConfig."""
    
    def test_default_config(self):
        """Test default configuration."""
        from praisonaiagents.context.artifacts import QueueConfig
        
        config = QueueConfig()
        
        assert config.enabled is True
        assert config.inline_max_bytes == 32 * 1024
        assert config.redact_secrets is True
        assert len(config.secret_patterns) > 0
    
    def test_custom_config(self):
        """Test custom configuration."""
        from praisonaiagents.context.artifacts import QueueConfig
        
        config = QueueConfig(
            enabled=False,
            inline_max_bytes=16 * 1024,
            redact_secrets=False,
        )
        
        assert config.enabled is False
        assert config.inline_max_bytes == 16 * 1024
        assert config.redact_secrets is False


class TestFileSystemArtifactStore:
    """Tests for FileSystemArtifactStore."""
    
    @pytest.fixture
    def temp_store(self):
        """Create a temporary artifact store."""
        with tempfile.TemporaryDirectory() as tmpdir:
            from praisonai.context import FileSystemArtifactStore
            store = FileSystemArtifactStore(base_dir=tmpdir)
            yield store
    
    def test_store_json(self, temp_store):
        """Test storing JSON content."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        content = {"key": "value", "numbers": [1, 2, 3]}
        metadata = ArtifactMetadata(
            agent_id="agent1",
            run_id="run1",
            tool_name="test_tool",
        )
        
        ref = temp_store.store(content, metadata)
        
        assert ref.path.endswith(".json")
        assert ref.mime_type == "application/json"
        assert ref.size_bytes > 0
        assert ref.checksum != ""
        assert "test_tool" in ref.path
    
    def test_store_text(self, temp_store):
        """Test storing text content."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        content = "Hello, world!\nThis is a test."
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        ref = temp_store.store(content, metadata)
        
        assert ref.path.endswith(".txt")
        assert ref.mime_type == "text/plain"
    
    def test_load(self, temp_store):
        """Test loading stored content."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        original = {"data": [1, 2, 3]}
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        ref = temp_store.store(original, metadata)
        loaded = temp_store.load(ref)
        
        assert loaded == original
    
    def test_tail(self, temp_store):
        """Test tail operation."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        lines = "\n".join([f"Line {i}" for i in range(100)])
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        ref = temp_store.store(lines, metadata)
        tail = temp_store.tail(ref, lines=5)
        
        assert "Line 95" in tail
        assert "Line 99" in tail
    
    @pytest.mark.parametrize("lines", [1, 2])
    @pytest.mark.parametrize("content, expected_lines", [
        ("first\nlast\n", ["first", "last"]),
        ("first\nlast", ["first", "last"]),
        ("first\n\nlast\n", ["first", "", "last"]),
        ("first\nlast\n\n", ["first", "last", ""]),
        ("\n", [""]),
        ("first\n" + "x" * 9000 + "\nlast\n", ["first", "x" * 9000, "last"]),
        ("first\n\n" + "x" * 8191 + "\n", ["first", "", "x" * 8191]),
    ], ids=["terminated", "unterminated", "middle-blank", "final-blank",
            "blank-only", "multiple-chunks", "chunk-boundary-blank"])
    def test_tail_line_content(self, tmp_path, monkeypatch, content, expected_lines, lines):
        """Test tail line content and agreement with head across chunk boundaries."""
        from praisonai.context import FileSystemArtifactStore
        from praisonaiagents.context.artifacts import ArtifactMetadata

        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.chdir(tmp_path)
        store = FileSystemArtifactStore(base_dir=str(tmp_path / "runs"))
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        ref = store.store(content, metadata)

        assert store.tail(ref, lines=lines) == "\n".join(expected_lines[-lines:])
        assert store.head(ref, lines=lines) == "\n".join(expected_lines[:lines])
        assert store.tail(ref, lines=len(expected_lines)) == store.head(
            ref, lines=len(expected_lines)
        )

    def test_head(self, temp_store):
        """Test head operation."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        lines = "\n".join([f"Line {i}" for i in range(100)])
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        ref = temp_store.store(lines, metadata)
        head = temp_store.head(ref, lines=5)
        
        assert "Line 0" in head
        assert "Line 4" in head
        assert "Line 5" not in head
    
    def test_grep(self, temp_store):
        """Test grep operation."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        content = "Error: Something went wrong\nInfo: All good\nError: Another error"
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        ref = temp_store.store(content, metadata)
        matches = temp_store.grep(ref, pattern="Error")
        
        assert len(matches) == 2
        assert matches[0].line_number == 1
        assert "Something went wrong" in matches[0].line_content
    
    def test_chunk(self, temp_store):
        """Test chunk operation."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        lines = "\n".join([f"Line {i}" for i in range(100)])
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        ref = temp_store.store(lines, metadata)
        chunk = temp_store.chunk(ref, start_line=10, end_line=15)
        
        assert "Line 9" in chunk
        assert "Line 14" in chunk
        assert "Line 15" not in chunk
    
    def test_list_artifacts(self, temp_store):
        """Test listing artifacts."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        # Store multiple artifacts
        for i in range(3):
            metadata = ArtifactMetadata(
                agent_id="agent1",
                run_id="run1",
                tool_name=f"tool{i}",
            )
            temp_store.store(f"Content {i}", metadata)
        
        artifacts = temp_store.list_artifacts(run_id="run1")
        
        assert len(artifacts) == 3
    
    def test_delete(self, temp_store):
        """Test deleting artifacts."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        ref = temp_store.store("Test content", metadata)
        
        assert Path(ref.path).exists()
        
        result = temp_store.delete(ref)
        
        assert result is True
        assert not Path(ref.path).exists()
    
    def test_secret_redaction(self, temp_store):
        """Test that secrets are redacted."""
        from praisonaiagents.context.artifacts import ArtifactMetadata
        
        content = 'api_key="sk-1234567890abcdef" password="secret123"'
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        ref = temp_store.store(content, metadata)
        loaded = temp_store.load(ref)
        
        assert "sk-1234567890abcdef" not in loaded
        assert "secret123" not in loaded
        assert "[REDACTED]" in loaded

    @pytest.mark.parametrize("token", ["gho_" + "a1B2" * 9, "xoxb-" + "1234567890-" + "x" * 10])
    @pytest.mark.parametrize("wrap", [
        lambda t: f"found {t} here", lambda t: {t: 1}, lambda t: f"found {t}".encode(),
    ])
    def test_summary_is_redacted(self, temp_store, token, wrap):
        """The summary is built from the redacted content."""
        from praisonaiagents.context.artifacts import ArtifactMetadata

        ref = temp_store.store(wrap(token), ArtifactMetadata(agent_id="agent1", run_id="run1"))
        assert token not in ref.summary
        assert "[REDACTED]" in ref.summary

    def test_structured_content_is_loadable_after_redaction(self, temp_store):
        """Redaction masks values and keeps the JSON structure."""
        from praisonaiagents.context.artifacts import ArtifactMetadata

        content = {"password": "x" * 3, "id": 1, "rows": [{"token": "x"}]}
        ref = temp_store.store(content, ArtifactMetadata(agent_id="agent1", run_id="run1"))
        assert temp_store.load(ref) == {
            "password": "[REDACTED]", "id": 1, "rows": [{"token": "[REDACTED]"}]}

    def test_text_held_as_bytes_is_redacted(self, temp_store):
        """Text in bytes is masked in the file; binary data is stored as it is."""
        from praisonaiagents.context.artifacts import ArtifactMetadata

        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        token = "gho_" + "a1B2" * 9
        for data, expected in (
            (f"found {token}".encode(), b"found [REDACTED]"), (b"plain", b"plain"),
            (b"\xff" + token.encode(), b"\xff" + token.encode()),
        ):
            assert temp_store.load(temp_store.store(data, metadata)) == expected

    def test_deeply_nested_content_is_stored_redacted(self, temp_store):
        from praisonaiagents.context.artifacts import ArtifactMetadata

        content = {"password": "x" * 3}
        for _ in range(900):
            content = [content]
        loaded = temp_store.load(temp_store.store(content, ArtifactMetadata(agent_id="agent1", run_id="run1")))
        for _ in range(900):
            loaded = loaded[0]
        assert loaded == {"password": "[REDACTED]"}

    @pytest.mark.parametrize("content,stored", [
        (b"found gho_" + b"a1B2" * 9 + b" here", b"found [REDACTED] here"),
        (f"caf\u00e9 password={'x1' * 4}\r\n".encode(), "caf\u00e9 password=[REDACTED]\r\n".encode()),
        (b"\x89PNG\xff password=" + b"x1" * 4, b"\x89PNG\xff password=" + b"x1" * 4),
    ])
    def test_text_in_bytes_is_redacted_and_binary_is_kept(self, temp_store, content, stored):
        from praisonaiagents.context.artifacts import ArtifactMetadata

        ref = temp_store.store(content, ArtifactMetadata(agent_id="agent1", run_id="run1"))
        assert temp_store.load(ref) == stored

    def test_store_works_with_a_core_without_redact_content(self, tmp_path, monkeypatch):
        """An older praisonaiagents has no redact_content(); secrets are still masked."""
        import runpy
        from praisonai.context import artifact_store
        from praisonaiagents.context import artifacts

        monkeypatch.delattr(artifacts, "redact_content")
        patterns = [r'(password|token)["\']?\s*[:=]\s*["\']?[\w\-]+', "("]
        store = runpy.run_path(artifact_store.__file__, run_name="praisonai.context.older_core")[
            "FileSystemArtifactStore"](str(tmp_path), artifacts.QueueConfig(secret_patterns=patterns))
        metadata = artifacts.ArtifactMetadata(agent_id="agent1", run_id="run1")

        assert store.load(store.store({"id": 1, "tokens": 5}, metadata)) == {"id": 1, "tokens": 5}
        fake = "x1" * 4
        for content in (f"password={fake} x", f"password={fake} x".encode(), {"password": fake}, {"token": 5}):
            loaded = store.load(store.store(content, metadata))
            assert "[REDACTED]" in str(loaded) and fake not in str(loaded)
        assert store.load(store.store(f"password={fake} x".encode(), metadata)) == b"[REDACTED] x"


class TestOutputQueue:
    """Tests for OutputQueue."""
    
    @pytest.fixture
    def temp_queue(self):
        """Create a temporary output queue."""
        with tempfile.TemporaryDirectory() as tmpdir:
            from praisonai.context import OutputQueue
            queue = OutputQueue(base_dir=tmpdir)
            yield queue
    
    def test_small_output_not_queued(self, temp_queue):
        """Test that small outputs are not queued."""
        from praisonaiagents.context.artifacts import ArtifactMetadata, ArtifactRef
        
        content = "Small output"
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        result = temp_queue.process(content, metadata)
        
        assert not isinstance(result, ArtifactRef)
        assert result == content
    
    def test_large_output_queued(self, temp_queue):
        """Test that large outputs are queued."""
        from praisonaiagents.context.artifacts import ArtifactMetadata, ArtifactRef
        
        # Create content larger than threshold (32KB default)
        content = "x" * (40 * 1024)
        metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")
        
        result = temp_queue.process(content, metadata)
        
        assert isinstance(result, ArtifactRef)
        assert result.size_bytes > 0
    
    def test_should_queue(self, temp_queue):
        """Test should_queue logic."""
        small = "small"
        large = "x" * (40 * 1024)
        
        assert temp_queue.should_queue(small) is False
        assert temp_queue.should_queue(large) is True


class TestHelperFunctions:
    """Tests for helper functions."""
    
    def test_compute_checksum(self):
        """Test checksum computation."""
        from praisonaiagents.context.artifacts import compute_checksum
        
        content = "Hello, world!"
        checksum = compute_checksum(content)
        
        assert len(checksum) == 64  # SHA256 hex digest
        
        # Same content should produce same checksum
        assert compute_checksum(content) == checksum
        
        # Different content should produce different checksum
        assert compute_checksum("Different") != checksum
    
    def test_generate_summary_dict(self):
        """Test summary generation for dict."""
        from praisonaiagents.context.artifacts import generate_summary
        
        content = {"key1": "value1", "key2": "value2", "key3": "value3"}
        summary = generate_summary(content)
        
        assert "Dict" in summary
        assert "key1" in summary
    
    def test_generate_summary_list(self):
        """Test summary generation for list."""
        from praisonaiagents.context.artifacts import generate_summary
        
        content = [1, 2, 3, 4, 5]
        summary = generate_summary(content)
        
        assert "List" in summary
        assert "5" in summary
    
    def test_generate_summary_string(self):
        """Test summary generation for string."""
        from praisonaiagents.context.artifacts import generate_summary
        
        content = "A" * 300
        summary = generate_summary(content, max_chars=100)
        
        assert len(summary) <= 100
        assert summary.endswith("...")
