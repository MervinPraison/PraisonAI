"""Tests for artifact storage functionality."""

import json

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.context import ArtifactMetadata, FileSystemArtifactStore
from praisonaiagents.context.artifacts import compute_checksum
from praisonaiagents.tools import tool


@tool
def generate_large_output(size: int = 20000) -> str:
    """Generate a large string for testing artifact storage."""
    return "X" * size


def test_artifact_storage():
    """Test that large tool outputs are stored as artifacts."""
    agent = Agent(
        name="TestAgent",
        instructions="You are a test agent",
        tools=[generate_large_output],
        tool_config=ToolConfig(
            output_limit=1000,
            enable_artifacts=True,
            artifact_retention_days=1,
        ),
    )

    assert agent._artifact_store is not None

    store = FileSystemArtifactStore()
    metadata = ArtifactMetadata(
        agent_id="test_agent",
        run_id="test_run",
        tool_name="test_tool",
        turn_id=1,
    )

    large_content = "TEST" * 5000
    ref = store.store(large_content, metadata)

    assert ref is not None
    assert ref.size_bytes == len(large_content)

    head = store.head(ref, lines=2)
    assert "TEST" in head

    tail = store.tail(ref, lines=2)
    assert "TEST" in tail

    matches = store.grep(ref, "TEST", context_lines=1, max_matches=5)
    assert len(matches) > 0

    chunk = store.chunk(ref, start_line=1, end_line=3)
    assert "TEST" in chunk

    loaded = store.load(ref)
    assert loaded == large_content

    deleted = store.delete(ref)
    assert deleted


@pytest.mark.parametrize(
    "payload",
    [
        b"\x89PNG\r\n\x1a\n\x00\xff\xfe",
        bytes(range(256)),
        b"",
        b"plain utf-8 bytes",
    ],
    ids=["png-header", "all-byte-values", "empty-bytes", "utf8-bytes"],
)
@pytest.mark.parametrize("redact_secrets", [True, False])
def test_roundtrip_binary_bytes(tmp_path, payload, redact_secrets):
    """Binary bytes round-trip losslessly as bytes with application/octet-stream."""
    store = FileSystemArtifactStore(base_dir=str(tmp_path), redact_secrets=redact_secrets)
    metadata = ArtifactMetadata(agent_id="agent1", run_id="run1", tool_name="bin_tool", turn_id=1)

    ref = store.store(payload, metadata)

    assert ref.mime_type == "application/octet-stream"
    assert ref.size_bytes == len(payload)

    loaded = store.load(ref)
    assert type(loaded) is bytes
    assert loaded == payload

    listed = store.list_artifacts(agent_id="agent1", run_id="run1")
    assert len(listed) == 1
    assert listed[0].mime_type == "application/octet-stream"
    reloaded = store.load(listed[0])
    assert type(reloaded) is bytes
    assert reloaded == payload


@pytest.mark.parametrize(
    "payload, expected_mime",
    [
        ("", "text/plain"),
        ("Hello caf\u00e9\nSecond line", "text/plain"),
        ({"key": "value", "nested": [1, 2, 3]}, "application/json"),
        ([1, "two", {"three": 3}], "application/json"),
    ],
    ids=["empty-str", "unicode-str", "json-dict", "json-list"],
)
def test_roundtrip_text_and_json(tmp_path, payload, expected_mime):
    """Text and JSON artifacts preserve their mime_type and deserialized type."""
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    metadata = ArtifactMetadata(agent_id="agent1", run_id="run1")

    ref = store.store(payload, metadata)

    assert ref.mime_type == expected_mime
    loaded = store.load(ref)
    assert type(loaded) is type(payload)
    assert loaded == payload


def test_load_backward_compatible_with_existing_metadata(tmp_path):
    """Existing persisted metadata files (text, JSON, legacy binary, missing mime_type) still load."""
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    artifact_dir = tmp_path / "agent1" / "run1"
    artifact_dir.mkdir(parents=True)

    def _write_persisted(artifact_id: str, raw: bytes, meta_extra: dict):
        artifact_path = artifact_dir / f"{artifact_id}.artifact"
        artifact_path.write_bytes(raw)
        meta = {
            "agent_id": "agent1",
            "run_id": "run1",
            "checksum": compute_checksum(raw),
            "size_bytes": len(raw),
            "created_at": 1000.0,
            **meta_extra,
        }
        (artifact_dir / f"{artifact_id}.meta.json").write_text(json.dumps(meta))

    png_bytes = b"\x89PNG\r\n\x1a\n\x00\xff\xfe"
    _write_persisted("legacy_text", b"legacy text content", {"mime_type": "text/plain", "created_at": 1001.0})
    _write_persisted("legacy_json", b'{"a": [1, 2]}', {"mime_type": "application/json", "created_at": 1002.0})
    # Pre-fix stores wrote mime_type="text/plain" even for binary bytes
    _write_persisted("legacy_binary", png_bytes, {"mime_type": "text/plain", "created_at": 1003.0})
    # Metadata file without a mime_type field defaults to application/octet-stream
    _write_persisted("missing_mime", png_bytes, {"created_at": 1004.0})

    refs_by_id = {ref.artifact_id: ref for ref in store.list_artifacts(agent_id="agent1", run_id="run1")}
    assert set(refs_by_id) == {"legacy_text", "legacy_json", "legacy_binary", "missing_mime"}

    text_val = store.load(refs_by_id["legacy_text"])
    assert type(text_val) is str and text_val == "legacy text content"

    json_val = store.load(refs_by_id["legacy_json"])
    assert json_val == {"a": [1, 2]}

    legacy_bin_val = store.load(refs_by_id["legacy_binary"])
    assert type(legacy_bin_val) is bytes and legacy_bin_val == png_bytes

    missing_mime_val = store.load(refs_by_id["missing_mime"])
    assert type(missing_mime_val) is bytes and missing_mime_val == png_bytes


def test_artifact_load_tool_roundtrips_binary_bytes(tmp_path, monkeypatch):
    """The artifact_load tool loads binary artifacts back as exact bytes."""
    from praisonaiagents.tools import artifact_tools

    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\xff\xfe"
    ref = store.store(png_bytes, ArtifactMetadata(agent_id="a", run_id="r"))

    monkeypatch.setattr(artifact_tools._artifact_stores, "stores", {}, raising=False)
    artifact_tools.set_artifact_store(store)

    loaded = artifact_tools.artifact_load(ref.path)
    assert type(loaded) is bytes
    assert loaded == png_bytes
