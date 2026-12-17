"""Checks for shared artifact redaction and format compatibility."""

import json

from praisonaiagents.context import ArtifactMetadata, FileSystemArtifactStore
from praisonaiagents.context.artifacts import QueueConfig, compute_checksum


def test_plain_text_artifact_keeps_persisted_output_and_summary(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    metadata = ArtifactMetadata(agent_id="demo", run_id="demo")
    output = "password=fixture-value\nnotes=public"

    ref = store.store(output, metadata)

    assert store.load(ref) == "[REDACTED]\nnotes=public"
    assert ref.summary == "[REDACTED]\nnotes=public"


def test_structured_artifact_keeps_legacy_serialization(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    metadata = ArtifactMetadata(agent_id="demo", run_id="demo")
    output = {"auth": "document-label", "payload": ["café", 3]}
    legacy_bytes = json.dumps(output, indent=2).encode("utf-8")

    ref = store.store(output, metadata)

    assert store.load(ref) == output
    assert ref.checksum == compute_checksum(legacy_bytes)


def test_queue_config_keeps_instance_pattern_list():
    first = QueueConfig()
    second = QueueConfig()

    first.secret_patterns.clear()

    assert second.secret_patterns
