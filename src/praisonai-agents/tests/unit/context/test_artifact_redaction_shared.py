"""Both artifact stores share one secret-redaction primitive and pattern list."""

import json
import logging

from praisonaiagents.context.artifact_store import FileSystemArtifactStore
from praisonaiagents.context.artifacts import (
    DEFAULT_SECRET_PATTERNS,
    ArtifactMetadata,
    QueueConfig,
    redact_secret_patterns,
    compute_checksum,
)


def test_queue_config_defaults_match_shared_patterns():
    assert QueueConfig().secret_patterns == list(DEFAULT_SECRET_PATTERNS)
    # Each config gets its own list, so mutating one does not leak.
    cfg = QueueConfig()
    cfg.secret_patterns.append("x")
    assert QueueConfig().secret_patterns == list(DEFAULT_SECRET_PATTERNS)


def test_redact_secret_patterns_skips_invalid_regex(caplog):
    with caplog.at_level(logging.WARNING):
        out = redact_secret_patterns("api_key=abc123 ok", ["(", *DEFAULT_SECRET_PATTERNS])
    assert "abc123" not in out
    assert "[REDACTED]" in out
    assert "ok" in out


def test_core_store_redacts_patterns_previously_missing(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    slack = "xoxb-1234-abcd"
    gho = "gho_" + "a" * 36
    ref = store.store(
        f"slack {slack}\noauth {gho}\nauthorization: s3cr3tvalue\n",
        ArtifactMetadata(agent_id="a", run_id="r"),
    )
    content = store.load(ref)
    for secret in (slack, gho, "s3cr3tvalue"):
        assert secret not in content
    assert store._secret_patterns == list(DEFAULT_SECRET_PATTERNS)


def test_core_store_redaction_can_be_disabled(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path), redact_secrets=False)
    ref = store.store("api_key=abc123", ArtifactMetadata(agent_id="a", run_id="r"))
    assert store.load(ref) == "api_key=abc123"


def test_core_store_redacts_nested_json_and_keeps_it_loadable(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    value = {
        "auth": "Bearer example.value with spaces",
        "data": [{"note": "example text", "password": "word! with spaces"}, 3],
        "ready": True,
    }
    ref = store.store(value, ArtifactMetadata(agent_id="a", run_id="r"))

    assert store.load(ref) == {
        "auth": "[REDACTED]",
        "data": [{"note": "example text", "password": "[REDACTED]"}, 3],
        "ready": True,
    }
    assert "example.value" not in ref.summary
    assert "word!" not in ref.summary
    assert value["auth"] == "Bearer example.value with spaces"


def test_core_store_does_not_copy_binary_content_to_summary(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    ref = store.store(b"fixture bytes", ArtifactMetadata(agent_id="a", run_id="r"))
    assert store.load(ref) == "fixture bytes"
    assert ref.summary == "Binary artifact (13 bytes)"


def test_builtin_redaction_matches_complete_scalar_keys_and_preserves_containers(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    value = {
        "oauth": {"token": "fixture credential", "scope": ["read"]},
        "auth": {"display_url": "https://example.org"},
        "token": ["entry", {"authorization": "example credential"}],
        "custom": "xoxb-fixture",
    }
    ref = store.store(value, ArtifactMetadata(agent_id="a", run_id="r"))

    assert store.load(ref) == {
        "oauth": {"token": "[REDACTED]", "scope": ["read"]},
        "auth": {"display_url": "https://example.org"},
        "token": ["entry", {"authorization": "[REDACTED]"}],
        "custom": "[REDACTED]",
    }


def test_builtin_redaction_preserves_checksum_and_non_ascii_without_matches(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    value = {"oauth": "café", "payload": ["東京", "🙂"]}
    expected = json.dumps(value, indent=2).encode("utf-8")
    ref = store.store(value, ArtifactMetadata(agent_id="a", run_id="r"))

    assert store.load(ref) == value
    assert ref.checksum == compute_checksum(expected)
