"""Bound the slices an agent retrieves from a spilled tool result."""

import pytest

from praisonaiagents.context import ArtifactMetadata, FileSystemArtifactStore


@pytest.fixture
def artifact(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    ref = store.store(
        "first hit\nmiddle hit\nlast hit",
        ArtifactMetadata(agent_id="agent", run_id="run", tool_name="search", turn_id=1),
    )
    return store, ref


@pytest.mark.parametrize("limit", [0, -1])
@pytest.mark.parametrize("operation", ["head", "tail", "grep"])
def test_nonpositive_limits_return_no_content(artifact, operation, limit):
    store, ref = artifact
    if operation == "grep":
        assert store.grep(ref, "hit", max_matches=limit) == []
    else:
        assert getattr(store, operation)(ref, lines=limit) == ""


def test_positive_limits_and_full_artifact_are_preserved(artifact):
    store, ref = artifact
    assert store.head(ref, lines=1) == "first hit"
    assert store.tail(ref, lines=1) == "last hit"
    matches = store.grep(ref, "hit", max_matches=1)
    assert [match.line_number for match in matches] == [1]
    assert store.load(ref) == "first hit\nmiddle hit\nlast hit"
