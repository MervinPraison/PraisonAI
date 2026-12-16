"""Regression tests for issue #6318."""

from pathlib import Path

import pytest

from praisonaiagents.compaction.compactor import CompactionStrategy, ContextCompactor
from praisonaiagents.context.artifact_store import FileSystemArtifactStore
from praisonaiagents.context.artifacts import ArtifactMetadata
from praisonaiagents.rag.compressor import ContextCompressor


@pytest.mark.parametrize("strategy", [CompactionStrategy.TRUNCATE, CompactionStrategy.SLIDING])
@pytest.mark.parametrize("with_system", [True, False])
@pytest.mark.parametrize("preserve_recent", [0, 2])
def test_compaction_keeps_newest_message(strategy, with_system, preserve_recent):
    c = ContextCompactor(max_tokens=200, strategy=strategy, preserve_recent=preserve_recent)
    msgs = [{"role": "system", "content": "You are helpful."}] if with_system else []
    big = "BIG PASTE " * 400
    msgs += [
        {"role": "user", "content": "hi " * 50},
        {"role": "assistant", "content": "ok " * 50},
        {"role": "user", "content": big},
    ]
    out, _ = c.compact(msgs)
    assert out[-1] == {"role": "user", "content": big}



async def _fake_summary(_text):
    return "earlier turns were small talk"


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("strategy", [CompactionStrategy.SUMMARIZE, CompactionStrategy.LLM_SUMMARIZE])
@pytest.mark.parametrize("llm_fn", [None, _fake_summary])
@pytest.mark.parametrize("preserve_recent", [0, 2])
def test_summarizing_compaction_keeps_newest_message(
    strategy, llm_fn, preserve_recent, isolated_home
):
    c = ContextCompactor(
        max_tokens=200,
        strategy=strategy,
        preserve_recent=preserve_recent,
        llm_summarize_fn=llm_fn,
    )
    current = {"role": "user", "content": "what is 2 + 2?"}
    msgs = [{"role": "system", "content": "You are helpful."}]
    for _ in range(3):
        msgs += [
            {"role": "user", "content": "hi " * 100},
            {"role": "assistant", "content": "ok " * 100},
        ]
    msgs.append(current)
    out, _ = c.compact(msgs)
    assert out[-1] == current


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("preserve_recent", [0, 1, 2])
def test_iterative_summary_covers_previously_kept_messages(
    use_async, preserve_recent, isolated_home
):
    """Messages kept in the recent tail by one pass must be summarized, not
    dropped, once a later pass pushes them out of the tail."""
    import asyncio

    prompts = []

    async def recording_summary(prompt):
        prompts.append(prompt)
        return "summary"

    c = ContextCompactor(
        max_tokens=50,
        strategy=CompactionStrategy.LLM_SUMMARIZE,
        preserve_recent=preserve_recent,
        llm_summarize_fn=recording_summary,
    )

    def run(msgs):
        if use_async:
            return asyncio.run(c.compact_async(msgs))[0]
        return c.compact(msgs)[0]

    filler = " pad" * 60
    msgs = [{"role": "system", "content": "You are helpful."}]
    for i in range(6):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role, "content": f"first-{i}{filler}"})
    out = run(msgs)
    kept = [m["content"] for m in out if m.get("role") != "system"]
    assert kept

    out += [
        {"role": "assistant", "content": f"second-{i}{filler}"}
        if i % 2 == 0
        else {"role": "user", "content": f"second-{i}{filler}"}
        for i in range(4)
    ]
    prompts.clear()
    out = run(out)
    seen = " ".join(str(m.get("content")) for m in out) + " ".join(prompts)
    for content in kept:
        assert content.split()[0] in seen


def test_artifact_store_stays_inside_root(tmp_path):
    root = tmp_path / "store"
    store = FileSystemArtifactStore(base_dir=str(root))
    meta = ArtifactMetadata(agent_id="../../outside", run_id="../r1", tool_name="t", turn_id=1)
    ref = store.store("hello", meta)
    assert (tmp_path / "store").resolve() in Path(ref.path).resolve().parents
    assert not (tmp_path / "outside").exists()
    assert store.load(ref) == "hello"
    assert len(store.list_artifacts(agent_id="../../outside", run_id="../r1")) == 1


def test_artifact_list_does_not_mix_colliding_ids(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    store.store("a", ArtifactMetadata(agent_id="team/researcher", run_id="r", tool_name="t", turn_id=1))
    store.store("b", ArtifactMetadata(agent_id="team_researcher", run_id="r", tool_name="t", turn_id=1))
    refs = store.list_artifacts(agent_id="team/researcher")
    assert [r.agent_id for r in refs] == ["team/researcher"]
    assert len(store.list_artifacts(agent_id="team_researcher", run_id="r")) == 1
    assert len(store.list_artifacts(run_id="r")) == 2


def test_artifact_list_finds_legacy_unsanitised_dirs(tmp_path):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    ref = store.store("x", ArtifactMetadata(agent_id="Research_Agent", run_id="run 1", tool_name="t", turn_id=1))
    # Simulate a pre-upgrade layout: raw names on disk and in metadata.
    legacy = tmp_path / "Research Agent" / "run 1"
    legacy.mkdir(parents=True)
    src = Path(ref.path)
    meta = src.with_suffix(".meta.json")
    (legacy / src.name).write_bytes(src.read_bytes())
    (legacy / meta.name).write_text(meta.read_text().replace('"Research_Agent"', '"Research Agent"'))
    refs = store.list_artifacts(agent_id="Research Agent", run_id="run 1")
    assert [r.agent_id for r in refs] == ["Research Agent"]


def test_rag_dedup_keeps_chunks_sharing_long_prefix():
    hdr = "Acme Corp Employee Handbook - Confidential. Revision 12. " * 5
    chunks = [
        {"text": hdr + "Refunds: 30 days."},
        {"text": hdr + "Security: rotate passwords."},
        {"text": hdr + "Leave: 25 days."},
        {"text": "  " + hdr.upper() + "Leave:   25 days.  "},  # exact dup after normalising
    ]
    assert len(ContextCompressor()._deduplicate(chunks)) == 3



@pytest.mark.parametrize(
    ("agent_id", "run_id", "agent_dir_name", "run_dir_name"),
    [
        ("team:researcher", "run:daily", "team_researcher", "run_daily"),
        # Drive-relative ids: on Windows, root / "C:outside" leaves the store root.
        ("C:outside", "D:daily", "C_outside", "D_daily"),
    ],
)
def test_artifact_list_uses_normalized_directory_names(
    tmp_path, monkeypatch, agent_id, run_id, agent_dir_name, run_dir_name,
):
    store = FileSystemArtifactStore(base_dir=str(tmp_path))
    metadata = ArtifactMetadata(
        agent_id=agent_id, run_id=run_id, tool_name="lookup", turn_id=1,
    )
    artifact = store.store("result", metadata)
    agent_dir = tmp_path / agent_dir_name
    lookup_dirs = {agent_dir, agent_dir / run_dir_name}
    is_dir = Path.is_dir

    def check_directory(path):
        assert path in lookup_dirs, "artifact lookup should use normalized directory names"
        return is_dir(path)

    with monkeypatch.context() as lookup:
        lookup.setattr(Path, "is_dir", check_directory)
        found = store.list_artifacts(agent_id=metadata.agent_id, run_id=metadata.run_id)

    assert [item.path for item in found] == [artifact.path]
