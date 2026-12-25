"""File memory keeps what other processes and other live instances write."""

import subprocess
import sys
import time

import pytest

from praisonaiagents.memory.file_memory import FileMemory

_WRITER = """
import sys
from praisonaiagents.memory.file_memory import FileMemory
memory = FileMemory(user_id="alice", base_path=sys.argv[1])
print("ready", flush=True)
sys.stdin.readline()
for i in range(40):
    memory.add_long_term(f"{sys.argv[2]} fact {i}")
"""


def test_two_processes_writing_at_once_lose_nothing(tmp_path):
    writers = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER, str(tmp_path), name],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        for name in ("first", "second")
    ]
    try:
        for writer in writers:
            assert writer.stdout.readline() == "ready\n"
        for writer in writers:
            writer.stdin.write("go\n")
            writer.stdin.flush()
        for writer in writers:
            assert writer.wait(timeout=50) == 0
    finally:
        for writer in writers:
            writer.kill()
            writer.communicate()

    stored = {item.content for item in FileMemory(user_id="alice", base_path=str(tmp_path)).get_long_term()}
    assert stored == {f"{name} fact {i}" for name in ("first", "second") for i in range(40)}


@pytest.fixture
def pair(tmp_path):
    return [FileMemory(user_id="alice", base_path=str(tmp_path)) for _ in range(2)]


@pytest.mark.parametrize("kind", ["short_term", "long_term"])
def test_live_instance_recalls_what_another_one_stored(pair, kind):
    reader, writer = pair
    getattr(writer, f"add_{kind}")("the dog is called Biscuit")

    assert [hit["item"]["content"] for hit in reader.search("dog Biscuit")] == ["the dog is called Biscuit"]
    assert "Biscuit" in reader.get_context()
    assert len(reader.get_all_memories()) == 1


def test_entities_summaries_and_clearing_reach_the_other_instance(pair):
    reader, writer = pair
    writer.add_entity("Biscuit", "dog")
    writer.add_summary("one", "short_term", 1)
    reader.add_summary("two", "short_term", 1)
    assert reader.get_entity("biscuit").entity_type == "dog"
    assert [s["summary"] for s in writer.get_summaries()] == ["two", "one"]

    writer.clear_all()
    assert reader.get_all_entities() == [] and reader.get_summaries() == []


def test_unchanged_files_are_not_read_again(pair, monkeypatch):
    memory = pair[0]
    memory.add_long_term("a fact")
    memory.search("fact", memory_types=["long_term"])
    monkeypatch.setattr(memory, "_read_json", lambda *a: pytest.fail("read an unchanged file"))
    assert memory.search("fact", memory_types=["long_term"])


def test_a_lock_that_stays_busy_delays_only_the_first_call(pair, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    memory = pair[0]
    monkeypatch.setattr(memory._lock._store_lock, "_timeout", 0.6)
    memory._lock._store_lock._file_lock.timeout = 0.6
    with open(memory.user_path / ".store.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        started = time.monotonic()
        memory.add_long_term("first")
        assert time.monotonic() - started >= 0.6
        started = time.monotonic()
        memory.add_long_term("second")
        assert time.monotonic() - started < 0.6
    assert len(memory.get_long_term()) == 2
    assert memory._lock._store_lock._file_lock.timeout == 0.6


def test_a_file_that_could_not_be_read_is_read_at_the_next_access(pair, monkeypatch):
    reader, writer = pair
    writer.add_long_term("the dog is called Biscuit")
    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", _refuse)
        assert reader.get_long_term() == []

    assert [item.content for item in reader.get_long_term()] == ["the dog is called Biscuit"]


def test_settings_that_cannot_be_read_do_not_stop_the_memory(pair, monkeypatch, tmp_path):
    with monkeypatch.context() as patch:
        patch.setattr("builtins.open", _refuse)
        memory = FileMemory(user_id="alice", base_path=str(tmp_path))
    memory.add_long_term("a fact")
    assert len(pair[0].get_long_term()) == 1


def _refuse(*args, **kwargs):
    raise PermissionError("busy")
