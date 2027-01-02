"""Each user has a place of their own for what was learned, wherever it is kept."""

import json
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from praisonaiagents.config.feature_configs import LearnConfig
from praisonaiagents.memory.learn import LearnManager
from praisonaiagents.memory.learn.stores import PersonaStore
from praisonaiagents.memory.memory import Memory
from praisonaiagents.memory.scope import memory_user_scope, new_agent_user_id
from praisonaiagents.storage.backends import SQLiteBackend
from praisonaiagents.utils.safe_path import digest_name

IDS = ["ann", "Ann", "ANN", "ann ", " ann", "ann.", "ann/", "ann//x", "/ann", "ann/x", "ann\\x", "ann_x", "ann@x", "ann:x",
       "ann%2Fx", "", " ", "default", "~", "$HOME", "con", "nul", "persona", "private", "..", ".", "../..", "../ann", "a/../b",
       "/etc/ann", "a\0b", "\u00e9", "e\u0301", "\ud800", "\ud801", "x" * 300, "x" * 301, "42", "ann\n", 42.5, "ann/persona.json",
       uuid.UUID(int=7)]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    return tmp_path


PLACES = {
    "default": {},
    "store_path": {"store_path": "notes"},
    "sqlite": {"backend": "sqlite", "db_url": "sqlite:///learn.db"},
    "sqlite_in_store_path": {"backend": "sqlite", "store_path": "notes"},
}
every_place = pytest.mark.parametrize("place", PLACES.values(), ids=PLACES)
common_place = pytest.mark.parametrize("place", list(PLACES.values())[1:], ids=list(PLACES)[1:])


def _open(place, user_id, **more):
    if place.get("store_path"):
        os.makedirs(place["store_path"], exist_ok=True)
    return LearnManager(LearnConfig(insights=False, thread=False, **{**place, **more}), user_id)


def _entry(content):
    return {"persona_0_1": {"id": "persona_0_1", "content": content}}


def _write(file, content):
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    Path(file).write_text(json.dumps(_entry(content)), encoding="utf-8")


def _write_common(place, content):
    """As an earlier release wrote it: one file or key for everyone."""
    if not place.get("backend"):
        return _write("notes/persona.json", content)
    os.makedirs("notes", exist_ok=True)
    SQLiteBackend("learn.db" if place.get("db_url") else "notes/learn.db", table_name="learn_store").save("persona", _entry(content))


@every_place
def test_each_user_has_a_place_of_their_own(place, home):
    for number, user_id in enumerate(IDS):
        _open(place, user_id).capture_persona(f"of {number}")
    for number, user_id in enumerate(IDS):
        assert (user_id, _open(place, user_id).get_persona_context()) == (user_id, [f"of {number}"])
    assert {p.name.partition("-")[0] for p in home.iterdir()} <= {"home", "notes", "learn.db"}
    assert not list(home.glob("home/*.json")) and not list(home.glob("home/learn/*.json"))


@every_place
def test_clearing_and_archiving_touch_one_user(place):
    ann, bob = _open(place, "ann", max_entries=1), _open(place, "bob", max_entries=1)
    for manager, name in ((ann, "ann"), (bob, "bob")):
        manager.capture_persona(f"{name} 1")
        manager.capture_persona(f"{name} 2")
    archive = ann._stores["persona"]._archive_path()
    assert [e["content"] for e in json.loads(archive.read_text())] == ["ann 1"]
    ann.clear_all()
    assert _open(place, "ann").get_persona_context() == []
    assert _open(place, "bob").get_persona_context() == ["bob 2"]


@common_place
@pytest.mark.parametrize("scope", ["shared", "global"])
def test_a_shared_scope_uses_what_is_there_for_everyone(place, scope):
    _write_common(place, "old")
    _open(place, "ann", scope=scope).capture_persona("new")
    assert sorted(_open(place, "bob", scope=scope).get_persona_context()) == ["new", "old"]


@common_place
def test_agents_without_a_user_go_on_with_what_is_there(place):
    _write_common(place, "old")
    _open(place, new_agent_user_id()).capture_persona("new")
    for owner in (None, new_agent_user_id()):
        assert sorted(_open(place, owner).get_persona_context()) == ["new", "old"]


@common_place
def test_a_user_is_told_once_what_is_not_used(place, caplog, monkeypatch):
    monkeypatch.setattr("praisonaiagents.memory.learn.stores._SAID", set())
    _write_common(place, "old")
    with caplog.at_level(logging.WARNING, logger="praisonaiagents.memory.learn.stores"):
        for user_id in ("ann", "bob"):
            assert _open(place, user_id).get_persona_context() == []
    said = [r.getMessage() for r in caplog.records if "without a user" in r.getMessage()]
    assert len(said) == 1 and 'scope="shared"' in said[0]
    assert ("notes/private/<user>/" in said[0]) is not bool(place.get("backend"))
    assert not [r for r in caplog.records if "Failed to load" in r.getMessage()]


@pytest.mark.parametrize("user_id", ["ann", "Ann", "Ann Lee", "team/Ann", "ann@example.com", "x" * 200])
def test_the_folder_a_user_already_has_is_used_on(user_id, home):
    file = home / "home" / "learn" / "private" / user_id / "persona.json"
    _write(file, "old")
    _open({}, user_id).capture_persona("new")
    assert sorted(_open({}, user_id).get_persona_context()) == ["new", "old"]
    assert '"new"' in file.read_text()


def test_a_folder_found_under_another_spelling_is_not_used(home, monkeypatch):
    """As on macOS and Windows, where ``ann`` finds the folder ``Ann`` too."""
    _write(home / "home" / "learn" / "private" / "Ann" / "persona.json", "of Ann")
    for name in ("exists", "isdir"):
        real = getattr(os.path, name)
        monkeypatch.setattr(os.path, name, lambda p, real=real: real(p) or os.path.basename(p) in ("ann", "ANN"))
    assert _open({}, "Ann").get_persona_context() == ["of Ann"]
    for user_id in ("ann", "ANN"):
        assert Path(PersonaStore(user_id=user_id).store_path).parent.name == digest_name(user_id)


def test_an_id_like_the_folder_name_of_another_has_its_own_folder(home):
    PersonaStore(user_id="Ann").add("of Ann")
    assert PersonaStore(user_id=digest_name("Ann")).list_all() == []


def test_a_new_folder_stays_in_use(home):
    """Also when a folder under the id itself is made later."""
    PersonaStore(user_id="Ann").add("new")
    os.makedirs(home / "home" / "learn" / "private" / "Ann")
    assert [entry.content for entry in PersonaStore(user_id="Ann").list_all()] == ["new"]


def test_a_database_makes_no_folder_for_a_user():
    _open(PLACES["sqlite_in_store_path"], "ann").capture_persona("x")
    assert not os.path.exists("notes/private")


def test_a_store_with_a_file_of_its_own_keeps_it(home):
    backend = SQLiteBackend("learn.db", table_name="learn_store")
    PersonaStore(store_path=str(home / "mine.json"), user_id="ann", backend=backend).add("x")
    assert backend.list_keys() == ["mine"]
    PersonaStore(store_path=str(home / "mine.json"), user_id="ann").add("y")
    assert '"y"' in (home / "mine.json").read_text()


def test_names_are_those_of_the_typescript_package(home):
    """Both packages look in the same folders and under the same keys."""
    names = {
        "ann": "ann",
        "Ann": "ann~d6946b9a849b1141617c89a6818e49e9",
        "ann@example.com": "ann_example_com~e0946dfa70c9e73a6838668f1541ee00",
        "ann/x": "ann_x~21442e41385bf2ec94371c41e7ca97e9",
        "con": "con~dad45e82eb69ae12b189b7e78b85465e",
        "": "~e3b0c44298fc1c149afbf4c8996fb924",
        "ann\n": "ann_~00562476fccbdfb9add720bd1e98481c",
        "\u0130x": "i_x~77ce8f3ba968c97f04089ecf295879cb",
        "\ud800": "_~205022e3428b7c8276cf247b36e4e512",
        "\u0664": "_~c75f5ade1c0cc4802c65a875ca904f58",
        "x" * 39 + "\U0001f600": "x" * 39 + "_~f995901767e38b7bc8ca28a46c49445b",
        "x" * 65: "x" * 40 + "~48db1fc4b0541163beefb002169308df",
    }
    for user_id, name in names.items():
        assert PersonaStore(user_id=user_id, store_dir="notes").store_path == os.path.join("notes", "private", name, "persona.json")
        folder = user_id if user_id == "ann/x" else name  # as before, a nested folder in the default place
        assert PersonaStore(user_id=user_id).store_path == str(home / "home" / "learn" / "private" / folder / "persona.json")
    backend = SQLiteBackend("learn.db", table_name="learn_store")
    PersonaStore(user_id="Ann", backend=backend).add("x")
    assert backend.list_keys() == ["private/ann~d6946b9a849b1141617c89a6818e49e9/persona"]


def _memory(user_id, learn=True):
    return Memory({"provider": "sqlite", "user_id": user_id, "learn": learn, "short_db": "s.db", "long_db": "l.db"})


@pytest.mark.parametrize("user_id, owner_id, folder", [("agent-x", "ann", "ann"), ("", None, "default"), (None, None, "default")])
def test_a_memory_learns_for_the_named_user_of_its_session(home, user_id, owner_id, folder):
    memory = _memory(user_id)
    memory.owner_id = owner_id
    memory.learn.capture_persona("tea")
    assert (home / "home" / "learn" / "private" / folder / "persona.json").exists()


def test_many_people_at_once_share_one_database_backend(monkeypatch):
    made = []
    create = LearnManager._create_backend
    monkeypatch.setattr(LearnManager, "_create_backend", lambda self: made.append(1) or create(self))
    memory = _memory("ann", {"backend": "sqlite", "db_url": "sqlite:///learn.db"})

    def turn(number):
        with memory_user_scope(f"user{number}"):
            memory.learn.capture_persona(f"of {number}")

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(turn, range(20)))
    for number in range(20):
        with memory_user_scope(f"user{number}"):
            assert memory.learn.get_persona_context() == [f"of {number}"]
    assert len(made) == 1


def test_one_agent_learns_for_the_person_of_the_turn(home):
    memory = _memory("ann")
    memory.learn.capture_persona("ann likes tea")
    with memory_user_scope("bob"):
        assert memory.get_learn_context() == ""
        memory.learn.capture_persona("bob likes jazz")
        pending = memory.learn.add_pending("bob likes maps")
    assert "jazz" not in memory.get_learn_context() and memory.learn.pending_learnings == []
    for number in range(200):  # more people than are kept open
        with memory_user_scope(f"user{number}"):
            assert memory.get_learn_context() == ""
    assert len(memory._learn_managers) < 100
    with memory_user_scope("bob"):
        assert "jazz" in memory.get_learn_context()
        assert memory.learn.approve_learning(pending.id)


def test_a_scope_given_as_an_enum_has_the_same_key(home):
    from praisonaiagents.config.feature_configs import LearnScope

    backend = SQLiteBackend("learn.db", table_name="learn_store")
    PersonaStore(user_id="ann", scope=LearnScope.PRIVATE, backend=backend).add("x")
    assert backend.list_keys() == ["private/ann/persona"]
