"""search_entity() must find entities stored next to other long-term rows."""

import pytest

from praisonaiagents.memory.memory import Memory


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def _memory(tmp_path):
    return Memory({"provider": "sqlite", "db_path": str(tmp_path / "m.db")})


def test_entity_behind_other_long_term_rows_is_found(tmp_path):
    m = _memory(tmp_path)
    for i in range(25):
        m.store_long_term(f"Note {i}: Acme shipped release {i}")
    m.store_entity("Acme", "company", "a widget maker", "none")

    hits = m.search_entity("Acme")

    assert len(hits) == 1
    assert hits[0]["metadata"]["category"] == "entity"


def test_small_limit_still_searches_a_wide_window(tmp_path):
    m = _memory(tmp_path)
    for i in range(15):
        m.store_long_term(f"Note {i}: Acme shipped release {i}")
    m.store_entity("Acme", "company", "a widget maker", "none")
    for i in range(15, 30):
        m.store_long_term(f"Note {i}: Acme shipped release {i}")

    hits = m.search_entity("Acme", limit=1)

    assert [h["metadata"]["category"] for h in hits] == ["entity"]


def test_limit_above_twenty_is_honoured(tmp_path):
    m = _memory(tmp_path)
    for i in range(30):
        m.store_entity(f"Acme{i}", "company", f"subsidiary {i}", "none")

    assert len(m.search_entity("Acme", limit=25)) == 25


def test_scoped_entity_search_stays_scoped(tmp_path):
    m = _memory(tmp_path)
    for i in range(25):
        m.store_long_term(f"Note {i}: Acme shipped release {i}", metadata={"user_id": "alice"})
    m.store_long_term("Entity Acme(company): bob's | relationships: none",
                      metadata={"category": "entity", "user_id": "bob"})
    m.store_long_term("Entity Acme(company): alice's | relationships: none",
                      metadata={"category": "entity", "user_id": "alice"})

    hits = m.search_entity("Acme", user_id="alice")

    assert [h["metadata"]["user_id"] for h in hits] == ["alice"]


@pytest.mark.parametrize("user_id", [None, "alice"])
def test_entity_is_selected_before_sqlite_candidate_limit(tmp_path, user_id):
    memory = _memory(tmp_path)
    for index in range(225):
        memory.store_long_term(
            f"Acme widget note {index}", metadata={"user_id": "alice"},
        )
    entity_id = memory.store_long_term(
        "Entity Acme(company): makes widgets",
        metadata={"category": "entity", "user_id": "alice"},
    )
    if user_id:
        memory.store_long_term(
            "Acme widget company",
            metadata={"category": "entity", "user_id": "bob"},
        )

    hits = memory.search_entity("Acme widget", limit=1, user_id=user_id)

    assert [hit["id"] for hit in hits] == [entity_id]


@pytest.mark.parametrize("user_id", [None, "alice"])
def test_entity_search_reuses_a_legacy_sqlite_connection(tmp_path, user_id):
    memory = _memory(tmp_path)
    entity_id = memory.store_long_term(
        "Entity Acme(company): makes widgets",
        metadata={"category": "entity", "user_id": "alice"},
    )
    memory.close_connections()

    # Older direct-SQLite methods can populate the shared thread-local connection.
    memory._get_ltm_conn()

    hits = memory.search_entity("Acme", user_id=user_id)

    assert [hit["id"] for hit in hits] == [entity_id]


def test_non_entity_unicode_category_does_not_disable_entity_recall(tmp_path):
    memory = _memory(tmp_path)
    memory.store_long_term("Acme note", metadata={"category": "\ud800"})
    entity_id = memory.store_long_term(
        "Entity Acme(company): makes widgets",
        metadata={"category": "entity"},
    )

    hits = memory.search_entity("Acme")

    assert [hit["id"] for hit in hits] == [entity_id]


def test_sqlite_can_filter_an_admitted_unicode_category(tmp_path):
    memory = _memory(tmp_path)
    category = "custom-\ud800"
    note_id = memory.store_long_term("Acme note", metadata={"category": category})

    hits = memory.search_long_term("Acme", metadata_filter={"category": category})

    assert [hit["id"] for hit in hits] == [note_id]
