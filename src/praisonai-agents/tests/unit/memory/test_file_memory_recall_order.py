"""FileMemory recall must honour importance and recency (issue #7537)."""

from praisonaiagents.memory.file_memory import FileMemory


def _memory(tmp_path):
    return FileMemory(user_id="recall", base_path=str(tmp_path))


def test_store_long_term_keeps_importance(tmp_path):
    memory = _memory(tmp_path)
    memory.store_long_term("passport X1234567", importance=1.0)
    memory.store_long_term("default fact")

    by_content = {item.content: item.importance for item in memory.get_long_term()}
    assert by_content == {"passport X1234567": 1.0, "default fact": 0.8}


def test_store_short_term_keeps_importance(tmp_path):
    memory = _memory(tmp_path)
    memory.store_short_term("note", importance=0.2)

    assert [item.importance for item in memory.get_short_term()] == [0.2]


def test_high_importance_item_stored_late_is_recalled(tmp_path):
    memory = _memory(tmp_path)
    for n in range(12):
        memory.store_long_term(f"small talk {n}")
    memory.store_long_term("passport X1234567", importance=1.0)

    top = [item.content for item in memory.get_long_term(limit=10)]
    assert top[0] == "passport X1234567"


def test_equal_importance_ties_prefer_newest(tmp_path):
    memory = _memory(tmp_path)
    for n in range(12):
        memory.store_long_term(f"turn {n}")
    # Pin timestamps so the order does not depend on clock resolution.
    for item in memory._long_term:
        item.created_at = 1000.0 + int(item.content.split()[1])

    top = [item.content for item in memory.get_long_term(limit=10)]
    assert top == [f"turn {n}" for n in range(11, 1, -1)]
