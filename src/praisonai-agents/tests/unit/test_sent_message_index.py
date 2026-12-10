"""Core sent-message index protocol and in-memory default (Issue #7164)."""

from praisonaiagents.bots.protocols import (
    InMemorySentMessageIndex,
    QuotedRef,
    SentMessageIndexProtocol,
)


def test_in_memory_index_satisfies_protocol():
    assert isinstance(InMemorySentMessageIndex(), SentMessageIndexProtocol)


def test_record_and_lookup_returns_bot_quoted_ref():
    index = InMemorySentMessageIndex()
    index.record("c1", "m1", "hello")
    assert index.lookup("c1", "m1") == QuotedRef(message_id="m1", text="hello", author="bot")


def test_lookup_is_scoped_by_chat():
    index = InMemorySentMessageIndex()
    index.record("c1", "m1", "hello")
    assert index.lookup("c2", "m1") is None
    assert index.lookup("c1", "m2") is None


def test_bounded_evicts_oldest():
    index = InMemorySentMessageIndex(max_entries=2)
    for i in range(3):
        index.record("c", str(i), f"t{i}")
    assert index.lookup("c", "0") is None
    assert index.lookup("c", "2").text == "t2"


def test_empty_text_or_id_not_recorded():
    index = InMemorySentMessageIndex()
    index.record("c", "", "x")
    index.record("c", "m", "")
    assert index.lookup("c", "") is None
    assert index.lookup("c", "m") is None
