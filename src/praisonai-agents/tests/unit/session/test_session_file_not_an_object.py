"""A session file that holds valid JSON but no object is skipped, not fatal."""

import pytest

from praisonaiagents.session.store import DefaultSessionStore


@pytest.mark.parametrize("content", ["[]", "null", '"text"', "3"])
def test_queries_skip_a_session_file_that_is_not_an_object(tmp_path, content):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    store.add_message("good", "user", "hello there")
    store.set_agent_info("good", agent_name="writer")
    store.set_gateway_info("good", gateway_session_id="g1", agent_id="a1")
    (tmp_path / "bad.json").write_text(content, encoding="utf-8")

    assert [s["session_id"] for s in store.list_sessions()] == ["good"]
    assert store.list_sessions_by_agent("writer") == ["good"]
    assert store.get_by_gateway_session("g1").session_id == "good"
    assert store.list_sessions_by_gateway_agent("a1") == ["good"]
    assert [r.session_id for r in store.search("hello")] == ["good"]
