"""@web: mentions put search results in the context."""

import sys
import types

from praisonaiagents.tools import duckduckgo_tools
from praisonaiagents.tools.mentions import MentionsParser


def test_web_mention_returns_three_results_at_most(monkeypatch):
    calls = []

    class FakeDDGS:
        def text(self, query, max_results=5):
            calls.append((query, max_results))
            return [{"title": "PraisonAI", "href": "https://example.com", "body": "agents"}]

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    monkeypatch.setattr(duckduckgo_tools.util, "find_spec", lambda name: object())

    context, _ = MentionsParser().process("Summarise @web:praisonai")

    assert calls == [("praisonai", 3)]
    assert "https://example.com" in context
    assert "[Error" not in context
