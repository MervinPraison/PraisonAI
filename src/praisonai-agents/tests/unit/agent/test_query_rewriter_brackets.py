"""QueryRewriterAgent reads a JSON array whose strings contain ``]``.

Queries about code often carry brackets (``list[int]``, ``arr[0]``). When the
model wraps its JSON array in a Markdown fence, the non-greedy ``\\[.*?\\]``
search stopped at the first ``]`` inside a string, the slice failed to parse,
and the line-split fallback returned raw JSON text as a "query".
"""

from unittest.mock import patch

import pytest

from praisonaiagents.agent.query_rewriter_agent import (
    QueryRewriterAgent,
    RewriteStrategy,
)

FENCED = (
    "```json\n"
    '["How to type hint list[int] in Python",\n'
    ' "What does dict[str, int] mean in type hints"]\n'
    "```"
)
EXPECTED = [
    "How to type hint list[int] in Python",
    "What does dict[str, int] mean in type hints",
]


@pytest.mark.parametrize(
    "strategy", [RewriteStrategy.SUB_QUERIES, RewriteStrategy.MULTI_QUERY]
)
def test_fenced_array_with_brackets_in_strings(strategy):
    rewriter = QueryRewriterAgent()
    with patch.object(rewriter, "_call_agent", return_value=FENCED):
        result = rewriter.rewrite(
            "How do I use list[int] and dict[str, int] type hints?",
            strategy=strategy,
            num_queries=2,
        )

    assert result.rewritten_queries == EXPECTED


def test_prose_before_array_still_parsed():
    rewriter = QueryRewriterAgent()
    reply = 'Here are the sub-queries:\n["arr[0] in numpy", "negative index arr[-1]"]'
    with patch.object(rewriter, "_call_agent", return_value=reply):
        result = rewriter.rewrite("numpy indexing", strategy=RewriteStrategy.SUB_QUERIES)

    assert result.rewritten_queries == ["arr[0] in numpy", "negative index arr[-1]"]


def test_plain_fenced_array_unchanged():
    rewriter = QueryRewriterAgent()
    reply = '```json\n["first query", "second query"]\n```'
    with patch.object(rewriter, "_call_agent", return_value=reply):
        result = rewriter.rewrite("q", strategy=RewriteStrategy.SUB_QUERIES)

    assert result.rewritten_queries == ["first query", "second query"]


def test_numbered_list_with_index_brackets_uses_lines():
    rewriter = QueryRewriterAgent()
    reply = "1. Explain list[int] type hints\n2. Explain arr[0] indexing"
    with patch.object(rewriter, "_call_agent", return_value=reply):
        result = rewriter.rewrite("q", strategy=RewriteStrategy.SUB_QUERIES)

    assert result.rewritten_queries == [
        "Explain list[int] type hints",
        "Explain arr[0] indexing",
    ]


def test_prose_with_numeric_brackets_before_array():
    rewriter = QueryRewriterAgent()
    reply = 'See note [1] and [] below:\n["first query", "second query"]'
    with patch.object(rewriter, "_call_agent", return_value=reply):
        result = rewriter.rewrite("q", strategy=RewriteStrategy.SUB_QUERIES)

    assert result.rewritten_queries == ["first query", "second query"]


def test_fenced_empty_array_keeps_original_query():
    rewriter = QueryRewriterAgent()
    with patch.object(rewriter, "_call_agent", return_value="```json\n[]\n```"):
        result = rewriter.rewrite("numpy indexing", strategy=RewriteStrategy.SUB_QUERIES)

    assert result.rewritten_queries == ["numpy indexing"]



@pytest.mark.parametrize("reply", [
    '```json\n["find item[0]", 17]\n```',
    'See note [1] and [] below:\n["find item[0]", 17]',
    '["find item[0]", 17]',
])
def test_query_array_with_non_string_entries_retains_coercion(reply):
    rewriter = QueryRewriterAgent()
    with patch.object(rewriter, "_call_agent", return_value=reply):
        result = rewriter.rewrite("q", strategy=RewriteStrategy.SUB_QUERIES)

    assert result.rewritten_queries == ["find item[0]", "17"]
