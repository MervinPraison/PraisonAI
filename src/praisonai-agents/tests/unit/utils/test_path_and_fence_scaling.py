"""Path tokens and fenced JSON are found as before, in linear time on long text."""

import random
import re
import time
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from praisonaiagents.agent.chat_mixin import ChatMixin
from praisonaiagents.compaction.summary_builder import _PATH_RE, DefaultSummaryBuilder
from praisonaiagents.workflows.workflows import _parse_json_output


class Item(BaseModel):
    a: int


def _touched_files(text):
    return ChatMixin._collect_touched_file_paths(SimpleNamespace(chat_history=[{"content": text}]))


def _structured(text):
    return ChatMixin._coerce_structured_output(SimpleNamespace(name="x"), text, Item)


def _summary(text):
    return DefaultSummaryBuilder().build_structured_summary([{"role": "tool", "content": text}])


def test_path_tokens_match_the_plain_patterns():
    tokens = ["foo", "a", "/", ".", "..", "py", "-", "_", "\\", " ", "\n", ":", "'", "`", "src/main.py", "é", "("]
    rnd = random.Random(3)
    for _ in range(20_000):
        text = "".join(rnd.choice(tokens) for _ in range(rnd.randint(1, 12)))
        assert _touched_files(text) == {
            m.replace("\\", "/") for m in re.findall(r"[\w./\\-]+\.[A-Za-z0-9]{1,8}", text)
        }, text
        assert _PATH_RE.findall(text) == re.findall(
            r"(?:/[^\s'\"`]+|(?:[\w.-]+/)+[\w.-]+|[\w./-]+\.[A-Za-z0-9]{1,6})", text), text


@pytest.mark.parametrize("text", ['```json\n{"a": 1}\n```', '``` {"a": 1}```', 'x\n```\n\n{"a": 1}  \n\n``` y'])
def test_fenced_json_is_parsed(text):
    assert _parse_json_output(text, "step") == {"a": 1}
    assert _structured(text) == Item(a=1)


def test_summary_lists_each_path_once_in_order():
    assert "- b/x.py\n- a.py\n" in _summary("b/x.py a.py b/x.py")


@pytest.mark.parametrize("call, text", [
    (_touched_files, "a" * 200_000),
    (_PATH_RE.findall, "a" * 200_000),
    (_summary, "\n".join(f"/usr/lib/f{i}.py" for i in range(60_000))),
    (lambda text: _parse_json_output(text, "step"), "```" + " " * 100_000),
    (_structured, "```" + " " * 100_000 + "x"),
], ids=["touched", "path", "summary", "workflow-fence", "agent-fence"])
def test_long_text_is_scanned_in_linear_time(call, text):
    start = time.process_time()
    call(text)
    assert time.process_time() - start < 10  # generous; well under a second
