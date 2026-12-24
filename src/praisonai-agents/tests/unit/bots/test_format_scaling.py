"""Reply formatting is unchanged and takes linear time on long replies."""

import random
import re
import time

import pytest

from praisonaiagents.bots.format import markdown_to_slack, strip_markdown
from praisonaiagents.bots.silence import is_hallucinated_silence

LINK = r"\[([^\]]+)\]\((https?://[^\s)]+)\)"


def _strip_reference(text):
    text = re.sub(LINK, r"\1", text)
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", text, flags=re.DOTALL)
    return re.sub(r"(?<![*_\w])([*_])(?=\S)(.+?)(?<=\S)\1(?![*_\w])", r"\2", text)


def test_links_and_emphasis_match_the_plain_substitutions():
    tokens = ["[", "]", "](", "(", ")", "https://a.b/c", "[a](http://x)", "*", "**", "_", "__", " ", "\n", "a", "b c"]
    rnd = random.Random(3)
    for _ in range(20_000):
        text = "".join(rnd.choice(tokens) for _ in range(rnd.randint(1, 14)))
        assert strip_markdown(text) == _strip_reference(text), text
        slack = re.sub(r"\*\*(.+?)\*\*", r"*\1*", re.sub(LINK, r"<\2|\1>", text), flags=re.DOTALL)
        assert markdown_to_slack(text) == slack, text


def test_long_spans_are_unwrapped():
    body = "word " * 2000 + "end"
    assert strip_markdown(f"**{body}** [{body}](https://a.b/c)") == f"{body} {body}"


def test_links_of_any_length_are_converted():
    url = "https://a.b/" + "c" * 100_000
    assert strip_markdown(f"see [a]({url}) now") == "see a now"
    assert markdown_to_slack(f"see [a]({url}) now") == f"see <{url}|a> now"


@pytest.mark.parametrize("text, expected", [
    ("(no reply needed . )", True), ("*(silent)*", True), ("[no reply]", True), ("(no reply  x", False),
])
def test_silence_narration(text, expected):
    assert is_hallucinated_silence(text) is expected


@pytest.mark.parametrize("call, text", [
    (strip_markdown, "[" * 100_000),
    (strip_markdown, "**a\n" * 25_000),
    (strip_markdown, "*a " * 33_000),
    (markdown_to_slack, "[" * 100_000),
    (strip_markdown, "[a](https://b" * 80_000),
    (is_hallucinated_silence, "_no reply" + " " * 100_000 + "x"),
], ids=["strip-link", "strip-bold", "strip-italic", "slack-link", "unclosed-link", "silence"])
def test_long_reply_is_processed_in_linear_time(call, text):
    start = time.process_time()
    call(text)
    assert time.process_time() - start < 10  # generous; well under a second
