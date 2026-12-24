"""Tag removal gives the same result as plain substitutions, in linear time."""

import random
import re
import time

import pytest

from praisonaiagents.tools import url_safety, web_crawl_tools
from praisonaiagents.utils.text_spans import remove_tag_spans, remove_tags

FLAGS = re.DOTALL | re.IGNORECASE


def _samples(tokens, count=5000, longest=14):
    rnd = random.Random(3)
    for _ in range(count):
        yield "".join(rnd.choice(tokens) for _ in range(rnd.randint(1, longest)))


def test_html_removal_matches_the_plain_substitutions():
    tokens = ["<script", "<script>", "</script>", "</SCRIPT>", "<script a='1'>", "<", ">", "a", "\n", "<b>"]
    for text in _samples(tokens):
        assert remove_tag_spans(text, "script") == re.sub(
            r"<script[^>]*>.*?</script>", "", text, flags=FLAGS), text
        assert remove_tags(text) == re.sub(r"<[^>]+>", " ", text), text


def test_drop_unclosed_matches_the_plain_substitutions():
    tokens = ["<think", "<think>", "</think>", "<reasoning x", "</reasoning>", "<thinking>", "<", ">", "a", "\n"]
    tag = r"<(?:think|reasoning)\b[^>]*>.*"
    for text in _samples(tokens):
        expected = re.sub(tag + r"?</(?:think|reasoning)>", "", text, flags=FLAGS)
        expected = re.sub(tag + r"\Z", "", expected, flags=FLAGS)
        assert remove_tag_spans(text, r"(?:think|reasoning)\b", drop_unclosed=True) == expected, text


def test_crawl_falls_back_to_flat_text(monkeypatch):
    page = ("<html><title lang='en'>T</title><script>x()</script><STYLE>y</STYLE><p>Hi\n <b>you</b></p>"
            + "<script>" * 100_000)

    class Response:
        url = "http://a.example/"
        charset_encoding = "utf-8"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_bytes(self, chunk_size):
            yield page.encode()

    def fail(*args, **kwargs):
        raise AssertionError("cannot parse")

    monkeypatch.setattr(url_safety, "safe_stream", lambda *a, **k: Response())
    monkeypatch.setattr(web_crawl_tools, "_html_to_markdown", fail)
    start = time.process_time()
    result = web_crawl_tools._crawl_with_httpx(["http://a.example/"])[0]
    assert (result["title"], result["content"]) == ("T", "T Hi you")
    assert time.process_time() - start < 10  # generous; well under a second


@pytest.mark.parametrize("text", [
    "<script" * 30_000, "<script>" * 30_000, "<" * 200_000,
], ids=["open", "unclosed", "angle"])
def test_long_html_is_cleaned_in_linear_time(text):
    start = time.process_time()
    remove_tags(remove_tag_spans(text, "script", drop_unclosed=True))
    assert time.process_time() - start < 10  # generous; well under a second
