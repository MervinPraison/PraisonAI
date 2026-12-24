"""Code warnings, prompt delimiters and URL masking work as before, in linear time."""

import random
import re
import time

import pytest

from praisonaiagents.approval.backends import _neutralise_delimiters
from praisonaiagents.sandbox.security import check_code_safety
from praisonaiagents.trace.redact import redact_string


@pytest.mark.parametrize("tag", ["<arguments>", "</arguments>", "< / ARGUMENTS >", "<\n/arguments\t>"])
def test_argument_tags_are_neutralised(tag):
    assert "<" not in _neutralise_delimiters(tag)


@pytest.mark.parametrize("message, pattern, tokens", [
    ("Large range iteration", r"for.*in.*range\s*\(\s*[0-9]{6,}",
     ["for", "in", "range", "range(", "range( 1000000", "(", "1000000", " ", "x", "print", "\n", "\r"]),
    ("Direct system command execution via os.system", r"import\s+os\s*;?\s*os\.system",
     ["import", "import os", " ", ";", "os.system", "os", "\t", "x"]),
])
def test_code_warnings_match_the_plain_patterns(message, pattern, tokens):
    rnd, found = random.Random(3), 0
    for _ in range(5000):
        text = "".join(rnd.choice(tokens) for _ in range(rnd.randint(1, 10)))
        expected = [n for n, line in enumerate(text.split("\n"), 1) if re.search(pattern, line, re.IGNORECASE)]
        warnings = check_code_safety(text)
        assert sorted({w.line_number for w in warnings if w.message == message and w.line_number}) == expected, text
        found += bool(expected)
    assert found > 20


@pytest.mark.parametrize("text, expected", [
    ("see http://u:p@h/x and a.git+ssh://u@h", "see http://[REDACTED]@h/x and a.git+ssh://[REDACTED]@h"),
    ("http://h/x mail a@b.c", "http://h/x mail a@b.c"),
    ("(postgres://u:p@h/db)", "(postgres://[REDACTED]@h/db)"),
])
def test_url_userinfo_is_masked(text, expected):
    assert redact_string(text) == expected


@pytest.mark.parametrize("call, text", [
    (_neutralise_delimiters, "<" + " " * 200_000),
    (check_code_safety, "forin" * 10_000),
    (check_code_safety, "import os" + " " * 200_000),
    (redact_string, "a." * 200_000),
], ids=["delimiters", "range", "import", "url"])
def test_long_text_is_scanned_in_linear_time(call, text):
    start = time.process_time()
    call(text)
    assert time.process_time() - start < 10  # generous; well under a second
