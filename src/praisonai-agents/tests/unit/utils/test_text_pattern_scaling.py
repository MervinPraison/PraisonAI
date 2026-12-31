"""Memory facts, error categories, code warnings and email masking match the plain patterns, in linear time."""

import random
import re
import time

import pytest

from praisonaiagents.llm.error_classifier import ErrorCategory, classify_error
from praisonaiagents.memory.auto_memory import AutoMemoryExtractor
from praisonaiagents.sandbox.security import check_code_safety
from praisonaiagents.trace.redact import scrub_pii_text

# What each fact pattern means, written without regard to speed.
FACTS = {
    "preference": [r"i (?:prefer|like|love|enjoy|use)\s+(.+?)(?:\.|$)",
                   r"(?:my favorite|i always use)\s+(.+?)(?:\.|$)"],
    "role": [r"i (?:am|work as|'m)\s+(?:a|an)\s+([a-z\s]+?)(?:\.|,|$)",
             r"(?:my job|my role|i do)\s+(?:is|as)?\s*(.+?)(?:\.|$)"],
    "project": [r"(?:working on|building|developing|creating)\s+(?:a|an|the)?\s*(.+?)(?:\.|$)",
                r"(?:my project|the project)\s+(?:is|called)?\s*(.+?)(?:\.|$)"],
    "technology": [r"(?:framework|library|tool)(?:s)?\s+(?:like|such as|including)\s+(.+?)(?:\.|$)"],
}
HEADS = {
    "preference": ["i like", "I use", "my favorite", "i always use"],
    "role": ["i am a", "i am an", "i 'm a", "I work as a", "my job", "my role", "i do", "is", "as"],
    "project": ["working on", "building", "a", "an", "the", "the project", "my project", "is", "called"],
    "technology": ["tool", "tools", "tool like", "library including", "like", "such as"],
}
REST = [" ", " ", " ", "  ", "\n", "\t", ".", ".", ",", "foo", "x", "n", "é", "'"]


def _texts(tokens, count=4000, length=12):
    rnd = random.Random(5)
    for _ in range(count):
        yield "".join(rnd.choice(tokens) for _ in range(rnd.randint(1, length)))


@pytest.mark.parametrize("category", FACTS)
def test_facts_match_the_plain_patterns(category):
    compiled = AutoMemoryExtractor()._compiled_patterns[category][-len(FACTS[category]):]
    for pattern, plain in zip(compiled, FACTS[category]):
        found = 0
        for text in _texts(HEADS[category] * 2 + REST):
            expected = [m.strip() for m in re.findall(plain, text, re.IGNORECASE) if m.strip()]
            assert [m.strip() for m in pattern.findall(text) if m.strip()] == expected, repr(text)
            found += bool(expected)
        assert found > 20


@pytest.mark.parametrize("pattern, category", [
    ("api.?key.*invalid|expired.*token|invalid.?(?:api.?key|token)", ErrorCategory.AUTH),
    ("invalid.*(?:request|parameter)|unsupported.*model|model.*not.*found|(?:validation|schema).*error",
     ErrorCategory.INVALID_REQUEST),
    ("(?:connection|network).*error|temporary.*unavailable", ErrorCategory.TRANSIENT),
])
def test_error_categories_match_the_plain_patterns(pattern, category):
    words = set(re.findall("[a-z]{3,}", pattern.replace("api.?key", "apikey")))
    found = 0
    for text in _texts([*sorted(words), " ", " ", "\n", "x"], length=8):
        expected = category if re.search(pattern, text) else ErrorCategory.PERMANENT
        assert classify_error(Exception(text)) == expected, repr(text)
        found += expected is category
    assert found > 20


@pytest.mark.parametrize("language, message, pattern, tokens", [
    ("python", "Shell injection risk with subprocess", r"subprocess\.(?:run|call|Popen).*shell\s*=\s*True",
     ["subprocess.run", "subprocess.call", "subprocess.Popen", "shell", "shell=", "=", "True", " ", "\n"]),
    ("bash", "Command substitution", r"\$\(.*\)", ["$", "(", "$(", ")", "x", "\n"]),
])
def test_code_warnings_match_the_plain_patterns(language, message, pattern, tokens):
    found = 0
    for text in _texts(tokens):
        lines = {w.line_number for w in check_code_safety(text, language) if w.message == message and w.context}
        assert lines == {n for n, line in enumerate(text.split("\n"), 1) if re.search(pattern, line)}, repr(text)
        found += bool(lines)
    assert found > 20


def test_email_masking_matches_the_plain_pattern():
    plain = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    for text in _texts(["a", "é", "_", "-", ".", "@", "%", "b.co", "x@y.org", "@c.net", "1", " "]):
        assert scrub_pii_text(text) == plain.sub("[REDACTED-EMAIL]", text), repr(text)


@pytest.mark.parametrize("call, text", [
    (AutoMemoryExtractor().extract, "i like " * 30_000 + "\nx"),
    (AutoMemoryExtractor().extract, "building the" + " " * 100_000 + "\nx\ny"),
    (AutoMemoryExtractor().extract, "i am a " * 30_000 + "!"),
    (AutoMemoryExtractor().extract, "".join(f"i like a{i}. " for i in range(20_000))),
    (classify_error, Exception("model not " * 20_000)),
    (classify_error, Exception("invalid" * 60_000)),
    (check_code_safety, "subprocess.run" * 30_000),
    (scrub_pii_text, "a." * 200_000),
], ids=["fact", "spaces", "role", "many-facts", "model", "invalid", "code", "email"])
def test_long_text_is_read_in_linear_time(call, text):
    start = time.process_time()
    call(text)
    assert time.process_time() - start < 10  # generous; well under a second
