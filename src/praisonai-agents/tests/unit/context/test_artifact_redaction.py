"""Stored artifacts mask credentials and stay loadable."""
import json
import re
import time

import pytest

from praisonaiagents.context.artifact_store import FileSystemArtifactStore
from praisonaiagents.context.artifacts import DEFAULT_SECRET_PATTERNS, ArtifactMetadata, redact_content
from praisonaiagents.secrets import register_secret_for_redaction

GHO = "gho_" + "a1B2" * 9
GHP = "ghp_" + "a1B2" * 9
SLACK = "xoxb-" + "1234567890-" + "x" * 10
FAKE = "x1" * 3
BASIC = "Basic " + "x1" * 4
SECRET = "pass" + "word"

# The pattern sets each store used before they shared one redactor.
EARLIER_PATTERNS = [
    r'(?i)(api[_-]?key|apikey)["\']?\s*[:=]\s*["\']?[\w\-]+',
    r'(?i)(secret|password|passwd|pwd)["\']?\s*[:=]\s*["\']?[\w\-]+',
    r'(?i)(token|bearer)["\']?\s*[:=]\s*["\']?[\w\-]+',
    r'(?i)(auth|authorization)["\']?\s*[:=]\s*["\']?[\w\-]+',
    r'sk-[a-zA-Z0-9]{20,}',
    r'ghp_[a-zA-Z0-9]{36}',
    r'gho_[a-zA-Z0-9]{36}',
    r'xox[baprs]-[a-zA-Z0-9\-]+',
]


@pytest.fixture
def store(tmp_path):
    return FileSystemArtifactStore(base_dir=str(tmp_path))


def _roundtrip(store, content):
    ref = store.store(content, ArtifactMetadata(agent_id="a", run_id="r"))
    return ref, store.load(ref)


@pytest.mark.parametrize("token", [GHO, GHP, SLACK, "sk-proj-" + "Ab12" * 6, "AKIA" + "A1" * 8])
@pytest.mark.parametrize("wrap", [
    lambda t: f"found {t} here",
    lambda t: f"found {t} here".encode(),
    lambda t: {"out": [t]},
    lambda t: {t: 1},
])
def test_token_shapes_are_masked_in_file_and_summary(store, token, wrap):
    ref, loaded = _roundtrip(store, wrap(token))
    assert token not in str(loaded)
    assert "[REDACTED]" in str(loaded)
    assert token not in ref.summary


def test_structured_content_is_loadable_after_redaction(store):
    content = {
        SECRET: FAKE, "api_key": f"${FAKE} {FAKE}", "token": 12345, "Authorization": BASIC,
        "secret": None, "auth": True, "max_tokens": 5, "rows": [{"access_token": "x.y.z", "id": 1}],
        "note": f"{SECRET}={FAKE}.x and more",
    }
    _, loaded = _roundtrip(store, content)
    assert loaded == {
        SECRET: "[REDACTED]", "api_key": "[REDACTED]", "token": "[REDACTED]", "Authorization": "[REDACTED]",
        "secret": None, "auth": True, "max_tokens": 5, "rows": [{"access_token": "[REDACTED]", "id": 1}],
        "note": "password=[REDACTED] and more",
    }


def test_objects_stored_as_text_are_masked(store):
    class Result:
        def __str__(self):
            return f"Result({GHO})"

    assert _roundtrip(store, {"r": Result()})[1] == {"r": "Result([REDACTED])"}


def test_nested_bytes_are_masked(store):
    assert _roundtrip(store, {"r": GHO.encode(), "l": [GHO.encode()]})[1] == {
        "r": "b'[REDACTED]'", "l": ["b'[REDACTED]'"]}


def test_values_without_plain_equality_are_stored(store):
    class Array:
        """Like a numpy array: ``==`` has no single truth value."""
        def __eq__(self, other):
            return self

        def __bool__(self):
            raise ValueError("ambiguous")

        def __str__(self):
            return "[1 2]"

    assert _roundtrip(store, {"d": Array()})[1] == {"d": "[1 2]"}


def test_masking_a_scheme_keeps_the_next_line():
    assert redact_content("auth: basic\nuser: jane") == "[REDACTED]\nuser: jane"


@pytest.mark.parametrize("content", [
    "plain text\nauthor: Jane, the token count is 5, task-runner",
    "", b"bytes", {}, [], None, 5, 1.5, True, [1, "a", None, 2.5, False],
    {"a": {"b": [1, 2]}, "tokens": 7, "author": "Jane", "token": ["the", "cat", 5]},
])
def test_content_without_secrets_is_unchanged(store, content):
    ref, loaded = _roundtrip(store, content)
    plain = FileSystemArtifactStore(base_dir=str(store.base_dir), redact_secrets=False)
    plain_ref, plain_loaded = _roundtrip(plain, content)
    assert loaded == plain_loaded and type(loaded) is type(plain_loaded)
    assert (ref.checksum, ref.summary, ref.mime_type) == (plain_ref.checksum, plain_ref.summary, plain_ref.mime_type)


@pytest.mark.parametrize("text,value", [
    ("api_key={}", FAKE), ('APIKEY: "{}"', FAKE), ("client_secret = {}", FAKE),
    (SECRET + ": {}", FAKE), ("passwd={}", FAKE), ("pwd={}", FAKE),
    ("token={}", FAKE), ("bearer: {}", FAKE), ("auth: {}", FAKE),
    ("Authorization: Bearer {}", FAKE), ("k {}", "sk-" + "a1" * 10),
    ("k {}", GHP), ("k {}", GHO), ("k {}", "xoxb-" + "12"), ('"' + SECRET + '": "{}"', FAKE),
])
def test_earlier_patterns_are_still_masked(text, value):
    text = text.format(value)
    assert any(re.search(p, text) for p in EARLIER_PATTERNS)
    assert value not in redact_content(text)


def test_custom_patterns_apply_across_key_and_value():
    patterns = [r'ssn["\']?\s*:\s*["\']?\d+', "("]  # an invalid pattern is skipped
    assert redact_content({"ssn": 123, "id": 5, "at": GHO}, patterns) == {
        "ssn": "[REDACTED]", "id": 5, "at": "[REDACTED]"}


@pytest.mark.parametrize("pattern,content,expected", [
    (r'(?<="ssn": ")[0-9-]+', {"ssn": "123-45", "id": "123-45"}, {"ssn": "[REDACTED]", "id": "123-45"}),
    (r'session["\']?\s*:\s*["\']?[A-Z]{300}', {"session": "A" * 300}, {"session": "[REDACTED]"}),
    (r'"pin": \d+', {"pin": 1234, "n": 5}, {"pin": "[REDACTED]", "n": 5}),
    (r'"pin": "[^"]*"', {"pin": "a b"}, {"pin": "[REDACTED]"}),
    (r'(?<=")\d{3}-\d{2}(?=")', {"ids": ["123-45", "x 123-45"]}, {"ids": ["[REDACTED]", "x 123-45"]}),
    (r"\S+@\S+", {"note": "me@x.org wrote"}, {"note": "[REDACTED] wrote"}),
    (r'(?<="code": ")x+', {"code": "ok", "n": 1}, {"code": "ok", "n": 1}),
    (r"\\n[A-Z0-9]+", {"note": "session\nA" + "12" * 4, "n": 1}, {"note": "session[REDACTED]", "n": 1}),
    (r'"from": [\s\S]*?"to": "\w+', {"from": "ab", "n": None, "to": "cd e", "id": 5},
     {"from": "[REDACTED]", "n": None, "to": "[REDACTED]", "id": 5}),
    (r"\w{6,}", {"note": f"see {GHO}"}, {"note": "see [REDACTED]"}),
    (r"ACCT-\d+", {"note": "for ACCT-12,\nthanks"}, {"note": "for [REDACTED],\nthanks"}),
])
def test_custom_patterns_see_the_key_and_the_whole_value(pattern, content, expected):
    assert redact_content(content, [pattern]) == expected


def test_a_pattern_for_the_key_does_not_hide_it_from_the_others():
    assert redact_content({"ssn": "123-45"}, ["ssn", r'"ssn": "[\d-]+']) == {"[REDACTED]": "[REDACTED]"}


def test_deeply_nested_content_is_stored_masked(store):
    """The serialized text is masked, so depth is limited by JSON only."""
    content = {"note": GHO, SECRET: FAKE}
    for _ in range(900):
        content = {"a": content}
    ref, loaded = _roundtrip(store, content)
    for _ in range(900):
        loaded = loaded["a"]
    assert loaded == {"note": "[REDACTED]", SECRET: "[REDACTED]"}


def test_objects_are_read_once(store):
    """The text that was checked is the text that is stored."""
    class Changing:
        reads = 0

        def __str__(self):
            self.reads += 1
            return "pending" if self.reads == 1 else GHO

    assert _roundtrip(store, {"r": Changing(), "l": [Changing()]})[1] == {"r": "pending", "l": ["pending"]}
    assert _roundtrip(store, Changing())[1] == "pending"


def test_a_masked_object_is_stored_as_json(store):
    ref, loaded = _roundtrip(store, {GHO})
    assert (ref.mime_type, loaded) == ("application/json", "{'[REDACTED]'}")


def test_many_matches_in_one_value_are_masked_quickly():
    start = time.perf_counter()
    redact_content({"note": "1" * 30_000}, [r"\d", r'"note": "1'])
    assert time.perf_counter() - start < 5


def test_masked_keys_do_not_replace_each_other():
    for value in ("entry-one", "entry-two", "12345678"):
        register_secret_for_redaction(value)
    content = {"entry-one": 1, "[REDACTED] 2": 2, "entry-two": 3, 12345678: 4, "entry-one 2": 5, 7: 6}
    masked = redact_content(content)
    assert list(masked.values()) == [1, 2, 3, 4, 5, 6]
    assert masked["[REDACTED]"] == 1 and masked["[REDACTED] 2"] == 2 and masked["7"] == 6
    assert not any(value in json.dumps(masked) for value in ("entry", "12345678"))


@pytest.mark.parametrize("redact", [True, False])
def test_bytes_keep_their_summary(tmp_path, redact):
    store = FileSystemArtifactStore(base_dir=str(tmp_path), redact_secrets=redact)
    for data in (b"hello", b"", "caf\u00e9".encode(), b"\xff"):
        ref = store.store(data, ArtifactMetadata(agent_id="a", run_id="r"))
        assert ref.summary == str(data) and open(ref.path, "rb").read() == data


def test_binary_content_is_stored_as_is(store):
    data = b"\xff\xfe\x00"
    ref = store.store(data, ArtifactMetadata(agent_id="a", run_id="r"))
    assert open(ref.path, "rb").read() == data


def test_large_content_is_redacted_quickly():
    unterminated = "-----BEGIN PRIVATE KEY-----\n" * 40_000
    rows = [{"id": i, "name": f"user {i}", "ok": True} for i in range(10_000)]
    start = time.perf_counter()
    redact_content(unterminated)
    assert json.dumps(redact_content(rows)) == json.dumps(rows)
    assert time.perf_counter() - start < 10


def test_jwts_url_passwords_and_cloud_keys_are_masked(store):
    jwt = ".".join(["eyJ" + "a1B2" * 4] * 3)
    content = {
        "out": [jwt, "postgres://" + f"bob:{FAKE}@db/app", f"AWS_SECRET_ACCESS_KEY={FAKE}/K7"],
        "aws_secret_access_key": f"{FAKE}/K7", "tokens": [1, 2], "max_tokens": 5,
    }
    _, loaded = _roundtrip(store, content)
    assert loaded == {
        "out": ["[REDACTED]", "postgres://bob:[REDACTED]@db/app", "AWS_SECRET_ACCESS_KEY=[REDACTED]"],
        "aws_secret_access_key": "[REDACTED]", "tokens": [1, 2], "max_tokens": 5,
    }


def test_a_list_under_a_secret_key_is_masked():
    content = {SECRET: ("a", ["b"], None, {"id": 1}), "api_key": [FAKE], "names": ["x"]}
    assert redact_content(content) == {
        SECRET: ["[REDACTED]", ["[REDACTED]"], None, {"id": 1}], "api_key": ["[REDACTED]"], "names": ["x"]}


def test_token_and_scope_lists_stay_readable():
    content = {"token": ["the", " cat", 5], "tokens": ["the", ["cat"]], "petstore_auth": ["write:pets"]}
    assert redact_content(content) == content
    assert redact_content({"token": ["the", GHO], "tokens": [GHO]}) == {
        "token": ["the", "[REDACTED]"], "tokens": ["[REDACTED]"]}


def test_a_masked_key_keeps_its_value():
    assert redact_content({GHO: "x", "id": 1}) == {"[REDACTED]": "x", "id": 1}


def test_json_held_as_text_stays_loadable():
    text = json.dumps({SECRET: f"{FAKE} b", "id": 1})
    assert redact_content({"out": text}) == {"out": redact_content(text)}
    assert json.loads(redact_content(text)) == {SECRET: "[REDACTED]", "id": 1}
    text = '{"token" : 5, "secret": null, "pwd":" ", "api_key": ["' + FAKE + '"],\n "id": 1}'
    assert redact_content(text) == (
        '{"token" : "[REDACTED]", "secret": null, "pwd":"[REDACTED]", "api_key": ["[REDACTED]"],\n "id": 1}')


def test_custom_patterns_apply_to_list_items_with_their_key():
    content = {"pin": [1234, ["56"], {"id": 7}], "ids": [1234]}
    assert redact_content(content, [r'"pin": "?\d+']) == {
        "pin": ["[REDACTED]", ["[REDACTED]"], {"id": 7}], "ids": [1234]}


def test_custom_patterns_apply_to_lists_that_are_readable_by_default():
    content = {"auth": ["1234", ["56"], "read"], "token": ["the", "78"], "ids": ["1234"]}
    masked = {"auth": ["[REDACTED]", ["[REDACTED]"], "read"], "token": ["the", "78"], "ids": ["1234"]}
    rule = r'"auth": "[0-9]+'
    assert redact_content(content, [rule]) == masked
    # The default patterns still leave such lists readable when a rule is added to them.
    assert redact_content(content, [*DEFAULT_SECRET_PATTERNS, rule]) == masked


@pytest.mark.parametrize("patterns", [
    [r'"from": [\s\S]*?"to": "\w+', r'"to": "\w+'], [r'"to": "\w+', r'"from": [\s\S]*?"to": "\w+'],
])
def test_one_mask_does_not_hide_a_match_of_another_pattern(patterns):
    content = {"from": "alpha", "to": "omega", "id": 1}
    assert redact_content(content, patterns) == {"from": "[REDACTED]", "to": "[REDACTED]", "id": 1}
    assert redact_content(json.dumps(content), patterns) == '{[REDACTED]", "id": 1}'
    assert redact_content({"from": GHO, "to": GHO}, [r'"from": "gho_\w+", "to": "gho', r'"to": "\w+']) == {
        "from": "[REDACTED]", "to": "[REDACTED]"}


def test_masks_of_one_value_are_combined():
    content = {"note": f"for ACCT-12 see {GHO} or \u00e9", "pin": [f"{GHO} 1"]}
    assert redact_content(content, [r"ACCT-\d+", r'"note": "for']) == {
        "note": "[REDACTED]", "pin": ["[REDACTED] 1"]}
    assert redact_content(content, [r"ACCT-\d+"])["note"] == "for [REDACTED] see [REDACTED] or \u00e9"


@pytest.mark.parametrize("values,text,pattern", [
    # The visible part also stands inside a masked value.
    ({"prefixACCT-12suffix", "tailSecret9"}, "prefixACCT-12suffixACCT-12tailSecret9", r"(?<=suffix)ACCT-\d+"),
    # One value matches a part of the mask of another.
    ({"OpaqueValue9", "[RED"}, "OpaqueValue9", r"PIN=\d+"),
])
def test_registered_values_stay_masked_next_to_custom_patterns(values, text, pattern, monkeypatch):
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", values)
    assert redact_content(text, [pattern]) == "[REDACTED]"
    assert redact_content({"a": text}, [pattern]) == {"a": "[REDACTED]"}


def test_a_match_is_masked_when_its_place_is_unclear(monkeypatch):
    values = {"pre\\node-12suf1", "tailSecret9", 'pin \\"77\\" x', 'db pin "77" x1'}
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", values)
    content = {"a": "pre\\node-12suf1node-12tailSecret9", "status": "closed"}
    assert "node-12" not in redact_content(content, [r'node-\d+(?=[^}]*"status": "closed")'])["a"]
    assert "77" not in redact_content({"a": 'db pin "77" x1pin "77" xtailSecret9'})["a"]


def test_a_registered_value_is_masked_next_to_escaped_letters(monkeypatch):
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", {'\\"k\\": \\"hi\\"', "tailSecret9"})
    assert "hi" not in redact_content({"a": '{"k": "hi", "z": "\u00e9 tailSecret9"}'})["a"]
    assert redact_content({"a": '{"z": "\u00e9 tailSecret9", "n": 1}'}) == {"a": r'{"z": "\u00e9 [REDACTED]", "n": 1}'}


def test_a_registered_value_that_is_json_is_masked(monkeypatch):
    value = json.dumps({"credential": FAKE, "zone": 7})
    monkeypatch.setattr("praisonaiagents.secrets._redaction_values", {value, '{"' + FAKE + '": null}'})
    expected = {"credential": "[REDACTED]", "zone": "[REDACTED]"}
    assert json.loads(redact_content(value)) == expected
    assert json.loads(redact_content(f'{{"a": [{value}], "id": 1}}')) == {"a": [expected], "id": 1}
    assert json.loads(redact_content({"out": value, "id": 1})["out"]) == expected
    assert redact_content('[{"' + FAKE + '": null}, 1]') == '["[REDACTED]", 1]'
    assert redact_content({"out": value}, [r"\d{9}"]) == {"out": "[REDACTED]"}
