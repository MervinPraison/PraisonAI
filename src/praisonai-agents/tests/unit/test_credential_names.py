"""One rule for credential names: what stands below or beside one is masked everywhere."""

import json
import time

import pytest

from praisonaiagents.context.artifacts import redact_content
from praisonaiagents.secrets import is_credential_name, redact_outbound
from praisonaiagents.trace.redact import redact_dict, redact_string, scrub_pii_text

FAKE, OTHER = "hunter2hunter", "tok-abcdef123456"
HELD = {
    "list": {"auth": [FAKE, OTHER]},
    "plural": {"passwords": [FAKE], "tokens": [OTHER], "id": 7},
    "mapping": {"api_keys": {"main": FAKE, "more": [OTHER]}},
    "nested": {"password": {"value": FAKE, "old": [[OTHER]]}, "note": "kept text"},
    "pair": {"name": "DB_PASSWORD", "value": FAKE},
    "pair with more fields": {"key": "api_key", "type": "env", "n": 3, "value": [FAKE]},
    "value first": {"value": FAKE, "name": "password"},
}
FORMS = {"json": json.dumps, "indented": lambda d: json.dumps(d, indent=2), "repr": repr,
         "escaped": lambda d: json.dumps({"out": json.dumps(d)})}
TEXT_MASKS = {"outbound": lambda t: redact_outbound(t, assignments=True), "trace": redact_string,
              "private text": scrub_pii_text, "artifact": redact_content}


@pytest.mark.parametrize("mask", TEXT_MASKS)
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("held", HELD)
def test_text_is_masked_and_keeps_its_shape(held, form, mask):
    data = HELD[held]
    masked = TEXT_MASKS[mask](FORMS[form](data))
    assert FAKE not in masked and OTHER not in masked
    assert TEXT_MASKS[mask](masked) == masked
    if form != "repr":
        loaded = json.loads(masked)
        loaded = json.loads(loaded["out"]) if form == "escaped" else loaded
        assert list(loaded) == list(data)
        assert {k: loaded[k] for k in ("id", "note", "n", "name", "type") if k in data} == {
            k: data[k] for k in ("id", "note", "n", "name", "type") if k in data}


@pytest.mark.parametrize("mask", [redact_dict, redact_content])
@pytest.mark.parametrize("held", HELD)
def test_data_is_masked(held, mask):
    masked = str(mask({"rows": [HELD[held]]}))
    assert FAKE not in masked and OTHER not in masked


@pytest.mark.parametrize("text", [
    'Unexpected token: { in "file.js" at x',
    'const token = { get() { return "abcdef123456" } }',
    'password = [getpass("Enter it now")]',
    '{"tokens": ["the", " cat"], "max_tokens": [12345678]}',
    '{"tokens": {"prompt": 1200, "completion": 300}}',
    '{"petstore_auth": ["write:pets", "read:pets"]}',
    """{"auth": {"title": "Sign in to continue.", "noAccount": "Don't have an account?"}}""",
    '{"author": ["Jane Smith 1234567"], "keys": ["a1b2c3d4e5"]}',
    '{"name": "color", "value": "a1b2c3d4e5"}',
])
def test_code_counts_and_other_names_are_left_alone(text):
    assert redact_outbound(text, assignments=True) == text


def test_a_cut_off_text_is_masked_to_its_end():
    assert redact_string('{"auth": ["' + FAKE) == '{"auth": ["[REDACTED]'


def test_names():
    assert all(map(is_credential_name, ["password", "DB_PASSWORDS", "openaiApiKey", "tokens", "auth", "x-auth"]))
    assert not any(map(is_credential_name, ["author", "token_count", "keys", "username", "max_tokens_left"]))


@pytest.mark.parametrize("text", [
    "token: [" * 50_000, '"password": ["' * 50_000, '"name": "password", ' * 50_000, '"value": "x", ' * 50_000,
    ": " * 200_000 + "[", '"password": ' + "[" * 200_000, '"value": \'' * 50_000])
def test_long_text_is_read_in_linear_time(text):
    start = time.process_time()
    redact_outbound(text, assignments=True)
    redact_string(text)
    assert time.process_time() - start < 10  # generous; well under a second


@pytest.mark.parametrize("value", ["Bearer abcdefghijklm", "Basic abcdefghijklm", "pass word 12"])
def test_a_scheme_or_a_digit_below_auth_is_masked(value):
    assert redact_outbound(json.dumps({"auth": [value]}), assignments=True) == '{"auth": ["[REDACTED]"]}'


@pytest.mark.perf
def test_the_time_for_a_value_below_auth_grows_with_its_length():
    start = time.perf_counter()
    for unit in (".:", ".", "a ", " a"):
        redact_outbound('{"auth": ["' + unit * 1500 + '9"]}', assignments=True)
    assert time.perf_counter() - start < 2


def test_a_quote_left_open_ends_with_the_json_string_around_it():
    import json

    from praisonaiagents.trace.redact import redact_string

    text = json.dumps({"note": "password='first", "more": "token='second", "count": 1})
    masked = redact_string(text)
    assert json.loads(masked)["count"] == 1
    assert "first" not in masked and "second" not in masked
    assert redact_string("password='never closed, at all") == "password='[REDACTED]'"
