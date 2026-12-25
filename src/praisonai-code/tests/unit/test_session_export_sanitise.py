"""Tests for opt-in transcript redaction on session export (Issue #3426).

``praisonai session export <id> --sanitise`` must replace a seeded secret, an
absolute path, and embedded file contents with stable placeholders, while a
plain ``session export <id>`` stays byte-for-byte unchanged.
"""

import json
import random
import re
import time

import pytest

from praisonai_code.cli.state.redact import REDACT_LEVELS, redact_transcript


def _fixture_payload():
    return {
        "session_id": "sess-redact",
        "agent_name": "Tester",
        "model": "gpt-4o",
        "chat_history": [
            {
                "role": "user",
                "content": "read /home/alice/project/secret_config.yaml please",
            },
            {
                "role": "assistant",
                "content": (
                    "The file at /home/alice/project/secret_config.yaml holds "
                    "api_key=sk-ABCDEF0123456789ABCDEF and a token."
                ),
            },
            {
                "role": "user",
                "content": "and again /home/alice/project/secret_config.yaml",
            },
        ],
        "metadata": {"cwd": "/home/alice/project"},
        "message_count": 3,
    }


def test_secret_is_redacted():
    out = redact_transcript(_fixture_payload())
    dumped = json.dumps(out)
    assert "sk-ABCDEF0123456789ABCDEF" not in dumped
    assert "[redacted:secret:" in dumped


def test_absolute_path_is_redacted():
    out = redact_transcript(_fixture_payload())
    dumped = json.dumps(out)
    assert "/home/alice/project/secret_config.yaml" not in dumped
    assert "[redacted:path:" in dumped


def test_placeholders_are_stable():
    """The same value maps to the same placeholder across the transcript."""
    out = redact_transcript(_fixture_payload())
    first = out["chat_history"][0]["content"]
    third = out["chat_history"][2]["content"]
    # The repeated path yields an identical placeholder in both messages.
    assert "[redacted:path:1]" in first
    assert "[redacted:path:1]" in third


def test_input_payload_is_not_mutated():
    payload = _fixture_payload()
    original = json.dumps(payload)
    redact_transcript(payload)
    assert json.dumps(payload) == original


def test_extra_secrets_are_masked():
    payload = {"chat_history": [{"role": "user", "content": "the value is HUNTER2SECRET"}]}
    out = redact_transcript(payload, extra_secrets=["HUNTER2SECRET"])
    assert "HUNTER2SECRET" not in json.dumps(out)


def test_single_segment_posix_path_is_redacted():
    payload = {"chat_history": [{"role": "user", "content": "logs live in /tmp"}]}
    out = redact_transcript(payload)
    assert "/tmp" not in json.dumps(out)
    assert "[redacted:path:" in json.dumps(out)


def test_cwd_is_redacted_as_path_without_dangling_suffix(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cwd = str(tmp_path)
    payload = {"chat_history": [{"role": "user", "content": f"open {cwd}/config.yaml"}]}
    dumped = json.dumps(redact_transcript(payload))
    assert cwd not in dumped
    # The cwd must be masked as a path, never leaving a secret-prefixed suffix.
    assert "[redacted:secret:" not in dumped
    assert "[redacted:path:" in dumped


def test_unc_path_is_redacted():
    payload = {"chat_history": [{"role": "user", "content": r"copy \\server\share\secret.txt"}]}
    dumped = json.dumps(redact_transcript(payload))
    assert r"\\\\server\\share\\secret.txt" not in dumped
    assert "server" not in dumped
    assert "[redacted:path:" in dumped


def test_strict_masks_bearer_and_pem_but_standard_does_not():
    bearer = "Authorization: Bearer abcDEF123456ghijkl"
    pem = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIBOgIBAAJBAKj34GkxFhD\n"
        "-----END RSA PRIVATE KEY-----"
    )
    payload = {"chat_history": [{"role": "user", "content": f"{bearer}\n{pem}"}]}

    standard = json.dumps(redact_transcript(payload, level="standard"))
    assert "abcDEF123456ghijkl" in standard  # not covered by standard

    strict = json.dumps(redact_transcript(payload, level="strict"))
    assert "abcDEF123456ghijkl" not in strict
    assert "MIIBOgIBAAJBAKj34GkxFhD" not in strict
    assert "[redacted:secret:" in strict


def test_stripe_live_and_test_keys_are_redacted():
    """sk_live_/sk_test_ shapes must be masked, not only sk- (Issue #4243)."""
    # Build the credential shapes at runtime so no scannable secret literal
    # lives in source (keeps secret scanners quiet) while still exercising the
    # redaction regex with a matching string.
    live_key = "sk_" + "live_" + "51H8xQ2KZvB9nLmPqRsTuVwXy"
    test_key = "sk_" + "test_" + "ABCDEF0123456789ABCDEF"
    payload = {
        "chat_history": [
            {"role": "user", "content": f"key {live_key} here"},
            {"role": "user", "content": f"and {test_key} too"},
        ]
    }
    dumped = json.dumps(redact_transcript(payload))
    assert live_key not in dumped
    assert test_key not in dumped
    assert "[redacted:secret:" in dumped


def test_secret_named_keys_are_redacted_when_key_contains_secret_word():
    """key=value where the key *contains* a secret word (not only ends in one)
    must be masked — AWS_SECRET_ACCESS_KEY / STRIPE_SECRET_KEY (Issue #4243)."""
    # Assemble fixture values at runtime so no literal secret is committed.
    aws_value = "wJalrXUtnFEMI" + "/" + "K7MDENGbPxRfiCY"
    stripe_value = "sk_" + "live_" + "51H8xQ2KZvB9nLmPqRsTuVwXy"
    payload = {
        "chat_history": [
            {"role": "user", "content": f"AWS_SECRET_ACCESS_KEY={aws_value}"},
            {"role": "user", "content": f"STRIPE_SECRET_KEY={stripe_value}"},
        ]
    }
    dumped = json.dumps(redact_transcript(payload))
    assert "wJalrXUtnFEMI" not in dumped
    assert stripe_value not in dumped
    assert "[redacted:secret:" in dumped


def test_aws_secret_value_is_not_half_masked_by_path():
    """A secret value containing '/' must be masked whole, not leave a visible
    prefix with the tail eaten by the path regex (Issue #4243)."""
    aws_value = "wJalrXUtnFEMI" + "/" + "K7MDENGbPxRfiCY"
    payload = {
        "chat_history": [
            {"role": "user", "content": f"AWS_SECRET_ACCESS_KEY={aws_value}"}
        ]
    }
    dumped = json.dumps(redact_transcript(payload, level="strict"))
    assert "wJalrXUtnFEMI" not in dumped


def test_invalid_level_raises():
    with pytest.raises(ValueError):
        redact_transcript(_fixture_payload(), level="bogus")


def test_redact_levels_exposed():
    assert REDACT_LEVELS == ("standard", "strict")


def test_export_default_unchanged_and_sanitise_redacts(tmp_path, monkeypatch):
    """End-to-end: plain export unchanged; --sanitise scrubs the transcript."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praison_home"))

    import praisonaiagents.paths as _paths

    sessions_dir = tmp_path / "sessions"

    def _fake_get_sessions_dir():
        sessions_dir.mkdir(parents=True, exist_ok=True)
        return sessions_dir

    monkeypatch.setattr(_paths, "get_sessions_dir", _fake_get_sessions_dir)
    monkeypatch.setattr(
        "praisonaiagents.session.store.get_sessions_dir", _fake_get_sessions_dir
    )

    from praisonai_code.cli.state.project_sessions import get_project_session_store
    from praisonai_code.cli.state.session_resolver import export_session

    store = get_project_session_store()
    store.add_message(
        "sess-e2e",
        "assistant",
        "leaked sk-ABCDEF0123456789ABCDEF at /home/alice/project/config.yaml",
    )
    store.update_session_metadata("sess-e2e", agent_name="Tester", model="gpt-4o")

    plain = export_session("sess-e2e", format="json")
    assert plain is not None
    assert "sk-ABCDEF0123456789ABCDEF" in plain

    sanitised = export_session("sess-e2e", format="json", redact=True)
    assert sanitised is not None
    assert "sk-ABCDEF0123456789ABCDEF" not in sanitised
    assert "/home/alice/project/config.yaml" not in sanitised
    assert "[redacted:secret:" in sanitised

    # Default export path must not change when the flag is absent.
    assert export_session("sess-e2e", format="json") == plain


@pytest.mark.parametrize("line, kept", [
    ("AWS_SECRET_ACCESS_KEY=abcdefgh1234 done", " done"),
    ("x stripe.secret-key : 'abcdefgh1234' done", "x "),
    ("password=hunter2222 token=abcdefgh99", " "),
])
def test_key_value_secrets_are_masked(line, kept):
    out = redact_transcript({"chat_history": [{"role": "tool", "content": line}]})
    content = out["chat_history"][0]["content"]
    assert kept in content and "[redacted:secret:1]" in content
    assert not any(v in content for v in ("abcdefgh", "hunter2222", "SECRET", "stripe"))


@pytest.mark.parametrize("line, expected", [
    ("password='my long secret' done", "[redacted:secret:1] done"),
    ('api_key: "two words", next', "[redacted:secret:1], next"),
    (r"password='it\'s a secret' done", "[redacted:secret:1] done"),
    ("password='C:\\my dir\\' done", "[redacted:secret:1] done"),
    # An unclosed value does not run into the value after it.
    ("token='abcdefgh password='hunter2222'", "[redacted:secret:1] [redacted:secret:2]"),
    ("token='abcdefgh password= 'hunter2222'", "[redacted:secret:1] [redacted:secret:2]"),
    ("token='abcdefgh name='bob'", "[redacted:secret:1] name='bob'"),
    # The value after an unclosed one may start with a space or another separator.
    ("token='abcdefgh password=' hunter2222'", "[redacted:secret:1]"),
    ("token='abcdefgh password: ')hunter2222' done", "[redacted:secret:1] done"),
    ("token='aa password=' bbbbbbbb secret=' cccccccc' done", "[redacted:secret:1] done"),
    ("password='my secret token=' done", "[redacted:secret:1] done"),
    ("password='my secret token=' user='bob'", "[redacted:secret:1] user='bob'"),
    ('{"password": "my token=", "n": 1}', '{[redacted:secret:1], "n": 1}'),
    # Text between two quoted values is kept.
    ("password='my secret token=' followed by 'a note'", "[redacted:secret:1] followed by 'a note'"),
    ("password='my secret token=' (see 'a note')", "[redacted:secret:1] (see 'a note')"),
    # The value of each name is masked, also when another value holds the name.
    (r'token=\"password="two words here" done', "[redacted:secret:1] done"),
    ('token"=api_key="two words here" done', "[redacted:secret:1] done"),
    # A value may end in "=" or ":".
    ("password='my long passphrase='", "[redacted:secret:1]"),
    ("password='my long passphrase=' done", "[redacted:secret:1] done"),
    ('call(password="my long passphrase:")', "call([redacted:secret:1])"),
])
def test_quoted_values_are_masked_whole(line, expected):
    out = redact_transcript({"chat_history": [{"role": "tool", "content": line}]})
    assert out["chat_history"][0]["content"] == expected


@pytest.mark.parametrize("line, expected", [
    ('{"api_key": "two words here", "model": "gpt-4o"}', '{[redacted:secret:1], "model": "gpt-4o"}'),
    ('{"api_key":"abcd1234efgh","token":"my long pass="}', "{[redacted:secret:1],[redacted:secret:2]}"),
    ("{'password': 'my long pass=', 'n': 1}", "{[redacted:secret:1], 'n': 1}"),
    (r'{\"api_key\": \"two words here\", \"n\": 1}', r'{[redacted:secret:1], \"n\": 1}'),
    (r'\"token\": \"abcdefgh password=\"hunter2222\"', "[redacted:secret:1] [redacted:secret:2]"),
    ('"token": "abcdefgh, "password": "hunter2222"', "[redacted:secret:1]"),
    ("'password=hunter2222'", "'[redacted:secret:1]'"),
    # A literal quote or backslash inside a value that is itself inside a string.
    (r'{\"token\": \"ab\\\"cd efgh\", \"n\": 1}', r'{[redacted:secret:1], \"n\": 1}'),
    (r'{\"token\": \"C:\\\\my dir\\\\\", \"n\": 1}', r'{[redacted:secret:1], \"n\": 1}'),
    (r'"{\"token\": \"two words cut", "n"', '"{[redacted:secret:1]", "n"'),
    # A value that is masked already keeps its placeholder; counts are kept.
    ('{"api_key": "sk-' + "ABCDEF0123456789" + '"}', '{"api_key": "[redacted:secret:1]"}'),
    ('{"max_tokens": 4096, "total_tokens":1250}', '{"max_tokens": 4096, "total_tokens":1250}'),
])
def test_quoted_keys_are_recognised(line, expected):
    out = redact_transcript({"chat_history": [{"role": "tool", "content": line}]})
    assert out["chat_history"][0]["content"] == expected


@pytest.mark.parametrize("level", range(3))
@pytest.mark.parametrize("value", ['two "quoted" words', "ends in a slash \\", 'all \\" of \\\\" it="', "a: 'b' = c:"])
def test_json_inside_json_strings_is_masked_whole(value, level):
    text = json.dumps({"api_key": value})
    expected = text.replace(json.dumps("api_key") + ": " + json.dumps(value), "[redacted:secret:1]")
    for _ in range(level):
        text, expected = json.dumps(text), json.dumps(expected)
    assert redact_transcript({"content": text})["content"] == expected


def test_values_under_a_secret_name_are_masked_in_mappings():
    source = {"api_key": "two words here", "max_tokens": 4096, "token": "short", "/home/a/b": {"n": 1},
              "password": "[redacted:secret:7]", "db password": "hunter2222", "access_token": 12345678,
              "secret": 1234.56789, "token_hint x": "two words here", "is_token": True, "count": 123456789}
    assert redact_transcript({"metadata": source})["metadata"] == {
        "api_key": "[redacted:secret:1]", "max_tokens": 4096, "token": "short", "[redacted:path:1]": {"n": 1},
        "password": "[redacted:secret:7]", "db password": "[redacted:secret:2]",
        "access_token": "[redacted:secret:3]", "secret": "[redacted:secret:4]",
        "token_hint x": "two words here", "is_token": True, "count": 123456789}


def test_registered_values_are_masked_in_numbers():
    out = redact_transcript({"metadata": {"pin": 98765, "n": 12}}, extra_secrets=["98765"])
    assert out["metadata"] == {"pin": "[redacted:secret:1]", "n": 12}


@pytest.mark.parametrize("keys", [
    ["/home/a/b", "[redacted:path:1]"],
    ["[redacted:path:1]", "/home/a/b"],
    ["/home/a/b", "[redacted:path:1] (2)", "[redacted:path:1]", "/home/c"],
])
def test_mapping_entries_are_all_kept(keys):
    out = redact_transcript({"metadata": {key: n for n, key in enumerate(keys)}})["metadata"]
    assert list(out.values()) == list(range(len(keys)))
    assert not any("/home" in key for key in out)


@pytest.mark.parametrize("text, expected", [
    ("password='abc\ndefgh ij' done", "[redacted:secret:1] done"),
    ("password=hunter2\nnext line", "[redacted:secret:1]\nnext line"),
    ("password='my secret token='\nnext line", "[redacted:secret:1]\nnext line"),
    ("see dir\\sub now", "see dir[redacted:path:1] now"),
])
def test_text_is_also_read_as_it_looks_in_json(text, expected):
    assert redact_transcript({"content": [text]}, as_json=True)["content"] == [expected]


# The rules before quoted names were recognised, as one pattern each.
_PLAIN_RULES = [re.compile(rule) for rule in (
    r"(?i)(?<![A-Za-z0-9_.\-])(?=[A-Za-z0-9_.\-]*(?:api[_-]?key|secret|token|password|access[_-]?key))"
    r"[A-Za-z0-9_.\-]+\s*[:=]\s*"
    r"(?:(?P<q>['\"])(?:\\.|[:=](?!\s*(?P=q))|(?!(?P=q))[^\r\n\\:=]){8,}\\?(?P=q)|['\"]?[^\s'\"]{8,})",
    r"(?i)bearer\s+[A-Za-z0-9._\-]{8,}",
    r"\\\\[^\s\"'`]+|[A-Za-z]:[\\/][^\s\"'`]+|/[A-Za-z0-9._\-]+(?:/[^\s\"'`:]*)*",
)]


def _plain(text, rules=_PLAIN_RULES):
    for rule in rules:
        text = rule.sub("[redacted:x:1]", text)
    return text


def test_what_the_plain_rules_mask_stays_masked():
    rng = random.Random(8093)
    parts = [
        "token", "api_key", "db password", '"password"', r'\"token\"', "user", "=", "=", ": ", " = ", '="', "='",
        r'=\"', '":', "'", '"', "'", '"', r'\"', r"\'", r'\\\"', "\\", " ", " ", " ", ", ", "\n", "\t", "(", "}", "\u00e9",
        "\u00a0", " bearer ", "/", "C:\\",
    ]
    for _ in range(6000):
        words, text = [], ""
        for _ in range(rng.randint(2, 14)):
            if rng.random() < 0.3:
                words.append(f"w{len(words):02d}{'xyz' * rng.randint(0, 4)}")
                text += words[-1]
            else:
                text += rng.choice(parts)
        # Text between two quoted values is kept, which the plain rules do not tell apart.
        if re.search(r"""[=:]\s*(?=(['"]).*?[\s,(]\1\w)""", text):
            continue
        out = redact_transcript({"content": text}, level="strict")["content"]
        as_json = redact_transcript({"content": {"k": text}}, level="strict", as_json=True)["content"]
        json_plain = _plain(json.dumps({"k": text}, indent=2), _PLAIN_RULES[:2])
        for word in words:
            assert word not in out or word in _plain(text), (word, text)
            if not re.search(rf"\w\n[^'\"]*{word}", text):  # an unquoted value ends with its line
                assert word not in as_json["k"] or word in json_plain, (word, text)


def test_values_are_masked_and_the_text_around_them_is_kept():
    rng = random.Random(8093)
    for _ in range(4000):
        values, words, parts = [], [], []
        for n in range(rng.randint(1, 6)):
            quote = rng.choice("'\"")
            if rng.random() < 0.5:
                name = rng.choice(["password", "MY_TOKEN", "client-secret"])
                new = [f"value{n}{i}zz" for i in range(rng.randint(1, 3))]
                ending = rng.choice(["", "", "=", ":", " token=", "!"])
                quoted_name = f"{quote}{name}{quote}" if rng.random() < 0.3 else name
                parts.append(quoted_name + rng.choice(["=", ": ", " = "]) + quote + " ".join(new) + ending + quote)
                values += new
            else:
                words.append(f"word{n}")
                parts.append(rng.choice([words[-1], f"{quote}{words[-1]}{quote}", f"name={quote}{words[-1]}{quote}"]))
        text = rng.choice([" ", ", ", "; ", "\n"]).join(parts)
        for as_json in (False, True):
            out = redact_transcript({"content": [text]}, as_json=as_json)["content"][0]
            assert not [v for v in values if v in out], text
            assert all(w in out for w in words), text


@pytest.mark.parametrize("level", REDACT_LEVELS)
def test_sanitised_legacy_json_export_is_valid_json(tmp_path, monkeypatch, level):
    from praisonai_code.cli.state import session_resolver
    from praisonai_code.cli.state.sessions import SessionManager

    monkeypatch.setattr("praisonai_code.cli.state.sessions.ensure_config_dirs", lambda: None)
    manager = SessionManager(tmp_path)
    folder = tmp_path / "legacy-1"
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps({
        "session_id": "legacy-1", "run_id": "r", "trace_id": "t",
        "created_at": "2026-01-01T00:00:00", "updated_at": "2026-01-01T00:00:00",
        "config_summary": {"api_key": "two words here", "model": "gpt-4o", "db password": "hunter2222",
                           "password": 12345678, "max_tokens": 4096},
    }))
    (folder / "events.jsonl").write_text(json.dumps(
        {"event": "tool", "message": "password='my long secret' done", "data": {"/home/a/b": "caf\u00e9"}}) + "\n")
    monkeypatch.setattr("praisonai_code.cli.state.sessions.get_session_manager", lambda: manager)
    monkeypatch.setattr(session_resolver, "_canonical_stores", lambda project_path=None: [])

    plain = session_resolver.export_session("legacy-1", format="json")
    assert plain == manager.export("legacy-1", format="json")
    out = json.loads(session_resolver.export_session("legacy-1", format="json", redact=True, redact_level=level))
    assert out["metadata"]["config_summary"] == {
        "api_key": "[redacted:secret:1]", "model": "gpt-4o", "db password": "[redacted:secret:2]",
        "password": "[redacted:secret:3]", "max_tokens": 4096}
    assert out["events"][0]["message"] == "[redacted:secret:4] done"
    assert out["events"][0]["data"] == {"[redacted:path:1]": "caf\u00e9"}


def test_usage_totals_stay_numbers():
    usage = {"total_tokens": 123456789, "cached_tokens": 12345678.0, "tokens_used": 12345678,
             "promptTokenCount": 12345678, "token_usage": 12345678}
    out = redact_transcript({"metadata": {"usage": usage}})
    assert out == {"metadata": {"usage": usage}}


@pytest.mark.parametrize("name", ["password", "api_token", "token", "tokensecret", "tokens_password", "tokens_api_key"])
def test_long_numbers_under_a_secret_name_are_masked(name):
    assert redact_transcript({"a": {name: 12345678}}) == {"a": {name: "[redacted:secret:1]"}}


def test_a_registered_value_is_masked_under_a_usage_name():
    out = redact_transcript({"total_tokens": 123456789}, extra_secrets=["123456789"])
    assert out == {"total_tokens": "[redacted:secret:1]"}


@pytest.mark.parametrize("text", [
    "a" * 100_000 + " " + "token" * 20_000 + " token='" + "= " * 50_000,
    "'" + "token" * 20_000 + '"token" ' * 20_000,
    "token='" + ": '" * 50_000,
    "token='abc=" + " " * 100_000 + "x",
])
def test_long_tokens_are_scanned_in_linear_time(text):
    start = time.process_time()
    out = redact_transcript({"chat_history": [{"role": "tool", "content": text}]})
    assert out["chat_history"][0]["content"] == text
    assert time.process_time() - start < 10  # generous; well under a second


@pytest.mark.parametrize("unit", ["if 'token':\n  abcdefgh, ", "\\", "\\'", "token=", "token=,'token\"=", "password=' ", "token='abcdefgh password=' ", "token=\\\"a 'token' "])
def test_long_quoted_values_are_scanned_in_linear_time(unit):
    start = time.process_time()
    for as_json in (False, True):
        redact_transcript({"content": "token='pass " + unit * 50_000}, as_json=as_json)
    assert time.process_time() - start < 10  # generous; well under a second


@pytest.mark.parametrize("text, shown", [
    ("password=hunter2!\nPublic notice", "[redacted:secret:1]\nPublic notice"),
    ('password="correct horse\nbattery staple" done', "[redacted:secret:1] done"),
    ("password='correct horse\nbattery staple' done", "[redacted:secret:1] done"),
    ("api_key=(\nhunter2secret9\n) done", "[redacted:secret:1]\n) done"),
    ("api_key: >-\nhunter2secret9\ndone", "[redacted:secret:1]\ndone"),
    ("pwd=x\nPublic notice", "pwd=x\nPublic notice"),
    ("token: |+\nhunter2secret9\ndone", "[redacted:secret:1]\ndone"),
    ("token: `\nhunter2secret9\ndone", "[redacted:secret:1]\ndone"),
    ('password="hunter\nnotes\nHe said "hi" to all" done', "[redacted:secret:1] done"),
    ('password="hunter\nHe said "hi" to all" done name="x"', '[redacted:secret:1] done name="x"'),
    ('password="correct horse\nbattery staple=" label="public\nnote"', '[redacted:secret:1] label="public\nnote"'),
    ('secret_key="MIIBhunter\nabcdefg=" done', "[redacted:secret:1] done"),
    *[(f'password="hunter\n{inner} now" done', "[redacted:secret:1] done") for inner in (
        'replace("hi", "")', 'replace("", "hi")', 'split(" ")', 'split(",")', 'f(", ".join(x))', 'say ""hi""',
        'a+" "+b', 'split(" ") key=" x"',
    )],
    *[(f'password="hunter\nnotes{after}', "[redacted:secret:1]" + after.partition('"')[2]) for after in (
        '" + "" + "b"', '", " ", ""', '"; f("a", "")', '\n  ", " ", "x"', ' " name="x"', ' " and "x"',
        '=" name="x"', '=", ""', '" if x else ""', '", sep=" ", end=""',
    )],
    ('password="hunter\nsplit("", a) token="\nother secret text\n" done', "[redacted:secret:1] done"),
    ('password="hunter\nnotes" name="x"', '[redacted:secret:1] name="x"'),
    *[(text, text) for text in (
        'token="abcdefg\nuser=" bob"',
        'pw = input("Password: ")\nhost = input("Host: ")',
        'if line.startswith("token="):\n    user = parse(line)\n    log("ok")',
        'echo -n "Enter password: "\nread pw; echo "" "done"',
        'raise ValueError("Missing token:")\nprint("a", "b")',
        'password="hunter\nnotes\nHe said "hi" to all',
    )],
    ('password: "short",\nname: "Public notice"', 'password: "short",\nname: "Public notice"'),
])
def test_a_json_export_masks_a_value_and_not_the_next_line(text, shown):
    assert redact_transcript({"m": text}, as_json=True) == {"m": shown}


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("text", [
    "if key == 'api_key':\n    continue\nx = 1",
    'case "token":\n    validate_token(x)',
    'switch(k){case "token":\r\n\tthis.token = value;',
    'elif name in "db password":\n\n    settings[name] = v',
    'while a and \\\n  k != "secret":\n    counter_x += 1',
    'case "a" | "token":\n    user_name, other = load()',
])
def test_the_statement_under_a_test_for_a_name_is_kept(text, as_json):
    assert redact_transcript({"m": text}, as_json=as_json) == {"m": text}


@pytest.mark.parametrize("text, shown", [
    ('"token":\n  hunter2222', "[redacted:secret:1]"),
    ('{"password":\n    hunter(2222)}', "{[redacted:secret:1]"),
    ('{"a": 1 if b else 2, "token":\n    hunter(2222)}', '{"a": 1 if b else 2, [redacted:secret:1]'),
    ('case: "password":\n  hunter(2222)', "case: [redacted:secret:1]"),
    ('if you set "password":\n  hunter2222', "if you set [redacted:secret:1]"),
    ('if k == "password":\n    "hunter2222"', "if k == [redacted:secret:1]"),
    ('if k == "token":\n    ab++cd==', "if k == [redacted:secret:1]"),
])
def test_a_value_on_the_line_after_its_name_is_masked(text, shown):
    assert redact_transcript({"m": text}) == {"m": shown}


@pytest.mark.parametrize("line_break", ["\n", "\r\n"])
@pytest.mark.parametrize("ending", [",", "`", ":", "{", "=", "=="])
def test_an_unquoted_value_ends_with_its_line_in_a_json_export(ending, line_break):
    text = f"token: abcdefgh{ending}{line_break}next line"
    assert redact_transcript({"m": text}, as_json=True) == {"m": f"[redacted:secret:1]{line_break}next line"}


def test_many_keys_with_one_masked_name_are_all_kept():
    keys = [" ".join("samplevalue" if n >> i & 1 else "[redacted:secret:1]" for i in range(10)) for n in range(1024)]
    out = redact_transcript({"m": {key: key.count("sample") for key in keys}}, extra_secrets=["samplevalue"])
    assert len(out["m"]) == 1024 and "samplevalue" not in str(out)


def test_a_name_in_other_letters_is_recognised():
    text = "pa\u017f\u017fword=hunter2222 and api_\u212aey: hunter3333"
    assert redact_transcript({"m": text}) == {"m": "[redacted:secret:1] and [redacted:secret:2]"}


HELD = {
    "list": {"auth": ["longervalue1", "longervalue2"]},
    "plural": {"passwords": ["longervalue1"], "tokens": ("longervalue2",)},
    "mapping": {"api_keys": {"main": "longervalue1", "more": ["longervalue2", 123456789]}},
    "pair": {"name": "DB_PASSWORD", "value": "longervalue1"},
    "value first": {"value": "longervalue1", "key": "api_key"},
    "other names": {"private_key": "longervalue1", "auth": "longervalue2", "db_passphrase": "longervalue3"},
}


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("level", REDACT_LEVELS)
@pytest.mark.parametrize("form", [
    lambda d: d, json.dumps, lambda d: json.dumps(d, indent=2), repr, lambda d: json.dumps({"out": json.dumps(d)}),
], ids=["data", "json", "indented", "repr", "escaped"])
@pytest.mark.parametrize("held", HELD)
def test_values_below_or_beside_a_secret_name_are_masked(held, form, level, as_json):
    shown = str(redact_transcript({"m": form(HELD[held])}, level=level, as_json=as_json))
    assert "longervalue" not in shown and "123456789" not in shown
    assert "[redacted:secret:1]" in shown


@pytest.mark.parametrize("data", [
    {"tokens": {"prompt": 123456789, "x": "short"}}, {"author": ["Jane Smith long"]},
    {"name": "color", "value": "longervalue1"}, {"auth_mode": "required", "keys": ["longervalue1"]}])
def test_counts_and_other_names_stay(data):
    for form in (dict, json.dumps):
        assert redact_transcript({"m": form(data)}, as_json=True) == {"m": form(data)}
