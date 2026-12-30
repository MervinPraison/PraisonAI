"""Unit tests for first-class secret references (Issue #3102).

Covers the core ``SecretRef`` type, the ``env`` / ``file`` / ``exec`` resolvers,
availability reporting, backward-compatible plaintext / ``${ENV}`` handling, and
the log-redaction registry — all stdlib-only, protocol-first core surface.
"""

import os

import pytest

from praisonaiagents.secrets import (
    AVAILABLE,
    MISSING,
    UNAVAILABLE,
    DefaultSecretResolver,
    EgressGuardProtocol,
    OutboundRedactor,
    SecretRef,
    SecretResolution,
    SecretResolver,
    desentinelize,
    has_sentinel,
    is_secret_ref,
    redact_outbound,
    redact_secrets,
    register_resolver,
    register_secret_for_redaction,
    resolve_secret,
    sentinelize,
)


@pytest.fixture(autouse=True)
def _isolate_secret_registries(monkeypatch):
    """Keep test secrets and resolvers out of other tests in the worker."""
    import praisonaiagents.secrets as secrets

    monkeypatch.setattr(secrets, "_resolvers", {})
    monkeypatch.setattr(secrets, "_redaction_values", set())
    monkeypatch.setattr(secrets, "_sentinel_to_secret", {})
    monkeypatch.setattr(secrets, "_secret_to_sentinel", {})


def test_secret_ref_validates_source():
    with pytest.raises(ValueError):
        SecretRef(source="bogus", id="x")


def test_secret_ref_requires_id():
    with pytest.raises(ValueError):
        SecretRef(source="env", id="")


def test_secret_ref_repr_hides_no_value():
    ref = SecretRef(source="file", id="/run/secrets/token")
    assert "token" in repr(ref)  # id is a locator, safe to show
    assert repr(ref).startswith("SecretRef(")


def test_default_resolver_env_available(monkeypatch):
    monkeypatch.setenv("MY_TOKEN_3102", "s3cr3t-value")
    res = DefaultSecretResolver().resolve(SecretRef("env", "MY_TOKEN_3102"))
    assert res.status == AVAILABLE
    assert res.value == "s3cr3t-value"
    assert res.available is True


def test_default_resolver_env_missing(monkeypatch):
    monkeypatch.delenv("NOPE_3102", raising=False)
    res = DefaultSecretResolver().resolve(SecretRef("env", "NOPE_3102"))
    assert res.status == MISSING
    assert res.value is None


def test_default_resolver_env_empty_is_unavailable(monkeypatch):
    monkeypatch.setenv("EMPTY_3102", "   ")
    res = DefaultSecretResolver().resolve(SecretRef("env", "EMPTY_3102"))
    assert res.status == UNAVAILABLE


def test_default_resolver_file(tmp_path):
    p = tmp_path / "token"
    p.write_text("file-secret\n")
    res = DefaultSecretResolver().resolve(SecretRef("file", str(p)))
    assert res.status == AVAILABLE
    assert res.value == "file-secret"


def test_default_resolver_file_missing(tmp_path):
    res = DefaultSecretResolver().resolve(SecretRef("file", str(tmp_path / "nope")))
    assert res.status == MISSING


def test_default_resolver_exec():
    res = DefaultSecretResolver().resolve(
        SecretRef("exec", "python -c \"print('exec-secret')\"")
    )
    assert res.status == AVAILABLE
    assert res.value == "exec-secret"


def test_default_resolver_exec_nonzero():
    res = DefaultSecretResolver().resolve(SecretRef("exec", "python -c \"import sys; sys.exit(3)\""))
    assert res.status == UNAVAILABLE


def test_resolve_secret_plaintext_backward_compatible():
    res = resolve_secret("123456:ABCdef")
    assert res.available
    assert res.value == "123456:ABCdef"


def test_resolve_secret_env_placeholder(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN_3102", "tg-token")
    res = resolve_secret("${TELEGRAM_BOT_TOKEN_3102}")
    assert res.available
    assert res.value == "tg-token"


def test_resolve_secret_env_placeholder_missing(monkeypatch):
    monkeypatch.delenv("MISSING_ENV_3102", raising=False)
    res = resolve_secret("${MISSING_ENV_3102}")
    assert res.status == MISSING


def test_resolve_secret_dict_reference(tmp_path):
    p = tmp_path / "tok"
    p.write_text("dict-ref-secret")
    res = resolve_secret({"source": "file", "id": str(p)})
    assert res.available
    assert res.value == "dict-ref-secret"


def test_resolve_secret_registers_redaction(tmp_path):
    p = tmp_path / "tok"
    p.write_text("redact-me-9999")
    resolve_secret({"source": "file", "id": str(p)})
    assert redact_secrets("token is redact-me-9999 here") == "token is [REDACTED] here"


def test_is_secret_ref():
    assert is_secret_ref(SecretRef("env", "X"))
    assert is_secret_ref({"source": "env", "id": "X"})
    assert not is_secret_ref("plaintext")
    assert not is_secret_ref({"other": "key"})


def test_redaction_ignores_short_values():
    register_secret_for_redaction("ab")  # too short
    assert redact_secrets("ab cd") == "ab cd"


def test_redaction_longest_first():
    register_secret_for_redaction("abcd")
    register_secret_for_redaction("abcdefgh")
    assert redact_secrets("value=abcdefgh") == "value=[REDACTED]"


@pytest.mark.parametrize("value", ["ollama", "lm-studio", "not-needed", "local", "EMPTY", "none"])
def test_placeholder_keys_are_not_masked(value):
    resolve_secret(value)
    text = f"model {value}/llama3 at {value}, key={value}"
    assert redact_outbound(text) == text


def test_short_word_value_is_masked_as_a_whole_word():
    register_secret_for_redaction("test")
    text = "pytest tests the latest contest"
    assert redact_secrets(text) == text
    assert redact_secrets("key=test, 'test' test_1 1test") == (
        "key=[REDACTED], '[REDACTED]' [REDACTED]_1 1[REDACTED]")


@pytest.mark.parametrize("text", [
    "https://u:{}@host/{}?k={}", '{{"k":"{}"}}', r'"a\n{}\n"', r"\x3d{}", r"\u003d{}",
    "k%3D{}%26", "\x1b[31m{}\x1b[0m", "{}", "a_{}_b", "Bearer {}.", "1{}2",
])
@pytest.mark.parametrize("secret", ["qz" * 4, "qz1" * 2, "qz-qz", "qz" * 8])
def test_real_values_are_masked_next_to_any_separator(text, secret):
    register_secret_for_redaction(secret)
    assert secret not in redact_secrets(text.format(secret, secret, secret))


@pytest.mark.parametrize("secret", ["qz1" * 2, "sk-test", "qz" * 8])
def test_values_that_are_no_plain_word_are_masked_inside_words(secret):
    register_secret_for_redaction(secret)
    assert redact_secrets(f"abc{secret}def") == "abc[REDACTED]def"


def test_key_blocks_are_masked_in_linear_time():
    import time

    begin, end = "-----BEGIN PRIVATE KEY-----\n", "-----END PRIVATE KEY-----"
    assert redact_outbound(f"a {begin}x\n{end} b") == "a [REDACTED] b"
    assert "x" not in redact_outbound(f"{begin}x\n{begin}x\n{end}")
    start = time.perf_counter()
    redact_outbound(begin * 10_000)
    assert time.perf_counter() - start < 5


def test_custom_resolver_registration():
    class _Fixed(SecretResolver):
        def resolve(self, ref):
            return SecretResolution(AVAILABLE, value="from-custom")

    register_resolver("env", _Fixed())
    try:
        res = resolve_secret(SecretRef("env", "IGNORED"))
        assert res.value == "from-custom"
    finally:
        # Reset the registry entry so we don't leak into other tests.
        import praisonaiagents.secrets as s
        s._resolvers.pop("env", None)


# ── Outbound redaction (Issue #5055) ──────────────────────────────────────


def test_redact_outbound_masks_registered_secret():
    register_secret_for_redaction("sk-registered-outbound-1234")
    out = redact_outbound("your key is sk-registered-outbound-1234 done")
    assert out == "your key is [REDACTED] done"


def test_redact_outbound_masks_unregistered_credential_shapes():
    # None of these are registered; they are caught purely by shape.
    assert "AKIA" not in redact_outbound("id AKIAIOSFODNN7EXAMPLE here")
    assert "sk-" not in redact_outbound("key sk-abcDEF123456ghiJKL789 end")
    ghp = "found ghp_" + "a" * 36 + " token"
    assert "ghp_" not in redact_outbound(ghp)


def test_redact_outbound_masks_private_key_block():
    pem = (
        "before -----BEGIN RSA PRIVATE KEY-----\n"
        "MIIBmid...line\n"
        "-----END RSA PRIVATE KEY-----after"
    )
    out = redact_outbound(pem)
    assert "PRIVATE KEY" not in out
    assert "before" in out and "after" in out


def test_redact_outbound_leaves_ordinary_text_unchanged():
    text = "The meeting is at 3pm in room 1234, bring your laptop."
    assert redact_outbound(text) == text


def test_redact_outbound_handles_empty_and_none():
    assert redact_outbound("") == ""
    assert redact_outbound(None) is None


def test_outbound_redactor_protocol_is_runtime_checkable():
    class _R:
        def redact(self, text):
            return text

    assert isinstance(_R(), OutboundRedactor)

    class _NotR:
        pass

    assert not isinstance(_NotR(), OutboundRedactor)


# ── Secret sentinelisation (Issue #5722) ──────────────────────────────────


def test_sentinelize_replaces_plaintext_with_opaque_token():
    secret = "super-secret-egress-value-5722"
    token = sentinelize(secret)
    assert token != secret
    assert secret not in token
    assert token.startswith("oc-sent-")


def test_sentinelize_is_stable_per_process():
    secret = "stable-token-secret-5722"
    assert sentinelize(secret) == sentinelize(secret)


def test_sentinelize_hides_short_secrets_too():
    # A short PIN/password must be hidden just like a long key — the opaque,
    # random token never collides with ordinary text, so there is no minimum
    # length. Only empty / non-string values pass through verbatim.
    for short in ("1", "ab", "pin"):
        token = sentinelize(short)
        assert token != short
        assert token.startswith("oc-sent-")
        assert has_sentinel(f"x={token}") is True
        assert desentinelize(f"x={token}") == f"x={short}"
    assert sentinelize("") == ""


def test_desentinelize_only_touches_tokens_in_the_text():
    # Minting many secrets must not slow a request that carries just one token:
    # desentinelize looks up only the token shapes present in the input.
    kept = [sentinelize(f"many-secret-{i}-5722") for i in range(50)]
    one = sentinelize("just-this-one-secret-5722")
    out = desentinelize(f"Authorization: Bearer {one}")
    assert out == "Authorization: Bearer just-this-one-secret-5722"
    # Unrelated tokens are not substituted into the text.
    for other in kept:
        assert other not in out


def test_desentinelize_ignores_unknown_token_shaped_strings():
    forged = "oc-sent-" + "0" * 32
    assert desentinelize(f"k={forged}") == f"k={forged}"
    assert has_sentinel(f"k={forged}") is False


def test_desentinelize_round_trips_only_on_egress():
    secret = "round-trip-secret-5722"
    token = sentinelize(secret)
    # Model-visible text carries only the sentinel.
    model_text = f"Authorization: Bearer {token}"
    assert secret not in model_text
    # Egress guard substitutes the real value back on the wire.
    assert desentinelize(model_text) == f"Authorization: Bearer {secret}"


def test_desentinelize_leaves_text_without_sentinel_unchanged():
    assert desentinelize("no sentinel here") == "no sentinel here"
    assert desentinelize("") == ""
    assert desentinelize(None) is None


def test_has_sentinel_detects_minted_token():
    token = sentinelize("detect-me-secret-5722")
    assert has_sentinel(f"k={token}") is True
    assert has_sentinel("k=plain-value") is False
    assert has_sentinel("") is False


def test_sentinelized_secret_is_registered_for_redaction():
    secret = "redact-via-sentinel-5722"
    sentinelize(secret)
    assert redact_secrets(f"leaked {secret} here") == "leaked [REDACTED] here"


def test_egress_guard_protocol_is_runtime_checkable():
    class _Guard:
        def sentinel_for(self, ref):
            return "oc-sent-x"

        def allow_egress(self, host, ref):
            return True

    assert isinstance(_Guard(), EgressGuardProtocol)

    class _NotGuard:
        pass

    assert not isinstance(_NotGuard(), EgressGuardProtocol)


# Built at run time, so that no literal here looks like a credential.
JWT = ".".join(["eyJ" + "a1B2" * 4] * 3)
FAKE = "x1" * 4


@pytest.mark.parametrize("text,expected", [
    (f"got {JWT} back", "got [REDACTED] back"),
    ("postgres://" + f"bob:{FAKE}@db/app", "postgres://bob:[REDACTED]@db/app"),
    ("redis://" + f":{FAKE}@{FAKE}@db:6379/0", "redis://:[REDACTED]@db:6379/0"),
    ("postgres://" + "bob:1234)x@db/app", "postgres://bob:[REDACTED]@db/app"),
    ("postgres://" + "admin:admin@prod-db.example.com/app", "postgres://admin:[REDACTED]@prod-db.example.com/app"),
    ("postgres://" + "admin:admin@localhost.example.com", "postgres://admin:[REDACTED]@localhost.example.com"),
    ("postgres://" + f"bob:{FAKE}'z@db/app", "postgres://bob:[REDACTED]@db/app"),
    ("postgres://" + f"o'brien:{FAKE}@db/app", "postgres://o'brien:[REDACTED]@db/app"),
    ("'postgres://" + f"bob:{FAKE}@db',me@example.com", "'postgres://bob:[REDACTED]@db',me@example.com"),
    ("smtp://" + f"bob@example.com:{FAKE}@smtp.example.com:587", "smtp://bob@example.com:[REDACTED]@smtp.example.com:587"),
    ("postgres://" + f"bob:$a{FAKE}@db", "postgres://bob:[REDACTED]@db"),
    ("don't: postgres://" + f"bob:{FAKE}'!x@db", "don't: postgres://bob:[REDACTED]@db"),
    ("'postgres://" + f"o'brien:{FAKE}@db/app'", "'postgres://o'brien:[REDACTED]@db/app'"),
    ("postgres://" + f"ghp_{'a1B2' * 9}:{FAKE}@db/app", "postgres://[REDACTED]:[REDACTED]@db/app"),
    ("postgres://" + f"bob:x,ghp_{'a1B2' * 9},{FAKE}@db/app", "postgres://bob:[REDACTED]@db/app"),
    ("postgres://" + "app:!!$$@db/app", "postgres://app:[REDACTED]@db/app"),
    ("postgres://" + "app:db_password@prod.example.com/app", "postgres://app:[REDACTED]@prod.example.com/app"),
])
def test_redact_outbound_masks_jwts_and_url_passwords(text, expected):
    assert redact_outbound(text) == expected


def test_url_with_an_apostrophe_in_the_username_is_masked_in_both_modes():
    text = "'postgres://" + f"o'brien:{FAKE}@db/app'"
    for assignments in (False, True):
        assert redact_outbound(text, assignments=assignments) == "'postgres://o'brien:[REDACTED]@db/app'"


@pytest.mark.parametrize("assignments", [False, True])
@pytest.mark.parametrize("first", ["[REDACTED]", "ghp_" + "a1B2" * 9])
@pytest.mark.parametrize("text,expected", [
    # The rest of a password whose first part is masked.
    ("%s@tail9@db/app", "[REDACTED]@db/app"),
    ("%s@a@b9@db:5432/app", "[REDACTED]@db:5432/app"),
    ("%s@@db", "[REDACTED]@db"),
    ("%s@p,q9@db/app", "[REDACTED]@db/app"),
    ("%s@p,q9@db.example.com/app", "[REDACTED]@db.example.com/app"),
    ("%s@p,q9@db.example.com:5432", "[REDACTED]@db.example.com:5432"),
    ("%s@p;q9@10.0.0.5", "[REDACTED]@10.0.0.5"),
    # Text with email addresses behind the URL stays.
    ("%s@tail9@db,me@example.com", "[REDACTED]@db,me@example.com"),
    ("%s@db:5432;me@example.com, x", "[REDACTED]@db:5432;me@example.com, x"),
    ("%s@db,me@example.com,you@example.org.", "[REDACTED]@db,me@example.com,you@example.org."),
    ("%s@db)(mailto:me@example.com)", "[REDACTED]@db)(mailto:me@example.com)"),
    ("%s@db\\nme@example.com", "[REDACTED]@db\\nme@example.com"),
    ("%s@db&email=me@example.com", "[REDACTED]@db&email=me@example.com"),
    ("%s@db/app,me@example.com", "[REDACTED]@db/app,me@example.com"),
    ("%s@db and me@example.com", "[REDACTED]@db and me@example.com"),
])
def test_url_password_that_is_partly_masked(text, expected, first, assignments):
    out = "postgres://bob:" + expected
    assert redact_outbound("postgres://bob:" + text % first, assignments=assignments) == out
    assert redact_outbound(out, assignments=assignments) == out


def test_partly_masked_url_password_in_single_quotes():
    text = "['postgres://bob:[REDACTED]@tail9@db','me@example.com']"
    assert redact_outbound(text) == "['postgres://bob:[REDACTED]@db','me@example.com']"


@pytest.mark.parametrize("text", [
    f"password={FAKE}", f'client = Client(api_key="{FAKE}")', "postgres://" + "user:password@localhost/db",
    "postgres://" + "postgres:postgres@localhost/db", "docker://alpine:3.19@sha256:ab12", "https://example.com/@me",
    "ssh://git@example.com:22/a", r"http://localhost:8080\nme@example.com",
    "http://localhost:8080,me@example.com", "wss://h:8080;me@example.com", "postgres://localhost:5432,me@example.com",
    "postgres://" + "admin:admin@127.0.0.1:5432/db", "postgres://" + "admin:admin@[::1]/db",
    "http://localhost:8080 and me@example.com", "[a](http://h:8080)(mailto:me@example.com)",
    "'http://h:8080',me@example.com", f"'postgres://bob:{FAKE}',me@example.com", "'http://h',b:c@example.com",
    "postgres://" + "u:***@h", "postgres://" + "u:...@h", "postgres://" + "u:$PW@h", "https://" + "x:$1@h", "https://" + "x:$TOKEN_V2@h", "postgres://" + "u:$db_pw@h",
    "[f'http://h:{port}','me@example.com']", "postgres://" + "u:[REDACTED]@db,me@example.com", "postgres://" + "u:@h",
    "postgresql://" + "%(user)s:%(password)s@%(host)s/%(db)s", "postgres://" + "u:\u2026@h", "postgres://" + "u:---@h",
    "{'site':'see http://example.com','mail':'me@example.com'}", "'DB=postgres://'+user+':'+password+'@'+host",
    r"See http://example.com:\nme@example.com", "ssh://git@example.com:22,me@example.com",
])
def test_redact_outbound_keeps_examples_in_replies(text):
    assert redact_outbound(text) == text


@pytest.mark.parametrize("text,expected", [
    (f"api_key={FAKE} x", "api_key=[REDACTED] x"),
    (f"AWS_SECRET_ACCESS_KEY={FAKE}/K7+bPx==", "AWS_SECRET_ACCESS_KEY=[REDACTED]"),
    ("dbPassword: hunter", "dbPassword: [REDACTED]"),
    ('{"password": "a\\"b c", "n": 1}', '{"password": "[REDACTED]", "n": 1}'),
    ('{\\"token\\": \\"abc def\\", \\"n\\": 1}', '{\\"token\\": \\"[REDACTED]\\", \\"n\\": 1}'),
    ("password='cut off", "password='[REDACTED]"),
    (f"Authorization: Basic {FAKE}", "Authorization: Basic [REDACTED]"),
    (f"/cb?token={FAKE}&n=1", "/cb?token=[REDACTED]&n=1"),
    (f"password={FAKE}(def", "password=[REDACTED](def"),
    (f'API_KEY: str = "{FAKE}"', 'API_KEY: str = "[REDACTED]"'),
    (f'password: Optional[str] = "{FAKE}"', 'password: Optional[str] = "[REDACTED]"'),
    ("api_key=https://" + f"bob:{FAKE}@host/hook/{FAKE} n=1", "api_key=[REDACTED] n=1"),
    ("api_key=https://" + f"bob@example.com:a,{FAKE}@host/x", "api_key=[REDACTED]"),
    ("api_key=Abc9(https://" + f"bob:{FAKE}@host", "api_key=[REDACTED](https://bob:[REDACTED]@host"),
    (f"api_key=Abc9.ghp_{'a1B2' * 9}", "api_key=[REDACTED][REDACTED]"),
    ('{"password": 12345, "n": 1}', '{"password": "[REDACTED]", "n": 1}'),
    ('{\\"password\\": 12345}', '{\\"password\\": \\"[REDACTED]\\"}'),
    ('{"password": " two words", "n": 1}', '{"password": "[REDACTED]", "n": 1}'),
    ('{\\"password\\": \\" two words\\"}', '{\\"password\\": \\"[REDACTED]\\"}'),
    (f"can't log in as \"bob\": password=' {FAKE}'", "can't log in as \"bob\": password='[REDACTED]'"),
    (f'user="bob", password=" {FAKE}"', 'user="bob", password="[REDACTED]"'),
    ("Authorization: Bearer abcdefgh", "Authorization: Bearer [REDACTED]"),
    ("Proxy-Authorization: Basic dXNlcg for host", "Proxy-Authorization: Basic [REDACTED] for host"),
])
def test_assignments_are_masked_on_request(text, expected):
    assert redact_outbound(text, assignments=True) == expected
    assert redact_outbound(expected, assignments=True) == expected


@pytest.mark.parametrize("text", [
    "tokens=1234", "max_tokens: 4096", "token_count=9", "token: 1234", "time_to_first_token=0.53s",
    "cost_per_token=1.5e-06", "token='Hello'", "password=", 'password=""', "password= user=x",
    "password:\n  user: x", "password = getpass()", "token = os.environ['X']", "api_key=self.api_key",
    "token = await get_token()", "def f(password: str = None)", "api_key=None", "api_key=your_api_key",
    "password=<your password>", "password=${PW}", "password='%s'", "secret=True", "if password == 'x'",
    '{"token": "beautiful", "logprob": -0.12345}', "cost_per_token: $0.0000015", "Unexpected token: identifier",
    "Missing secret: OPENAI_API_KEY", "Invalid token: must be set", "the 'password=' field is", "PWD=/home/me",
    "PWD=C:\\work", '{"token": "\u2581beautiful"}', '{"ask": ["Enter password: ", 5], "id": "x"}', 'print("token: ", tok, "x")',
    'headers = {"Authorization": f"Bearer {api_key}"}', "api_key=litellm.api_key", "password: SecretStr | None = None",
    "api_key: Final = load(name)", 'print("password: " + value + " ok")', '["say \\"hi\\", password: " , 5, "x"]',
    'password="  "', "Authorization: denied", "Missing authorization: Bearer token needed",
])
def test_assignments_keep_usage_data_placeholders_and_code(text):
    assert redact_outbound(text, assignments=True) == text


def test_redaction_time_grows_linearly():
    import time

    def seconds(unit, size):
        text = (unit * (size // len(unit) + 1))[:size]
        start = time.perf_counter()
        redact_outbound(text, assignments=True)
        return time.perf_counter() - start

    for unit in ("password", "password= ", 'password="\\', "token: ", "eyJaaaaaaaaa.", "://a:b", "://a:b@", "://a:[REDACTED]@", "@db,me@example.com", "'://a'b:c'@", "a", " ",
                 'password=" b"', '\\"', "password=' b"):
        assert seconds(unit, 400_000) < 40 * seconds(unit, 40_000) + 0.2, unit


@pytest.mark.parametrize("start", ["tvly-", "tvly-dev-", "xai-", "gsk_", "hf_"])
def test_the_keys_of_more_services_are_masked(start):
    assert redact_outbound(f"the key {start}{'a1B2' * 8} is wrong") == "the key [REDACTED] is wrong"
    assert redact_outbound(f"{start}token and {start}model-name") == f"{start}token and {start}model-name"


def test_every_credential_shape_has_its_start_listed():
    import re

    from praisonaiagents import secrets

    samples = [
        "sk-ab**cd", "sk-" + "a1" * 10, "AKIA" + "A1" * 8, "ghp_" + "a1" * 10, "github_pat_" + "a1" * 12,
        "AIza" + "a" * 35, "xoxb-" + "1" * 12, "tvly-dev-" + "a1" * 10, "Bearer " + "a1" * 10, "eyJ" + "a" * 9 + ".b." + "c" * 9,
        "-----BEGIN PRIVATE KEY-----\nx\n-----END PRIVATE KEY-----",
    ]
    assert len(samples) == len(secrets._CREDENTIAL_SHAPE_PATTERNS)
    for pattern, sample in zip(secrets._CREDENTIAL_SHAPE_PATTERNS, samples):
        assert re.match(pattern, sample), pattern
        assert re.match(secrets._CREDENTIAL_START_PATTERN, sample), pattern


def test_assignments_are_found_as_by_a_search_of_the_whole_text():
    import random
    import re

    from praisonaiagents import secrets

    rng = random.Random(7)
    words = ["password", "PassPhrase", "passcode", "pwd", "secret", "token", "Authorization", "private-key",
             "encryption key", "master_key", "\u017fecret", "to\u212aen", "=", ":", ": ", " := ", '": "', "\\\": \\\"", "='",
             ": str = '", "s", "_", " ", "\n", ",", "'", "Bearer ", FAKE, "a.b", "(", ")", "[REDACTED]", "@", "\u00e9"]
    for _ in range(5000):
        text = "".join(rng.choice(words) for _ in range(rng.randrange(2, 14)))
        assert secrets._mask_assignments(text) == re.sub(
            secrets._ASSIGNMENT_PATTERN, secrets._mask_assignment, text), text
