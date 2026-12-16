"""Unit tests for privacy scrubbing, A11y redaction, and secure-rect masking."""

from __future__ import annotations

import time

from praisonaiagents.computer.protocols import A11yNode, A11yTree, NormRect
from praisonai.computer.privacy import (
    PRIVACY_UNTRUSTED_HEADER,
    REDACTED_PLACEHOLDER,
    PrivacyGuard,
    collect_secure_rects,
    luhn_valid,
    redact_a11y_tree,
    scrub_secrets,
)


def test_luhn_valid_accepts_valid_cards_and_rejects_invalid():
    assert luhn_valid("4111-1111-1111-1111") is True
    assert luhn_valid("4242 4242 4242 4242") is True
    assert luhn_valid("4111111111111112") is False
    assert luhn_valid("0000000000000000") is False
    assert luhn_valid("123456") is False


def test_scrub_secrets_covers_tokens_urls_jwts_headers_env_and_cards():
    sample = (
        "url=https://alice:supersecret@db.internal:5432/prod "
        "openai=sk-proj1234567890abcdef "
        "gh=ghp_1234567890abcdef1234 "
        "gho=gho_abcdef1234567890abcd "
        "slack=xoxb-123456-789012-abcdef "
        "slack2=xoxp-999999-888888-ghijkl "
        "gcp=AIzaSyA1234567890abcdefghijk "
        "vercel=vck_1234567890abcdef "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3OCJ9.signaturepart123456 "
        "Authorization: Bearer tok_secret_xyz123 "
        "STRIPE_API_KEY=live_999999999 "
        "MY_SECRET=topsecretval "
        "card=4111-1111-1111-1111 "
        "noncard=4111-1111-1111-1112"
    )
    scrubbed = scrub_secrets(sample)

    for leaked in (
        "alice:supersecret",
        "sk-proj1234567890abcdef",
        "ghp_1234567890abcdef1234",
        "gho_abcdef1234567890abcd",
        "xoxb-123456-789012-abcdef",
        "xoxp-999999-888888-ghijkl",
        "AIzaSyA1234567890abcdefghijk",
        "vck_1234567890abcdef",
        "signaturepart123456",
        "tok_secret_xyz123",
        "live_999999999",
        "topsecretval",
        "4111-1111-1111-1111",
    ):
        assert leaked not in scrubbed

    assert "https://[REDACTED]@db.internal:5432/prod" in scrubbed
    # Non-Luhn 16-digit ID should not be falsely redacted
    assert "4111-1111-1111-1112" in scrubbed


def test_scrub_secrets_redacts_quoted_values_with_spaces_and_escapes():
    sample = (
        'PASSWORD="alpha beta" '
        "API_KEY='foo bar baz' "
        r'SECRET="a \"quoted\" b" '
        "TOKEN=plain_token_123 "
        'PASSWD="unclosed_tail'
    )
    scrubbed = scrub_secrets(sample)

    for leaked in (
        "alpha",
        "beta",
        "foo",
        "bar",
        "baz",
        "quoted",
        "plain_token_123",
        "unclosed_tail",
    ):
        assert leaked not in scrubbed

    assert f'PASSWORD="{REDACTED_PLACEHOLDER}"' in scrubbed
    assert f"API_KEY='{REDACTED_PLACEHOLDER}'" in scrubbed
    assert f'SECRET="{REDACTED_PLACEHOLDER}"' in scrubbed
    assert f"TOKEN={REDACTED_PLACEHOLDER}" in scrubbed
    assert f'PASSWD="{REDACTED_PLACEHOLDER}' in scrubbed


def test_scrub_secrets_linear_url_path_and_64k_cap():
    # Adversarial input with many '://' and '@' characters must run linearly
    adversarial = ("http://" + "a" * 500 + " ") * 80
    t0 = time.monotonic()
    out = scrub_secrets(adversarial, max_scan_bytes=65536)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.5
    assert "http://" in out

    # Cap at 64 KiB prevents unscanned tail secrets from leaking
    huge = ("x" * 70000) + " sk-shouldneverleak123456"
    capped = scrub_secrets(huge, max_scan_bytes=65536)
    assert "sk-shouldneverleak123456" not in capped
    assert capped.endswith("[REDACTED:TRUNCATED]")


def test_redact_a11y_tree_strips_secure_values_and_sets_header():
    tree = A11yTree(
        nodes=(
            A11yNode(
                ref_id="n1",
                role="AXSecureTextField",
                name="Master Password",
                value="my-secret-pass",
                bounds=NormRect(100.0, 200.0, 300.0, 50.0),
                secure=True,
            ),
            A11yNode(
                ref_id="n2",
                role="AXTextField",
                name="Token sk-1234567890abcdef",
                value="https://bob:pw@example.com/app",
                children=(
                    A11yNode(
                        ref_id="n3",
                        role="password",
                        name="PIN",
                        value="9876",
                        bounds=NormRect(100.0, 300.0, 100.0, 40.0),
                        secure=False,
                    ),
                ),
            ),
        ),
        app_name="Notes",
        untrusted_header="",
    )
    redacted = redact_a11y_tree(tree)
    assert redacted.untrusted_header == PRIVACY_UNTRUSTED_HEADER
    assert redacted.nodes[0].value == ""
    assert redacted.nodes[0].secure is True
    assert "sk-1234567890abcdef" not in redacted.nodes[1].name
    assert REDACTED_PLACEHOLDER in redacted.nodes[1].value
    assert redacted.nodes[1].children[0].value == ""
    assert redacted.nodes[1].children[0].secure is True

    rects = collect_secure_rects(redacted)
    assert len(rects) == 2


def test_privacy_guard_pause_and_mask_secure_rects_fail_closed():
    guard = PrivacyGuard()
    assert guard.should_pause_capture(app_name="1Password")[0] is True
    assert guard.should_pause_capture(bundle_id="com.apple.keychainaccess")[0] is True
    assert guard.should_pause_capture(window_title="prod.env - VS Code")[0] is True
    assert guard.should_pause_capture(window_title="New Tab - Incognito")[0] is True
    assert guard.should_pause_capture(secure_input_active=True)[0] is True
    assert guard.should_pause_capture(app_name="Notes", window_title="Meeting")[0] is False

    # 10x10 white RGB buffer
    white = bytes([255, 255, 255] * 100)
    # Fail-closed when focus_unknown=True -> entire frame blacked out
    closed = guard.mask_secure_rects(white, 10, 10, (), focus_unknown=True)
    assert closed == bytes(300)

    # Mask top-left 50% x 50% (pixels [0..5) x [0..5))
    masked = guard.mask_secure_rects(
        white, 10, 10, (NormRect(0.0, 0.0, 500.0, 500.0),)
    )
    # Pixel (2, 2) must be black; pixel (8, 8) must remain white
    p_inside = (2 * 10 + 2) * 3
    p_outside = (8 * 10 + 8) * 3
    assert masked[p_inside : p_inside + 3] == b"\x00\x00\x00"
    assert masked[p_outside : p_outside + 3] == b"\xff\xff\xff"
