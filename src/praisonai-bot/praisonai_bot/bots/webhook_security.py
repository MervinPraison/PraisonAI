"""Shared webhook verification helpers for bot integrations.

Provides a single, fail-closed contract for inbound webhook authenticity so
adapters stop re-implementing HMAC comparison with divergent failure modes.

Public API:
  - webhooks_require_verification() -> bool
  - verify_hmac(secret, body, signature, *, digest="sha256", prefix=None) -> bool
  - HmacWebhookVerifier — a reusable WebhookVerifierProtocol implementation
  - enforce_webhook_verification(...) — central, fail-closed gate for ingress
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
from typing import Iterable, Mapping, Optional, Protocol, Union, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class _WebhookVerifier(Protocol):
    """Structural type mirroring ``praisonaiagents.bots.WebhookVerifierProtocol``.

    Declared locally to keep this wrapper module dependency-light while still
    giving static type checkers a precise signature for the ``verifier``
    argument of :func:`enforce_webhook_verification`.
    """

    def verify(self, *, headers: Mapping[str, str], raw_body: bytes) -> bool: ...


__all__ = [
    "HmacWebhookVerifier",
    "enforce_webhook_verification",
    "verify_hmac",
    "webhook_bind_host",
    "webhooks_require_verification",
]

# An unset ``${VAR}`` left in a config value is not a secret: its text is public.
_PLACEHOLDER = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")


def configured_secret(secret: Union[str, bytes, None]) -> Optional[Union[str, bytes]]:
    """Return ``secret``, or None when it is empty or an unresolved ``${VAR}``."""
    if not secret:
        return None
    text = secret.decode("utf-8", "ignore") if isinstance(secret, bytes) else str(secret)
    return None if _PLACEHOLDER.search(text) else secret


def webhook_bind_host(secret: Union[str, bytes, None], *, server: str, hint: str) -> str:
    """Bind host for a webhook receiver, checked by the shared bind guard.

    ``PRAISONAI_WEBHOOK_HOST`` picks the host (default all interfaces, since the
    platform must reach it); the signing secret is the token, so a keyless
    receiver binds only to loopback (e.g. behind a tunnel).
    """
    from praisonaiagents.agent.launch_security import require_bind_token

    host = os.environ.get("PRAISONAI_WEBHOOK_HOST") or "0.0.0.0"  # noqa: S104
    require_bind_token(
        host, configured_secret(secret), server=server,
        hint=f"{hint}, or set PRAISONAI_WEBHOOK_HOST=127.0.0.1",
    )
    return host


def webhooks_require_verification() -> bool:
    """Return True unless explicit dev override disables signature checks."""
    return os.environ.get("PRAISONAI_INSECURE_WEBHOOKS", "").lower() not in (
        "true",
        "1",
        "yes",
    )


def verify_hmac(
    secret: Union[str, bytes],
    body: Union[str, bytes],
    signature: Optional[str],
    *,
    digest: str = "sha256",
    prefix: Optional[str] = None,
) -> bool:
    """Constant-time HMAC verification of a webhook body against a signature.

    Args:
        secret: Shared signing secret.
        body: Raw request body bytes (or str, encoded as utf-8).
        signature: Signature header value provided by the platform.
        digest: Hash algorithm name (e.g. "sha256", "sha1").
        prefix: Optional signature prefix. When provided, the comparison is
            performed against the fully-prefixed computed value (e.g.
            ``"sha256=<hex>"``), so callers must pass the raw, prefixed header
            value unchanged. When omitted, any ``algo=`` style prefix on the
            provided signature is auto-stripped before comparison.

    Returns:
        True only if a non-empty signature matches the computed HMAC using a
        constant-time comparison. Fail-closed: a missing secret/signature or an
        unknown ``digest`` algorithm returns False (never raises).
    """
    if (
        not isinstance(signature, str)
        or not signature
        or not signature.isascii()
        or not configured_secret(secret)
    ):
        return False

    secret_bytes = secret.encode() if isinstance(secret, str) else secret
    body_bytes = body.encode() if isinstance(body, str) else body

    try:
        digestmod = getattr(hashlib, digest)
    except AttributeError:
        digestmod = lambda d=b"": hashlib.new(digest, d)  # noqa: E731

    # Fail-closed on an unknown/invalid algorithm rather than letting
    # hmac.new() raise ValueError up the call stack (would surface as HTTP 500).
    try:
        computed = hmac.new(secret_bytes, body_bytes, digestmod).hexdigest()
    except (ValueError, TypeError):
        return False

    provided = signature
    if prefix:
        expected = f"{prefix}{computed}"
        return hmac.compare_digest(
            expected.encode("utf-8"),
            provided.encode("ascii"),
        )

    # Tolerate an "algo=" style prefix on the provided signature.
    if "=" in provided and provided.split("=", 1)[0].isalnum():
        provided = provided.split("=", 1)[1]

    return hmac.compare_digest(
        computed.encode("utf-8"),
        provided.encode("ascii"),
    )


def _first_header(headers: Mapping[str, str], names: Iterable[str]) -> Optional[str]:
    """Case-insensitive lookup of the first present header among ``names``."""
    lowered = {k.lower(): v for k, v in headers.items()}
    for name in names:
        value = lowered.get(name.lower())
        if value:
            return value
    return None


class HmacWebhookVerifier:
    """Reusable :class:`WebhookVerifierProtocol` backed by :func:`verify_hmac`.

    Adapters can construct this with their secret and the header name(s) that
    carry the signature instead of re-implementing crypto.

    Example::

        verifier = HmacWebhookVerifier(
            secret=app_secret,
            signature_headers=["X-Hub-Signature-256"],
            prefix="sha256=",
        )
        if verifier.verify(headers=request.headers, raw_body=body):
            ...
    """

    def __init__(
        self,
        secret: Union[str, bytes],
        *,
        signature_headers: Iterable[str],
        digest: str = "sha256",
        prefix: Optional[str] = None,
    ) -> None:
        self._secret = secret
        self._signature_headers = list(signature_headers)
        self._digest = digest
        self._prefix = prefix

    def verify(self, *, headers: Mapping[str, str], raw_body: bytes) -> bool:
        signature = _first_header(headers, self._signature_headers)
        return verify_hmac(
            self._secret,
            raw_body,
            signature,
            digest=self._digest,
            prefix=self._prefix,
        )


def enforce_webhook_verification(
    *,
    accepts_webhooks: bool,
    verifier: Optional[_WebhookVerifier],
    headers: Mapping[str, str],
    raw_body: bytes,
    platform: str = "",
) -> bool:
    """Central, fail-closed gate for inbound webhooks.

    Returns True if the request may proceed, False if it must be rejected
    (typically with HTTP 401). Verification is required when the adapter
    declares it accepts webhooks, unless ``PRAISONAI_INSECURE_WEBHOOKS`` is
    explicitly set for local development.

    Args:
        accepts_webhooks: Whether this channel is webhook-based.
        verifier: An object exposing ``verify(*, headers, raw_body)`` or None.
        headers: Inbound request headers.
        raw_body: Raw request body bytes.
        platform: Platform name, for logging only.
    """
    if not accepts_webhooks:
        return True

    if not webhooks_require_verification():
        logger.warning(
            "PRAISONAI_INSECURE_WEBHOOKS set: skipping webhook verification for %s",
            platform or "unknown",
        )
        return True

    if verifier is None:
        logger.warning(
            "Webhook rejected for %s: no verifier configured (fail-closed)",
            platform or "unknown",
        )
        return False

    try:
        return bool(verifier.verify(headers=headers, raw_body=raw_body))
    except Exception as exc:  # noqa: BLE001  # pragma: no cover - intentional fail-closed
        logger.warning("Webhook verification error for %s: %s", platform or "unknown", exc)
        return False
