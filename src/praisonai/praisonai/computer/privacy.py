"""Privacy guard, secret scrubbing, A11y redaction, and secure-rect masking.

All pattern scans are strictly linear-time and bounded by ``max_scan_bytes``
(64 KiB default) to prevent ReDoS and secret leakage beyond scan bounds.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Callable, Iterable, List, Mapping, Optional, Sequence, Tuple

from praisonaiagents.computer.protocols import (
    DEFAULT_UNTRUSTED_A11Y_HEADER,
    NORM_SCALE,
    A11yNode,
    A11yTree,
    NormRect,
)

logger = logging.getLogger(__name__)

PRIVACY_UNTRUSTED_HEADER: str = DEFAULT_UNTRUSTED_A11Y_HEADER
REDACTED_PLACEHOLDER: str = "[REDACTED]"
REDACTED_PEM_PLACEHOLDER: str = "[REDACTED_PEM_KEY]"

SENSITIVE_APP_NAMES: frozenset[str] = frozenset(
    {
        "1password",
        "bitwarden",
        "keepassxc",
        "keepass",
        "keychain access",
        "passwords",
        "dashlane",
        "lastpass",
        "nordpass",
        "proton pass",
        "authy",
        "authenticator",
        "securityagent",
        "coreautha",
    }
)

SENSITIVE_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "com.apple.keychainaccess",
        "com.apple.passwords",
        "com.apple.securityagent",
        "com.apple.localauthentication.uiagent",
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "org.keepassxc.keepassxc",
        "com.dashlane.dashlanephonefinal",
        "com.lastpass.lastpassmacdesktop",
    }
)

SENSITIVE_TITLE_PATTERNS: Tuple[str, ...] = (
    ".env",
    "incognito",
    "inprivate",
    "private browsing",
    "private window",
    "1password",
    "bitwarden",
    "keepassxc",
    "keychain access",
)

_SECURE_ROLES: frozenset[str] = frozenset(
    {
        "axsecuretextfield",
        "password",
        "passwordfield",
        "password_text",
        "securetextfield",
    }
)

# Linear-time regexes (no nested quantifiers / catastrophic backtracking).
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"
)
_KNOWN_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])("
    r"sk-[A-Za-z0-9_-]{10,}|"
    r"ghp_[A-Za-z0-9]{10,}|"
    r"gho_[A-Za-z0-9]{10,}|"
    r"ghu_[A-Za-z0-9]{10,}|"
    r"ghs_[A-Za-z0-9]{10,}|"
    r"github_pat_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_-]{20,}|"
    r"npm_[A-Za-z0-9]{20,}|"
    r"xoxb-[A-Za-z0-9-]{8,}|"
    r"xoxp-[A-Za-z0-9-]{8,}|"
    r"AIza[0-9A-Za-z_-]{20,}|"
    r"vck_[A-Za-z0-9_-]{10,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"ASIA[0-9A-Z]{16}"
    r")(?![A-Za-z0-9_])"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)(Authorization\s*:\s*(?:Bearer|Basic|Token|Digest)\s+)([^\s,;\"']+)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(\b[A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|PRIVATE_KEY)\s*[:=]\s*)"
    # Quoted value: escapes are pairs; the second form is a value whose closing
    # quote follows a backslash (``'C:\dir\'``). Each has one way to match a
    # character, so any value is read in linear time.
    r"(?:(?P<quote>['\"])(?:(?:\\.|(?!(?P=quote))[^\r\n\\])*|(?:(?!(?P=quote))[^\r\n]|(?<=\\)(?:\r|(?P=quote)))*)(?P=quote)"
    r"|(?P<unclosed>['\"]?)[^\s'\",;]+)"
)
CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_CARD_CANDIDATE_RE = CARD_CANDIDATE_RE

_AUTHORITY_STOP_CHARS = frozenset("/?# \t\r\n\"'<>)]}")
_URL_STOP_CHARS = frozenset(" \t\r\n\"'<>)]},;")
_ENV_SECRET_KEY_TOKENS: Tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASS",
    "PWD",
    "AUTH",
    "CRED",
    "COOKIE",
    "SESSION",
    "PRIVATE",
    "DSN",
    "WEBHOOK",
    "BEARER",
    "SIGNING",
    "CERT",
    "SALT",
)
_SUPPORT_ID_PREFIXES: Tuple[str, ...] = ("req_", "cf-ray")
_PIXEL_FORMAT_CHANNELS = {
    "rgb": (3, 0, 1, 2),
    "bgr": (3, 2, 1, 0),
    "rgba": (4, 0, 1, 2),
    "bgra": (4, 2, 1, 0),
    "l": (1, 0, 0, 0),
    "gray": (1, 0, 0, 0),
    "grey": (1, 0, 0, 0),
}


def luhn_valid(digits: str) -> bool:
    """Return True if ``digits`` contains a Luhn-valid 13-19 digit card number."""
    cleaned = "".join(ch for ch in digits if ch.isdigit())
    if not (13 <= len(cleaned) <= 19):
        return False
    if cleaned.count("0") == len(cleaned):
        return False
    total = 0
    parity = len(cleaned) % 2
    for i, ch in enumerate(cleaned):
        d = ord(ch) - 48
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _scrub_url_credentials(text: str) -> str:
    """Linear-time URL userinfo scrubber using ``find('://')`` + ``rfind('@')``."""
    out: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find("://", pos)
        if idx == -1:
            out.append(text[pos:])
            break
        auth_start = idx + 3
        auth_end = auth_start
        while auth_end < n and text[auth_end] not in _AUTHORITY_STOP_CHARS:
            auth_end += 1
        at_idx = text.rfind("@", auth_start, auth_end)
        if at_idx != -1:
            out.append(text[pos:auth_start])
            out.append(REDACTED_PLACEHOLDER)
            out.append("@")
            pos = at_idx + 1
        else:
            out.append(text[pos:auth_end])
            pos = auth_end
    return "".join(out)


def contains_luhn_card(text: str) -> bool:
    """Return True if ``text`` contains at least one Luhn-valid payment card number."""
    if not text:
        return False
    for match in CARD_CANDIDATE_RE.finditer(text):
        if luhn_valid(match.group(0)):
            return True
    return False


def _scrub_pem_private_keys(text: str) -> str:
    """Linear-time redaction of PEM private key blocks."""
    begin_marker = "-----BEGIN "
    end_marker = "-----END "
    tail = "PRIVATE KEY-----"
    if begin_marker not in text:
        return text
    out: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        start = text.find(begin_marker, pos)
        if start == -1:
            out.append(text[pos:])
            break
        hdr_end = text.find("-----", start + len(begin_marker))
        if hdr_end == -1:
            out.append(text[pos:])
            break
        hdr_close = hdr_end + 5
        header = text[start:hdr_close]
        if not header.endswith(tail) or "\n" in header or "\r" in header:
            out.append(text[pos : start + len(begin_marker)])
            pos = start + len(begin_marker)
            continue
        search = hdr_close
        end_close = -1
        while search < n:
            e_idx = text.find(end_marker, search)
            if e_idx == -1:
                break
            e_hdr_end = text.find("-----", e_idx + len(end_marker))
            if e_hdr_end == -1:
                break
            e_hdr_close = e_hdr_end + 5
            e_header = text[e_idx:e_hdr_close]
            if e_header.endswith(tail) and "\n" not in e_header and "\r" not in e_header:
                end_close = e_hdr_close
                break
            search = e_idx + len(end_marker)
        out.append(text[pos:start])
        out.append(REDACTED_PEM_PLACEHOLDER)
        if end_close != -1:
            pos = end_close
        else:
            pos = n
            break
    return "".join(out)


def _scrub_card_numbers(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        if luhn_valid(raw):
            return REDACTED_PLACEHOLDER
        return raw

    return CARD_CANDIDATE_RE.sub(_replace, text)


def _replace_kv_secret(match: re.Match[str]) -> str:
    prefix = match.group(1)
    quote = match.group("quote")
    if quote is not None:
        return f"{prefix}{quote}{REDACTED_PLACEHOLDER}{quote}"
    unclosed = match.group("unclosed") or ""
    return f"{prefix}{unclosed}{REDACTED_PLACEHOLDER}"


def scrub_secrets(text: str, max_scan_bytes: int = 65536) -> str:
    """Scrub credentials, tokens, JWTs, headers, env secrets, PEM keys, and card numbers.

    Enforces a strict ``max_scan_bytes`` (64 KiB default) cap so untrusted
    screen text can never stall the scanner or leak unscanned tails.
    """
    if not text:
        return text

    truncated = False
    encoded = text.encode("utf-8", errors="ignore")
    if max_scan_bytes > 0 and len(encoded) > max_scan_bytes:
        text = encoded[:max_scan_bytes].decode("utf-8", errors="ignore")
        truncated = True

    result = _scrub_pem_private_keys(text)
    result = _scrub_url_credentials(result)
    result = _JWT_RE.sub(REDACTED_PLACEHOLDER, result)
    result = _AUTH_HEADER_RE.sub(rf"\1{REDACTED_PLACEHOLDER}", result)
    result = _KNOWN_TOKEN_RE.sub(REDACTED_PLACEHOLDER, result)
    result = _KV_SECRET_RE.sub(_replace_kv_secret, result)
    result = _scrub_card_numbers(result)

    if truncated:
        result = f"{result}[REDACTED:TRUNCATED]"
    return result


def _redact_node(node: A11yNode) -> A11yNode:
    is_secure = bool(node.secure) or (node.role.strip().lower() in _SECURE_ROLES)
    clean_name = scrub_secrets(node.name) if node.name else ""
    clean_value = "" if is_secure else (scrub_secrets(node.value) if node.value else "")
    clean_children = tuple(_redact_node(child) for child in node.children)
    return A11yNode(
        ref_id=node.ref_id,
        role=node.role,
        name=clean_name,
        value=clean_value,
        bounds=node.bounds,
        enabled=node.enabled,
        focused=node.focused,
        secure=is_secure,
        pid=node.pid,
        children=clean_children,
    )


def redact_a11y_tree(tree: A11yTree) -> A11yTree:
    """Strip secure field values, scrub secrets, and enforce untrusted header."""
    return A11yTree(
        nodes=tuple(_redact_node(n) for n in tree.nodes),
        app_name=scrub_secrets(tree.app_name) if tree.app_name else "",
        bundle_id=tree.bundle_id,
        pid=tree.pid,
        truncated=tree.truncated,
        untrusted_header=PRIVACY_UNTRUSTED_HEADER,
    )


def collect_secure_rects(tree: A11yTree) -> List[NormRect]:
    """Extract bounding rects of all ``secure=True`` nodes in an ``A11yTree``."""
    rects: List[NormRect] = []

    def _walk(nodes: Iterable[A11yNode]) -> None:
        for node in nodes:
            is_secure = bool(node.secure) or (
                node.role.strip().lower() in _SECURE_ROLES
            )
            if is_secure and node.bounds is not None:
                rects.append(node.bounds.clamped())
            if node.children:
                _walk(node.children)

    _walk(tree.nodes)
    return rects


class PrivacyGuard:
    """Capture-pause policy and fail-closed secure-field pixel masker."""

    def __init__(
        self,
        *,
        extra_sensitive_apps: Sequence[str] = (),
        extra_sensitive_bundles: Sequence[str] = (),
        extra_title_patterns: Sequence[str] = (),
    ) -> None:
        self._sensitive_apps = frozenset(
            {*SENSITIVE_APP_NAMES, *(a.strip().lower() for a in extra_sensitive_apps if a)}
        )
        self._sensitive_bundles = frozenset(
            {
                *SENSITIVE_BUNDLE_IDS,
                *(b.strip().lower() for b in extra_sensitive_bundles if b),
            }
        )
        self._title_patterns = tuple(
            {
                *SENSITIVE_TITLE_PATTERNS,
                *(p.strip().lower() for p in extra_title_patterns if p),
            }
        )

    def should_pause_capture(
        self,
        app_name: str = "",
        bundle_id: str = "",
        window_title: str = "",
        secure_input_active: bool = False,
    ) -> Tuple[bool, str]:
        """Return ``(True, reason)`` if screen capture must be paused."""
        if secure_input_active:
            return True, "secure_input_active"

        b_low = bundle_id.strip().lower()
        if b_low and b_low in self._sensitive_bundles:
            return True, f"sensitive_bundle:{bundle_id}"

        a_low = app_name.strip().lower()
        if a_low and (
            a_low in self._sensitive_apps
            or any(s in a_low for s in self._sensitive_apps)
        ):
            return True, f"sensitive_app:{app_name}"

        t_low = window_title.strip().lower()
        if t_low:
            for pattern in self._title_patterns:
                if pattern and pattern in t_low:
                    return True, f"sensitive_window_title:{pattern}"

        return False, ""

    def mask_secure_rects(
        self,
        raw_rgb: bytes | bytearray | memoryview,
        width: int,
        height: int,
        secure_rects: Sequence[NormRect],
        *,
        channels: int = 3,
        focus_unknown: bool = False,
    ) -> bytes:
        """Black out ``secure_rects`` pixels before encoding.

        Fails closed when ``focus_unknown=True`` by blacking out the entire
        frame so unverified password fields can never leak.
        """
        if width <= 0 or height <= 0 or channels not in (3, 4):
            raise ValueError("width/height must be positive and channels must be 3 or 4")
        expected = width * height * channels
        if len(raw_rgb) < expected:
            raise ValueError(
                f"raw_rgb buffer too short: got {len(raw_rgb)}, need {expected}"
            )

        if focus_unknown:
            logger.debug("PrivacyGuard failing closed: focus_unknown=True")
            if channels == 3:
                return bytes(expected)
            black = bytearray(expected)
            black[3::4] = b"\xff" * (width * height)
            return bytes(black)

        if not secure_rects:
            return bytes(raw_rgb[:expected])

        buf = bytearray(raw_rgb[:expected])
        stride = width * channels
        for rect in secure_rects:
            r = rect.clamped()
            if r.width <= 0 or r.height <= 0:
                continue
            x0 = max(0, min(width, int((r.x / NORM_SCALE) * width)))
            y0 = max(0, min(height, int((r.y / NORM_SCALE) * height)))
            x1 = max(x0, min(width, int(((r.x + r.width) / NORM_SCALE) * width + 0.999999)))
            y1 = max(y0, min(height, int(((r.y + r.height) / NORM_SCALE) * height + 0.999999)))
            span_px = x1 - x0
            if span_px <= 0 or y1 <= y0:
                continue
            if channels == 3:
                black_row = b"\x00" * (span_px * 3)
            else:
                black_row = b"\x00\x00\x00\xff" * span_px
            row_start = x0 * channels
            row_end = x1 * channels
            for row in range(y0, y1):
                base = row * stride
                buf[base + row_start : base + row_end] = black_row
        return bytes(buf)


def _strip_url_paths_and_queries(text: str) -> str:
    """Linear-time URL path/query/fragment stripper preserving ``scheme://host[:port]``."""
    out: List[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find("://", pos)
        if idx == -1:
            out.append(text[pos:])
            break
        auth_start = idx + 3
        auth_end = auth_start
        while auth_end < n and text[auth_end] not in _AUTHORITY_STOP_CHARS:
            auth_end += 1
        out.append(text[pos:auth_end])
        if auth_end < n and text[auth_end] in ("/", "?", "#"):
            url_end = auth_end
            while url_end < n and text[url_end] not in _URL_STOP_CHARS:
                url_end += 1
            pos = url_end
        else:
            pos = auth_end
    return "".join(out)


def _is_secret_env_key(key: str) -> bool:
    upper = key.strip().upper()
    if not upper:
        return False
    return any(tok in upper for tok in _ENV_SECRET_KEY_TOKENS)


def redact_error_text(
    text: str,
    *,
    env: Optional[Mapping[str, str]] = None,
    min_secret_len: int = 8,
    max_scan_bytes: int = 65536,
) -> str:
    """Sanitize error messages before logging or surfacing to users/LLMs.

    - Scrubs known tokens, JWTs, credentials, headers, PEM keys, and card numbers.
    - Strips URL paths, queries, and fragments (preserving scheme + host[:port]).
    - Scrubs live ``os.environ`` secret values of length ``>= min_secret_len``
      while preserving diagnostic support IDs (such as ``req_*`` and ``cf-ray``).
    """
    if not text:
        return text

    result = scrub_secrets(text, max_scan_bytes=max_scan_bytes)
    result = _strip_url_paths_and_queries(result)

    source_env = os.environ if env is None else env
    min_len = max(1, int(min_secret_len))
    secret_values: List[str] = []
    for key, val in source_env.items():
        if not val or len(val) < min_len:
            continue
        if not _is_secret_env_key(key):
            continue
        low_val = val.strip().lower()
        if any(low_val.startswith(pref) for pref in _SUPPORT_ID_PREFIXES):
            continue
        secret_values.append(val)

    for val in sorted(set(secret_values), key=len, reverse=True):
        if val in result:
            result = result.replace(val, REDACTED_PLACEHOLDER)

    return result


@dataclass(frozen=True)
class FrameGuardVerdict:
    """Fail-closed verification outcome from :class:`FrameGuard`."""

    allowed: bool
    reason: str = ""
    outside_lit_ratio: float = 0.0
    held_s: float = 0.0
    lit_outside_pixels: int = 0
    total_outside_pixels: int = 0


class FrameGuard:
    """Fail-closed frame verifier preventing out-of-scope window leakage.

    When ``app_scope`` is active, checks that pixels outside ``allowed_rects``
    remain dark (``lit_outside_ratio <= max_outside_lit_ratio``). Tracks how
    long frames have been held back up to ``max_held_s``.
    """

    def __init__(
        self,
        max_outside_lit_ratio: float = 0.005,
        max_held_s: float = 2.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_outside_lit_ratio < 0.0 or max_outside_lit_ratio > 1.0:
            raise ValueError(
                f"max_outside_lit_ratio must be in [0.0, 1.0], got {max_outside_lit_ratio!r}"
            )
        if max_held_s < 0.0:
            raise ValueError(f"max_held_s must be non-negative, got {max_held_s!r}")
        self.max_outside_lit_ratio = float(max_outside_lit_ratio)
        self.max_held_s = float(max_held_s)
        self._clock = clock
        self._held_since: Optional[float] = None

    def reset(self) -> None:
        """Clear any active hold timer."""
        self._held_since = None

    def lit_outside_rects(
        self,
        raw_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        allowed_rects: Sequence[NormRect],
        *,
        pixel_format: str = "rgb",
        lit_threshold: int = 8,
    ) -> Tuple[int, int, float]:
        """Count lit pixels outside ``allowed_rects``.

        Returns ``(lit_outside_pixels, total_outside_pixels, outside_lit_ratio)``.
        """
        fmt = (pixel_format or "rgb").strip().lower()
        if fmt not in _PIXEL_FORMAT_CHANNELS:
            raise ValueError(f"Unsupported pixel_format: {pixel_format!r}")
        w = int(width)
        h = int(height)
        if w <= 0 or h <= 0:
            raise ValueError(f"width and height must be positive, got ({w}, {h})")
        channels, r_off, g_off, b_off = _PIXEL_FORMAT_CHANNELS[fmt]
        stride = w * channels
        expected = stride * h
        mv = memoryview(raw_bytes)
        if len(mv) < expected:
            raise ValueError(
                f"raw_bytes too short for {w}x{h} {fmt}: got {len(mv)}, need {expected}"
            )

        allowed_mask = bytearray(w * h)
        for rect in allowed_rects:
            r = rect.clamped()
            if r.width <= 0.0 or r.height <= 0.0:
                continue
            x0 = max(0, min(w, int((r.x / NORM_SCALE) * w)))
            y0 = max(0, min(h, int((r.y / NORM_SCALE) * h)))
            x1 = max(x0, min(w, int(((r.x + r.width) / NORM_SCALE) * w + 0.999999)))
            y1 = max(y0, min(h, int(((r.y + r.height) / NORM_SCALE) * h + 0.999999)))
            span = x1 - x0
            if span <= 0 or y1 <= y0:
                continue
            ones = b"\x01" * span
            for row in range(y0, y1):
                row_off = row * w
                allowed_mask[row_off + x0 : row_off + x1] = ones

        thresh = int(lit_threshold)
        lit_outside = 0
        total_outside = 0
        if channels == 1:
            for idx in range(w * h):
                if allowed_mask[idx]:
                    continue
                total_outside += 1
                if mv[idx] > thresh:
                    lit_outside += 1
        else:
            for y in range(h):
                m_base = y * w
                p_base = y * stride
                for x in range(w):
                    if allowed_mask[m_base + x]:
                        continue
                    total_outside += 1
                    p = p_base + x * channels
                    if (
                        mv[p + r_off] > thresh
                        or mv[p + g_off] > thresh
                        or mv[p + b_off] > thresh
                    ):
                        lit_outside += 1

        ratio = (lit_outside / float(total_outside)) if total_outside > 0 else 0.0
        return lit_outside, total_outside, ratio

    def verify_app_scoped_frame(
        self,
        raw_bytes: bytes | bytearray | memoryview,
        width: int,
        height: int,
        allowed_rects: Sequence[NormRect],
        *,
        app_scope: Optional[Sequence[str]] = None,
        pixel_format: str = "rgb",
        lit_threshold: int = 8,
        now: Optional[float] = None,
    ) -> FrameGuardVerdict:
        """Fail-closed check ensuring no unmasked content leaks outside ``app_scope``."""
        if not app_scope:
            self._held_since = None
            return FrameGuardVerdict(allowed=True, reason="unscoped")

        ts = float(self._clock() if now is None else now)

        if not allowed_rects:
            if self._held_since is None:
                self._held_since = ts
            held_s = max(0.0, ts - self._held_since)
            reason = (
                "app_scope_hold_exceeded"
                if held_s >= self.max_held_s
                else "no_allowed_rects"
            )
            return FrameGuardVerdict(
                allowed=False,
                reason=reason,
                outside_lit_ratio=1.0,
                held_s=held_s,
            )

        lit_outside, total_outside, ratio = self.lit_outside_rects(
            raw_bytes,
            width,
            height,
            allowed_rects,
            pixel_format=pixel_format,
            lit_threshold=lit_threshold,
        )
        if ratio > self.max_outside_lit_ratio:
            if self._held_since is None:
                self._held_since = ts
            held_s = max(0.0, ts - self._held_since)
            reason = (
                "app_scope_hold_exceeded"
                if held_s >= self.max_held_s
                else "lit_outside_app_scope"
            )
            logger.debug(
                "FrameGuard blocked frame: ratio=%.4f (> %.4f), held_s=%.2f",
                ratio,
                self.max_outside_lit_ratio,
                held_s,
            )
            return FrameGuardVerdict(
                allowed=False,
                reason=reason,
                outside_lit_ratio=ratio,
                held_s=held_s,
                lit_outside_pixels=lit_outside,
                total_outside_pixels=total_outside,
            )

        self._held_since = None
        return FrameGuardVerdict(
            allowed=True,
            reason="verified",
            outside_lit_ratio=ratio,
            held_s=0.0,
            lit_outside_pixels=lit_outside,
            total_outside_pixels=total_outside,
        )


__all__ = [
    "PRIVACY_UNTRUSTED_HEADER",
    "REDACTED_PLACEHOLDER",
    "REDACTED_PEM_PLACEHOLDER",
    "CARD_CANDIDATE_RE",
    "SENSITIVE_APP_NAMES",
    "SENSITIVE_BUNDLE_IDS",
    "SENSITIVE_TITLE_PATTERNS",
    "luhn_valid",
    "contains_luhn_card",
    "scrub_secrets",
    "redact_error_text",
    "redact_a11y_tree",
    "collect_secure_rects",
    "PrivacyGuard",
    "FrameGuardVerdict",
    "FrameGuard",
]
