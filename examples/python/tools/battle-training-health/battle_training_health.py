"""Read-only battle.training health tools for PraisonAI agents.

Disclosure: submitted as part of a paid promotion campaign for
battle.training via promotedby.ai. All endpoints used here are public
and read-only; no account key is required or accepted.

Three tools:
- bot_context(name): public bot profile summary (rating/score/W-L-D/health)
- preflight_controller(source): offline static checks before uploading
- replay_health(records): summarize local-test / replay JSON records
"""
from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
from typing import Any

API = "https://api.battle.training"
MAX_SOURCE_BYTES = 256 * 1024
MAX_RESPONSE_BYTES = 1024 * 1024
_FORBIDDEN = ("fetch(", "XMLHttpRequest", "eval(", "Function(", "require(", "import(")
_MISSING = object()


def _validate_redirect_url(newurl: str) -> None:
    """Per-hop redirect check: https only, exact host, no tricks.

    Rejects scheme downgrade, cross-host, userinfo
    (https://api.battle.training@evil.example/), non-default ports,
    trailing-dot hosts, and non-http(s) schemes. urllib calls the
    handler for every hop, so multi-hop chains are checked each time.
    """
    parts = urllib.parse.urlparse(newurl)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https":
        raise ValueError(f"refusing non-https redirect to {newurl!r}")
    if parts.username or parts.password:
        raise ValueError("refusing redirect with userinfo")
    if host != "api.battle.training" or host.endswith("."):
        raise ValueError(f"refusing cross-host redirect to {newurl!r}")
    try:
        port = parts.port
    except ValueError:
        raise ValueError(f"refusing redirect with invalid port: {newurl!r}") from None
    if port not in (None, 443):
        raise ValueError(f"refusing redirect to non-default port {port}")


class _SameHostRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects only within https://api.battle.training."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_redirect_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_SameHostRedirect)


def _get_json(path: str, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(
        f"{API}{path}",
        headers={"Accept": "application/json", "Accept-Encoding": "identity"},
    )
    with _OPENER.open(req, timeout=timeout) as resp:
        body = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        raise ValueError(f"response exceeds {MAX_RESPONSE_BYTES} byte cap")
    return json.loads(body.decode("utf-8"))


def bot_context(name: str) -> dict[str, Any]:
    """Return a compact, read-only summary of a public bot profile."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name):
        raise ValueError("invalid bot name")
    data = _get_json(f"/api/bots/{name}")
    versions = data.get("versions") or []
    active = next((v for v in versions if v.get("active")), versions[0] if versions else {})
    health = active.get("health") or {}
    return {
        "name": data.get("name"),
        "theater": data.get("theater"),
        "active_label": active.get("label"),
        "rating": active.get("rating"),
        "score": active.get("score"),
        "rd": active.get("rd"),
        "games": active.get("games"),
        "wins": active.get("wins"),
        "losses": active.get("losses"),
        "draws": active.get("draws"),
        "timeouts": health.get("timeouts"),
        "exceptions": health.get("exceptions"),
        "idle_ticks": health.get("idle_ticks"),
        "url": f"https://battle.training/bots/{name}",
    }


def _strip_js_comments(source: str) -> str:
    """Blank out // and /* */ comments, leaving strings untouched.

    Keeps newlines so positions stay roughly aligned. A hook or a
    forbidden token mentioned only in a comment must neither satisfy
    a required-hook check nor fail the forbidden-token check.
    """
    out: list[str] = []
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch in ("'", '"', "`"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                out.append(source[i])
                if source[i] == "\\" and i + 1 < n:
                    out.append(source[i + 1])
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                i += 1
        elif ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.extend("  ")
            i += 2
            while i < n and source[i:i + 2] != "*/":
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i < n:
                out.extend("  ")
                i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


# A hook assigned a literal (draft: 42, tick: "x", hello: {}) is present
# but not callable; a function, arrow, or bare identifier reference is.
_NON_FUNCTION = r"""(?:null|undefined|true|false|-?\d|['"`]|\[|\{)"""


def preflight_controller(source: str) -> dict[str, Any]:
    """Offline static checks for a controller before upload. No execution."""
    if not isinstance(source, str):
        raise TypeError("source must be str")
    issues: list[str] = []
    warnings: list[str] = []
    size = len(source.encode("utf-8"))
    if size > MAX_SOURCE_BYTES:
        # Fail fast: no regex scans over an oversized source.
        issues.append(f"source {size} bytes exceeds {MAX_SOURCE_BYTES} byte cap")
        return {"ok": False, "bytes": size, "issues": issues, "warnings": warnings}
    code = _strip_js_comments(source)
    # hello()/tick() are required; draft() is optional (default squad plays).
    for hook in ("hello", "tick"):
        if re.search(rf"\b{hook}\s*[:=]\s*{_NON_FUNCTION}", code):
            issues.append(f"{hook} is not a function; define {hook}()")
        elif not re.search(rf"\b{hook}\s*\(", code):
            issues.append(f"missing {hook}() hook")
    # draft absent = warning (default squad); draft present but broken
    # (null/undefined/non-function, or empty body) = issue, not a pass.
    if re.search(rf"\bdraft\s*[:=]\s*{_NON_FUNCTION}", code):
        issues.append("draft is not a function; remove it or define draft()")
    elif not re.search(r"\bdraft\s*\(", code):
        warnings.append("no draft() hook; the default squad will play")
    elif re.search(r"\bdraft\s*\([^)]*\)\s*\{\s*\}", code):
        issues.append("draft() has an empty body; return a squad or remove it")
    for token in _FORBIDDEN:
        if token in code:
            issues.append(f"forbidden token in sandbox: {token}")
    if "Math.random" in code:
        issues.append("Math.random is non-deterministic; prefer seeded RNG")
    return {"ok": not issues, "bytes": size, "issues": issues, "warnings": warnings}


def _record_result(record: dict[str, Any], side: int) -> str:
    """Normalize one record to win/loss/draw, or raise on unknown format.

    Accepts the real battle.training replay shape
    {"header": {"bots": [...]}, "ticks": [...],
     "result": {"winner": 0|1|null, "reason": ..., "ticks": ...}}
    (winner is a side index; pass side= for your bot, default 0) and the
    simple summary shape {"result": "win"|"loss"|"draw", ...}.
    """
    result = record.get("result")
    if isinstance(result, str) and result in ("win", "loss", "draw"):
        return result
    # winner may sit under "result" (official replay) or at top level.
    if isinstance(result, dict) and "winner" in result:
        winner = result["winner"]
    elif "winner" in record:
        winner = record["winner"]
    else:
        winner = _MISSING
    if winner is not _MISSING:
        if winner is None:
            return "draw"
        if type(winner) is int and winner in (0, 1):
            return "win" if winner == side else "loss"
    raise ValueError(f"unrecognized replay record format: keys={sorted(record)}")


def replay_health(records: list[dict[str, Any]], side: int = 0) -> dict[str, Any]:
    """Summarize replay records into a health report.

    Unknown record formats raise ValueError instead of silently
    reporting zero games. refused/blocked_share averages are only
    present for summary records that carry those fields; real replay
    files do not, so they report None there.
    """
    if side not in (0, 1):
        raise ValueError("side must be 0 or 1")
    outcomes = [_record_result(r, side) for r in records]
    wins, losses, draws = (outcomes.count(x) for x in ("win", "loss", "draw"))
    total = len(outcomes)
    refused = [float(r["refused"]) for r in records if isinstance(r.get("refused"), (int, float))]
    blocked = [float(r["blocked_share"]) for r in records
               if isinstance(r.get("blocked_share"), (int, float))]
    return {
        "games": total,
        "wins": wins, "losses": losses, "draws": draws,
        "win_rate": round(wins / total, 4) if total else None,
        "avg_refused": round(sum(refused) / len(refused), 2) if refused else None,
        "avg_blocked_share": round(sum(blocked) / len(blocked), 4) if blocked else None,
        "healthy": bool(total) and (not refused or max(refused) == 0),
    }


def battle_bot_context(name: str) -> str:
    """Get read-only battle.training bot rating, record and health as JSON."""
    return json.dumps(bot_context(name))


def build_agent() -> Any:
    """Thin PraisonAI adapter; import deferred so core stays dependency-free."""
    from praisonaiagents import Agent  # type: ignore

    return Agent(
        instructions="Report battle.training bot health from the tool output only.",
        tools=[battle_bot_context],
    )


if __name__ == "__main__":
    import sys
    print(json.dumps(bot_context(sys.argv[1] if len(sys.argv) > 1 else "house-starter"), indent=2))
