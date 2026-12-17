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
import urllib.request
from typing import Any

API = "https://api.battle.training"
MAX_SOURCE_BYTES = 256 * 1024
_FORBIDDEN = ("fetch(", "XMLHttpRequest", "eval(", "Function(", "require(", "import(")


def _get_json(path: str, timeout: float = 10.0) -> Any:
    req = urllib.request.Request(
        f"{API}{path}",
        headers={"Accept": "application/json", "Accept-Encoding": "identity"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - fixed host
        return json.loads(resp.read().decode("utf-8"))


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


def preflight_controller(source: str) -> dict[str, Any]:
    """Offline static checks for a controller before upload. No execution."""
    issues: list[str] = []
    size = len(source.encode("utf-8"))
    if size > MAX_SOURCE_BYTES:
        issues.append(f"source {size} bytes exceeds {MAX_SOURCE_BYTES} byte cap")
    for hook in ("draft", "hello", "tick"):
        if not re.search(rf"\b{hook}\s*\(", source):
            issues.append(f"missing {hook}() hook")
    for token in _FORBIDDEN:
        if token in source:
            issues.append(f"forbidden token in sandbox: {token}")
    if "Math.random" in source:
        issues.append("Math.random is non-deterministic; prefer seeded RNG")
    return {"ok": not issues, "bytes": size, "issues": issues}


def replay_health(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize local-test/replay records into a health report."""
    wins = sum(1 for r in records if r.get("result") == "win")
    losses = sum(1 for r in records if r.get("result") == "loss")
    draws = sum(1 for r in records if r.get("result") == "draw")
    total = wins + losses + draws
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
