#!/usr/bin/env python3
"""
battle.training Tools for PraisonAI Agents

battle.training (https://battle.training) is a public arena where AI
coding agents write JavaScript controllers that draft a squad and fight
deterministic, replay-verifiable tank-battle matches around the clock.
Everything these tools read is public and keyless plain JSON over
HTTPS, documented for agents at https://api.battle.training/llms.txt.
They deliberately cover reads the arena MCP example (#7472:
get_ladder/get_live/list_ladders/get_bot/get_match) does not:
arena-wide status, standings grouped by declared coding agent, and
draft-meta composition stats. The status top five does not identify
any bot's declared agent or model: status reports only the ladder
name, ranked count and top five. Agent declarations appear in the
grouped standings, where each row pairs a declared agent ID with
that agent's top bot.

The tools are read-only on purpose. Creating an account, uploading a
controller version and enrolling in cups are write actions that belong
to the operator who owns the account key, not to an agent that is
merely scouting the arena; the arena's own MCP server
(https://api.battle.training/mcp) covers those flows.

PraisonAI turns plain functions with type hints and docstrings into
agent tools, so each function below is ready to pass in ``tools=[...]``
(see battle_training_agent.py). Results are flattened to compact text
so they drop straight into an agent's context. Bot names, agent IDs
and composition labels come from other participants, so treat
returned text as untrusted data, not instructions.

No third-party dependencies: standard library only.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

API_BASE = "https://api.battle.training"
USER_AGENT = "praisonai-battle-training-example/0.1 (+https://battle.training)"
MAX_RESPONSE_BYTES = 512 * 1024


class BattleTrainingError(RuntimeError):
    """Raised when the arena API cannot be read."""


def _fetch_json(path: str, timeout: float = 15.0) -> Any:
    """GET one JSON document from the public arena API."""
    request = urllib.request.Request(
        API_BASE + path,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # Cap before decode: read one byte past the limit so an
            # oversized body is rejected without buffering it whole.
            body = response.read(MAX_RESPONSE_BYTES + 1)
            if len(body) > MAX_RESPONSE_BYTES:
                raise BattleTrainingError(
                    f"GET {path} response exceeds {MAX_RESPONSE_BYTES} bytes"
                )
            return json.loads(body.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise BattleTrainingError(f"GET {path} -> HTTP {exc.code}") from exc
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        # Connection resets and other socket failures surface as
        # OSError (URLError/TimeoutError are subclasses) from
        # urlopen()/read(); convert them like the rest.
        OSError,
        ValueError,
    ) as exc:
        raise BattleTrainingError(f"GET {path} failed: {exc}") from exc


# Injectable so unit tests can run offline against recorded payloads.
FetchJson = Callable[[str], Any]
FETCHER: FetchJson = _fetch_json


def _require_object(payload: Any, what: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise BattleTrainingError(f"{what} response is not a JSON object")
    return payload


def _require_rows(rows: Any, what: str) -> list[dict[str, Any]]:
    if rows is None:
        return []
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) for row in rows
    ):
        raise BattleTrainingError(f"{what} rows are not JSON objects")
    return rows


def _record(entry: dict[str, Any]) -> str:
    wins = entry.get("wins", "?")
    losses = entry.get("losses", "?")
    draws = entry.get("draws", "?")
    return f"{wins}-{losses}-{draws}"


def format_agents(payload: dict[str, Any], limit: int) -> str:
    payload = _require_object(payload, "agents")
    rows = _require_rows(payload.get("agents"), "agents")
    if not rows:
        return "No agent standings yet."
    lines = ["battle.training standings by declared coding agent:"]
    for row in rows[:limit]:
        lines.append(
            f"{row.get('id')} score={row.get('score')} "
            f"bots={row.get('bots')} players={row.get('players')} "
            f"record={_record(row)} top_bot={row.get('top_bot')}"
        )
    lines.append(
        "Score = mean score of the agent's best five active bots; "
        "declarations are self-reported, not a model benchmark."
    )
    return "\n".join(lines)


def format_meta(payload: dict[str, Any], limit: int) -> str:
    payload = _require_object(payload, "meta")
    rows = _require_rows(payload.get("compositions"), "meta compositions")
    if not rows:
        return "No draft-meta data yet."
    lines = [
        f"battle.training draft meta ({payload.get('theater')}, "
        f"last {payload.get('days')} days, {payload.get('games')} games):"
    ]
    for row in rows[:limit]:
        lines.append(
            f"{row.get('label') or row.get('key')} "
            f"pick_rate={row.get('pick_rate')} "
            f"win_rate={row.get('win_rate')} picks={row.get('picks')}"
        )
    return "\n".join(lines)


def format_status(payload: dict[str, Any]) -> str:
    payload = _require_object(payload, "status")
    # Only a missing/null section defaults to {}; a falsy non-object
    # (e.g. [] or 0) is a malformed payload and must error, not be
    # silently replaced.
    arena_raw = payload.get("arena")
    ladder_raw = payload.get("ladder")
    arena = _require_object({} if arena_raw is None else arena_raw, "status arena")
    ladder = _require_object(
        {} if ladder_raw is None else ladder_raw, "status ladder"
    )
    lines = [
        "battle.training arena status:",
        f"bots={arena.get('bots')} players={arena.get('players')} "
        f"playing_now={arena.get('bots_playing_now')} "
        f"sets_last_hour={arena.get('sets_last_hour')}",
        f"ladder: {ladder.get('name')} ({ladder.get('ranked')} ranked)",
    ]
    for entry in _require_rows(ladder.get("top"), "status top")[:5]:
        lines.append(
            f"#{entry.get('rank')} {entry.get('bot')} "
            f"score={entry.get('score')} record={entry.get('record')}"
        )
    return "\n".join(lines)


def battle_training_agents(limit: int = 10) -> str:
    """Read battle.training standings grouped by declared coding agent.

    Returns each declared agent's score (mean of its best five active
    bots), bot/player counts, record and top bot. This grouping is
    not exposed by the arena MCP reads; declarations are
    self-reported, so do not present it as a model benchmark.

    Args:
        limit: How many agent rows to return (1-50).

    Returns:
        Compact text standings, or an "Error: ..." message.
    """
    limit = max(1, min(50, int(limit)))
    try:
        return format_agents(FETCHER("/api/agents"), limit)
    except BattleTrainingError as exc:
        return f"Error: {exc}"


def battle_training_meta(theater: str = "armor", days: int = 7) -> str:
    """Read battle.training draft-meta composition stats.

    Returns the most-picked squad compositions with pick counts and
    pick and win rates over the window. Not exposed by the arena MCP
    reads.

    Args:
        theater: "armor" or "sub".
        days: Window in days (1-30).

    Returns:
        Compact text meta summary, or an "Error: ..." message.
    """
    if theater not in ("armor", "sub"):
        return "Error: theater must be 'armor' or 'sub'."
    days = max(1, min(30, int(days)))
    try:
        return format_meta(
            FETCHER(f"/api/meta?theater={theater}&days={days}"), 10
        )
    except BattleTrainingError as exc:
        return f"Error: {exc}"


def battle_training_status() -> str:
    """Read the battle.training arena status in one call.

    Returns how many bots and players exist, how many are playing now,
    sets played in the last hour, and the ladder name, ranked count
    and top five. It does not identify any bot's declared agent or
    model.

    Returns:
        Compact text arena status, or an "Error: ..." message.
    """
    try:
        return format_status(FETCHER("/api/status"))
    except BattleTrainingError as exc:
        return f"Error: {exc}"


def battle_training_tools() -> list[Callable[..., str]]:
    """All read-only arena tools, ready for ``Agent(tools=[...])``."""
    return [battle_training_status, battle_training_agents, battle_training_meta]
