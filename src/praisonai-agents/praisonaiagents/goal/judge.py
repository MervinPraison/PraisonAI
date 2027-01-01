"""
Completion judge for goal-gated autonomous loops.

An *independent* acceptance-criteria judge that gates the autonomous loop
against the agent's stated goal. Unlike the heuristic completion signals
("done"/"finished"/promise tag), this judge evaluates the run so far against
the goal's acceptance criteria and returns a structured verdict::

    {"verdict": "done" | "continue", "reason": "..."}

Design principles:
- **Independent**: uses a separate judge model/context (not the acting model
  self-grading) to avoid self-enhancement bias.
- **Fail-open**: a broken/timed-out judge yields ``continue`` so a weak judge
  never wedges progress. The caller caps consecutive parse failures and pauses.
- **Cheap & cache-friendly**: judges only the goal + a truncated tail of the
  latest agent output, not the whole transcript.

Reuses :class:`~praisonaiagents.eval.judge.Judge` for its lazy litellm loader
(DRY) while producing a raw JSON verdict instead of a numeric score.
"""

import json
import os
from typing import Any, Callable, Optional, Tuple, TYPE_CHECKING

from praisonaiagents._logging import get_logger
from ..llm.model_providers import DEFAULT_MODEL

if TYPE_CHECKING:
    from .models import GoalState

logger = get_logger(__name__)


_VALID_VERDICTS = ("done", "continue")


def _default_judge_model() -> str:
    return os.getenv("OPENAI_MODEL_NAME", DEFAULT_MODEL)


def _tail(text: str, limit: int = 4000) -> str:
    """Return the trailing ``limit`` characters of ``text`` (cache-friendly)."""
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[-limit:]


def _build_goal_judge_prompt(
    state: "GoalState",
    transcript_tail: str,
    verification_block: Optional[str] = None,
) -> str:
    """Build a strict, criteria-anchored, JSON-only judge prompt."""
    lines = [
        "You are an independent completion judge for an autonomous agent.",
        "Decide whether the agent's GOAL has been ACHIEVED based on the "
        "evidence in the agent output below.",
        "",
        f"GOAL: {state.goal}",
    ]
    criteria = state.criteria
    if criteria is not None:
        if criteria.outcome:
            lines.append(f"DEFINITION OF DONE: {criteria.outcome}")
        if criteria.verification:
            lines.append(
                "VERIFICATION (mark done ONLY with concrete evidence meeting "
                f"this bar): {criteria.verification}"
            )
        if criteria.constraints:
            lines.append("CONSTRAINTS (must NOT be violated):")
            for c in criteria.constraints:
                lines.append(f"  - {c}")
            lines.append(
                "If ANY constraint is violated, you MUST answer 'continue'."
            )
    if verification_block:
        lines += [
            "",
            "EXECUTABLE VERIFICATION RESULTS (authoritative — command exit "
            "codes and file checks; prefer this over prose claims):",
            verification_block,
        ]
    lines += [
        "",
        "AGENT OUTPUT (most recent):",
        transcript_tail,
        "",
        "Do NOT accept mere claims of completion (e.g. the word 'done') as "
        "evidence. Require concrete evidence that the goal is actually met.",
        "Respond with ONLY a JSON object, no prose, in this exact form:",
        '{"verdict": "done" | "continue", "reason": "<one sentence>"}',
    ]
    return "\n".join(lines)


def _iter_json_objects(text: str):
    """Yield candidate JSON object substrings via brace-depth scanning.

    Unlike a greedy ``\\{.*\\}`` match, this finds each balanced top-level
    ``{...}`` block, so a valid verdict followed by a second object or a
    brace-containing note still parses. String literals (and escapes) are
    respected so braces inside JSON strings do not break balancing.
    """
    depth = 0
    start = -1
    in_str = False
    escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    yield text[start : i + 1]
                    start = -1


def _verdict_from_data(data: dict) -> Optional[Tuple[str, str]]:
    """Extract ``(verdict, reason)`` from a parsed judge dict, if present."""
    if "verdict" in data:
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict not in _VALID_VERDICTS:
            return None
        return verdict, str(data.get("reason", "")).strip()
    if "done" in data:
        done = _parse_done(data.get("done"))
        if done is None:
            return None  # ambiguous -> treated as unparseable
        return ("done" if done else "continue"), str(data.get("reason", "")).strip()
    return None


def _parse_done(raw) -> Optional[bool]:
    """Read the legacy ``done`` flag; only an unambiguous value counts."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        word = raw.strip().lower()
        if word in ("true", "yes", "done"):
            return True
        if word in ("false", "no", "continue"):
            return False
    return None


def _parse_verdict(raw: str) -> Tuple[str, str]:
    """Parse a judge response into ``(verdict, reason)``.

    Accepts the canonical ``{"verdict","reason"}`` shape and a legacy
    ``{"done": bool}`` shape. Scans for each balanced JSON object and returns
    the first one carrying a valid verdict, so trailing notes or a second JSON
    object after a usable verdict do not defeat parsing. Raises ``ValueError``
    if nothing parseable is found.
    """
    text = str(raw or "")
    found_object = False
    for candidate in _iter_json_objects(text):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue
        found_object = True
        result = _verdict_from_data(data)
        if result is not None:
            return result
    if not found_object:
        raise ValueError("no JSON object in judge response")
    raise ValueError("judge response missing valid 'verdict'/'done'")


def judge_goal(
    state: "GoalState",
    transcript_tail: str,
    *,
    judge_model: Optional[str] = None,
    verification_block: Optional[str] = None,
    on_reply: Optional[Callable[[Any, str], None]] = None,
    before_request: Optional[Callable[[], None]] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Tuple[str, str]:
    """Judge whether ``state.goal`` is met given the latest agent output.

    Args:
        state: The active :class:`~praisonaiagents.goal.models.GoalState`.
        transcript_tail: The (already truncated) latest agent output.
        judge_model: Model to use for the independent judge. Defaults to
            ``OPENAI_MODEL_NAME`` or ``gpt-6-luna``.
        on_reply: Called with each reply the provider sends and the judge's
            model, so that the caller can count what it paid for.
        before_request: Called before each provider request so a spent budget
            refuses repeated or additional judge calls.
        api_key: Optional provider API key forwarded to the judge backend.
        base_url: Optional OpenAI-compatible base URL forwarded to the judge.

    Returns:
        ``(verdict, reason)`` where verdict is ``"done"`` or ``"continue"``.
        Fails open to ``("continue", "judge unavailable")`` on any error.
    """
    from ..eval.grader import _complete_eval
    from ..eval.judge import Judge
    from ..llm._model_middleware import send

    model = judge_model or _default_judge_model()
    prompt = _build_goal_judge_prompt(state, transcript_tail, verification_block)
    try:
        def _lazy_litellm():
            return Judge(model=model, temperature=0.0)._get_litellm()

        def request(**params):  # model hooks may skip or repeat it
            if before_request is not None:
                before_request()
            reply = _complete_eval(
                params,
                get_litellm=_lazy_litellm,
                api_key=api_key,
                base_url=base_url,
            )
            if on_reply is not None:
                on_reply(reply, params.get("model", model))
            return reply

        response = send(
            request,
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=300,
        )
        raw = response.choices[0].message.content or ""
    except Exception as exc:  # pragma: no cover - network/optional dep
        logger.warning("Goal judge unavailable: %s", exc)
        return "continue", "judge unavailable"

    try:
        return _parse_verdict(raw)
    except (ValueError, json.JSONDecodeError, TypeError) as exc:
        logger.warning("Goal judge response unparseable: %s", exc)
        return "continue", "judge response unparseable"
