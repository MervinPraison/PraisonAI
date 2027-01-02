"""
Shared base class for messaging-platform approval backends.

Extracts the common sync-wrapper, timeout, poll_interval, and keyword
matching logic so that SlackApproval, TelegramApproval, and DiscordApproval
only need to implement the platform-specific bits.

This is an internal module — end users import the concrete classes.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import replace
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

from praisonaiagents.approval.utils import explicit_approval

logger = logging.getLogger(__name__)

# Single source of truth for the human-in-the-loop wait window shared by the
# chat channel backends (Slack, Telegram, Discord, Webhook, HTTP). Individual
# backends may still override via ``timeout=``.
DEFAULT_APPROVAL_TIMEOUT: float = 300.0

APPROVE_KEYWORDS: Set[str] = {
    "yes", "y", "approve", "approved", "ok", "allow", "go", "proceed", "confirm",
}
DENY_KEYWORDS: Set[str] = {
    "no", "n", "deny", "denied", "reject", "block", "stop", "cancel", "refuse",
}


def classify_keyword(text: str) -> str | None:
    """Classify *text* as ``'approve'``, ``'deny'``, or ``None``."""
    t = text.strip().lower()
    if t in APPROVE_KEYWORDS:
        return "approve"
    if t in DENY_KEYWORDS:
        return "deny"
    return None


def normalize_approvers(
    allowed_approvers: Optional[Union[Iterable[str], str]],
    env_key: str = "",
) -> Optional[Set[str]]:
    """Normalise an allowed-approver allowlist to a ``set`` of ``str`` IDs.

    Without *allowed_approvers* the environment variable *env_key* is read.
    Returns ``None`` when neither is set (no restriction — legacy behaviour).
    Otherwise returns a set of stringified IDs so cross-platform user IDs (int
    Telegram ids, str Slack/Discord ids) compare consistently. A list that is
    set but names nobody, as from an unset ``${VAR}``, gives an empty set:
    every approval is refused.
    """
    if allowed_approvers is None and env_key:
        allowed_approvers = os.environ.get(env_key)
    if allowed_approvers is None:
        return None
    if isinstance(allowed_approvers, str):
        allowed_approvers = allowed_approvers.split(",")
    ids = {str(a).strip() for a in allowed_approvers}
    ids = {i for i in ids if i and not i.startswith("${")}
    if not ids:
        logger.warning(
            "The list of approvers is set but names nobody (is an environment variable "
            "unset?), so every approval is refused. List user ids in allowed_approvers%s.",
            f" or {env_key}" if env_key else "",
        )
    return ids


def is_authorized_actor(
    actor: Optional[str],
    allowed_approvers: Optional[Set[str]],
) -> bool:
    """Return whether *actor* may resolve an approval.

    This is the security boundary for chat-native (inline button / keyword
    reply) approvals: when an allowlist is configured, only an actor in it may
    approve or deny a gated tool, so an unauthorised group member's tap/reply
    can never resolve the request.

    Args:
        actor: The resolving user's ID (may be ``None`` if the channel could
            not determine it).
        allowed_approvers: Normalised allowlist (see :func:`normalize_approvers`).
            ``None`` means no restriction (any actor allowed); see
            :func:`turn_approvers` for the default inside a chat turn. An empty
            set denies everyone.

    Returns:
        ``True`` when there is no restriction, or *actor* is in the allowlist;
        ``False`` otherwise (including when *actor* is ``None`` but an
        allowlist is configured).
    """
    if allowed_approvers is None:
        return True
    return actor is not None and str(actor) in allowed_approvers


def _asking_turn() -> Any:
    """The chat turn that asks, or ``None`` without praisonaiagents.

    A background sub-agent asks for the turn that started it.
    """
    try:
        from praisonaiagents.session import context
    except ImportError:
        return None
    # get_approval_turn is not in an older praisonaiagents.
    return getattr(context, "get_approval_turn", context.get_session_context)()


def origin_chat(platform: str, approvers: Optional[Set[str]]) -> Optional[str]:
    """The chat of the turn that asks, if its sender may answer the approval there.

    ``None`` when there is no such turn (a scheduled run, a script), the turn is
    on another platform, or its sender is not one of *approvers*: the approval
    then goes to the usual approval chat, so it never waits where nobody may
    answer it.
    """
    turn = _asking_turn()
    if turn is None or turn.platform != platform or not turn.chat_id or not approvers:
        return None
    return str(turn.chat_id) if str(turn.user_id) in approvers else None


def turn_approvers(
    allowed_approvers: Optional[Set[str]], chat: Optional[str], platform: Optional[str] = None,
) -> Optional[Set[str]]:
    """Who may answer an approval that is asked in *chat*.

    A configured list is returned as it is. Without one, an approval asked in the
    chat of the turn that needs it is answered by that turn's sender only, not by
    anyone else in a group. ``None``, no restriction, stays for an approval asked
    in another chat, such as an operator's, and outside a chat turn.
    """
    if allowed_approvers is not None:
        return allowed_approvers
    turn = _asking_turn()
    if turn is None or not chat or str(turn.chat_id) != str(chat) or (platform and turn.platform != platform):
        return None
    sender = str(turn.user_id)
    return {sender} if sender not in ("", "unknown") else None


NO_APPROVAL_CHAT = (
    "the sender of this message may not answer approvals, and there is no approval chat to ask "
    "instead; add the sender to approval_users or set owner_user_id"
)


# Characters that a chat or a browser hides, drops or uses to reorder text.
_HIDDEN = re.compile(
    r"[\x00-\x08\x0b-\x1f\x7f-\x9f\xad\u061c\u200b\u200e\u200f\u2028-\u202e\u2060-\u2069\ufeff\ud800-\udfff"
    r"\U000e0000-\U000e007f]"
)


def visible(value: Any) -> str:
    """Return *value* as text, with hidden characters as escapes such as ``\\r``."""
    return _HIDDEN.sub(lambda match: ascii(match[0])[1:-1], str(value))


def format_arguments(request: Any, limit: int = 3900, escape=str) -> tuple[str, bool]:
    """Return the tool arguments as a code block, and whether the request is deny-only.

    A reviewer must be able to read everything they approve. If the block is over
    *limit*, only its start is shown and the caller must neither offer nor accept an
    approval. The default fits a Telegram message or a Discord embed (4096 characters).
    """
    # Indented, the further lines of a value can't pass for another argument.
    lines = [visible(f"{key}: {value}").replace("\n", "\n  ") for key, value in request.arguments.items()]
    # A ``` in a value must not end the code block.
    text = "\n".join(lines).replace("``", "`\u200b`") or "(none)"
    block = f"```\n{escape(text)}\n```"
    # The two names are in the message as well. Telegram counts UTF-16 units.
    counted = f"{request.tool_name}{request.agent_name or ''}{block}"
    if len(counted.encode("utf-16-le", "surrogatepass")) // 2 <= limit:
        return block, False
    from praisonaiagents.bots.presentation import APPROVAL_TRUNCATED_NOTE
    return f"```\n{escape(text[:500])}...\n```\n{APPROVAL_TRUNCATED_NOTE}", True


def enforce_deny_only(decision: Any, deny_only: bool) -> Any:
    """Turn an approval of a deny-only request, such as a typed "yes", into a denial."""
    if deny_only and decision.approved:
        from praisonaiagents.bots.presentation import APPROVAL_TRUNCATED_NOTE
        return replace(decision, approved=False, reason=APPROVAL_TRUNCATED_NOTE)
    return decision


def reply_edits(result: Dict[str, Any]) -> Dict[str, Any]:
    """The fields of an ``ApprovalDecision`` for the changes that a classified reply asks for."""
    edits = {"modified_args": result.get("modified_args", {})}
    if result.get("removed_args"):  # only then: an older praisonaiagents has no such field
        edits["removed_args"] = result["removed_args"]
    return edits


async def classify_with_llm(
    text: str,
    tool_name: str,
    arguments: dict,
    risk_level: str = "medium",
) -> dict:
    """Classify a free-text approval response using an LLM.

    When a user replies with something richer than a simple yes/no (e.g.
    *"yes, but path is ~/Downloads"*), we ask a lightweight LLM to:

    1. Determine intent: ``approved`` (bool).
    2. Extract any **modified arguments** the user specified.

    The LLM gets the names of the arguments, not their values.

    Args:
        text:       The raw user reply text.
        tool_name:  Name of the tool awaiting approval.
        arguments:  Original arguments dict the tool would be called with.
        risk_level: Risk classification string.

    Returns:
        ``{"approved": bool, "reason": str, "modified_args": dict}``
        where *modified_args* may be empty if no modifications were requested.
    """
    try:
        from openai import OpenAI
    except ImportError:
        logger.warning("openai package not installed — cannot classify with LLM")
        return {"approved": False, "reason": "LLM classification unavailable", "modified_args": {}}

    import json as _json
    import os as _os

    # Names and kinds only: a value was written by the model and is not part of the answer.
    args_str = _json.dumps({name: type(value).__name__ for name, value in arguments.items()}, indent=2)

    system_prompt = (
        "You are a tool-approval classifier. A human was asked to approve or deny "
        "a tool execution and replied with a free-text message. Your job:\n"
        "1. Determine if the human APPROVED or DENIED the execution.\n"
        "2. Extract any MODIFIED ARGUMENTS from their reply.\n\n"
        "Respond with ONLY valid JSON (no markdown fences):\n"
        '{"approved": true/false, "reason": "short explanation", '
        '"modified_args": {"arg_name": "new_value", ...}, "removed_args": ["arg_name", ...]}\n\n'
        "Rules:\n"
        '- If the reply clearly means yes/approve/go ahead (even with extra context), set approved=true.\n'
        '- If the reply clearly means no/deny/reject, set approved=false.\n'
        "- If the reply contains corrections or new values for any of the original arguments, "
        "include them in modified_args using the EXACT original argument key names.\n"
        "- You don't see the current values. If the reply changes a value in a way that needs the "
        "current one ('halve the limit'), or wants another value without naming it, set approved=false "
        "and say in reason which value to name. Leaving out or switching off needs no value.\n"
        "- modified_args should be empty {} if no modifications were mentioned.\n"
        "- Only include arguments that were actually changed, not unchanged ones.\n"
        "- If the reply asks to switch something off, set it to false in modified_args.\n"
        "- If the reply asks to leave out or drop an argument, so that the tool uses its own "
        "default, name it in removed_args and not in modified_args.\n"
    )

    user_prompt = (
        f"Tool: {tool_name}\n"
        f"Risk: {risk_level}\n"
        f"Original arguments (name: type):\n{args_str}\n\n"
        f"Human reply: \"{text}\"\n\n"
        "Classify this reply as JSON:"
    )

    try:
        from praisonai_bot._code_bridge import import_code_module

        resolve_llm_endpoint = import_code_module("praisonai_code.llm.env").resolve_llm_endpoint
        ep = resolve_llm_endpoint()
        
        model = _os.environ.get("APPROVAL_LLM_MODEL", ep.model)
        from praisonaiagents.llm.model_capabilities import is_gpt6_luna_model

        if is_gpt6_luna_model(model):
            # Luna accepts temperature only without reasoning, and its output
            # limit has another name.
            options = {"max_completion_tokens": 300, "reasoning_effort": "none", "temperature": 0}
        elif model.rsplit("/", 1)[-1].startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
            # These refuse temperature, and the limit also pays for reasoning.
            options = {"max_completion_tokens": 4000}
        else:
            options = {"max_tokens": 300, "temperature": 0}

        client = OpenAI(
            api_key=ep.api_key or "",
            base_url=ep.base_url,
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **options,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        result = _json.loads(raw)
        modified = result.get("modified_args") or {}
        removed = result.get("removed_args") or []
        removed = [removed] if isinstance(removed, str) else list(removed)
        unclear = [name for name in removed if name not in arguments or name in modified]
        if unclear:
            return {"approved": False, "reason": f"Unclear what to do with {unclear}: {text}", "modified_args": {}}
        return {
            "approved": explicit_approval(result.get("approved", False)),
            "reason": str(result.get("reason", text)),
            "modified_args": modified,
            "removed_args": removed,
        }
    except Exception as e:
        logger.warning(f"LLM approval classification failed: {e}")
        return {"approved": False, "reason": f"Could not classify response: {text}", "modified_args": {}}


def decision_status(decision: Any) -> Tuple[str, str]:
    """The emoji and the words for a decision, for the message that asked."""
    if decision.approved:
        return "✅", "Approved"
    metadata = decision.metadata or {}
    if metadata.get("timeout"):  # unanswered: make it explicit that nothing ran, not a human denial
        return "⌛", "Timed out — not run"
    return ("✏️", "Changed") if metadata.get("changed") else ("❌", "Denied")


class DurableApprovalMixin:
    """Optional durability for chat-channel approval backends.

    Pending approvals are normally held only in the per-call coroutine that
    polls the platform for a reply; a gateway/bot restart while an approval is
    outstanding strands the blocked agent run. Mixing this in gives every chat
    backend a uniform, opt-in persistence path backed by the existing
    :class:`ApprovalStore` (SQLite+WAL) without changing its transport logic:

    * :meth:`_persist_pending` records the request before the backend starts
      polling, so it survives a restart.
    * :meth:`_resolve_pending` records the final decision as a durable audit
      trail (and closes the row so a late reply can't re-resolve it).
    * :meth:`rehydrate` lists still-pending approvals on startup so an operator
      / caller can re-attach to them after a restart.

    When no ``store`` is configured every method is a no-op, so existing
    behaviour is unchanged and the feature is fully backward-compatible.
    """

    _approval_store: Optional[Any] = None

    def _init_store(self, store: Optional[Any]) -> None:
        """Record the optional durable store (call from ``__init__``)."""
        self._approval_store = store

    async def _persist_pending(self, request: Any, timeout: float) -> None:
        """Durably persist *request* before waiting for a decision."""
        store = getattr(self, "_approval_store", None)
        if store is None or getattr(request, "approval_id", None) is None:
            return
        try:
            expires_at = time.time() + float(timeout)
            await store.persist(request.approval_id, request, expires_at=expires_at)
        except Exception:  # persistence must never break the live approval
            logger.warning(
                "Failed to persist pending approval %s",
                getattr(request, "approval_id", "?"),
                exc_info=True,
            )

    async def _resolve_pending(self, request: Any, decision: Any) -> None:
        """Record the final *decision* for *request* in the durable store."""
        store = getattr(self, "_approval_store", None)
        if store is None or getattr(request, "approval_id", None) is None:
            return
        try:
            await store.resolve(request.approval_id, decision)
        except Exception:
            logger.warning(
                "Failed to record approval decision %s",
                getattr(request, "approval_id", "?"),
                exc_info=True,
            )

    async def _confirm_edits(self, request: Any, decision: Any, close: Callable[[Any], Awaitable[None]]) -> Any:
        """Show a call that a free-text reply changed once more, and return the answer to that.

        A reply that is no plain "yes" is read by an LLM, so the person approves the result.
        *close* writes a decision into the message that was answered, which also takes its buttons away.
        """
        if not decision.approved or not (decision.modified_args or getattr(decision, "removed_args", None)):
            await close(decision)
            return decision
        await close(replace(decision, approved=False, metadata={"changed": True},
                            reason="Your reply changed the call. Please answer the new question."))
        from praisonaiagents.approval.utils import approved_arguments

        # Without an id, the store keeps the one entry of the original request.
        shown = replace(request, approval_id=None, context={},
                        arguments=approved_arguments(decision, request.arguments))
        answer = await self.request_approval(shown)
        if not answer.approved:
            return answer
        final = approved_arguments(answer, shown.arguments)
        before = request.arguments
        return replace(
            answer,
            modified_args={k: v for k, v in final.items() if k not in before or before[k] != v},
            removed_args=[name for name in before if name not in final],
        )

    async def rehydrate(self) -> List[Tuple[str, Any]]:
        """Return still-pending approvals from the durable store on startup.

        Call once after a restart to recover outstanding approvals. Returns an
        empty list when no store is configured.
        """
        store = getattr(self, "_approval_store", None)
        if store is None:
            return []
        try:
            return await store.list_pending()
        except Exception:
            logger.warning("Failed to rehydrate pending approvals", exc_info=True)
            return []


def sync_wrapper(async_fn, timeout: float):
    """Run *async_fn* (a coroutine) synchronously, handling nested loops."""
    from .._async_bridge import run_sync
    return run_sync(async_fn, timeout=timeout)
