"""Opt-in durable tool-loop context backed by :class:`RunJournal`."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import json
import logging
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
from uuid import uuid4

from ..errors import ToolExecutionError
from ..runtime.journal import (
    JournalEvent,
    KIND_ITERATION,
    KIND_MODEL_DECISION,
    KIND_TOOL_CALL,
    KIND_TOOL_RESULT,
    KIND_VERIFICATION,
    RunJournal,
)

logger = logging.getLogger(__name__)


_active_durable_run: contextvars.ContextVar[Optional["DurableRunContext"]] = (
    contextvars.ContextVar("praisonai_active_durable_run", default=None)
)
_active_idempotency_key: contextvars.ContextVar[Optional[str]] = (
    contextvars.ContextVar("praisonai_idempotency_key", default=None)
)
# The keys of the running task and how often its running attempt has used each of them.
_active_repeat_keys: contextvars.ContextVar[Optional[tuple]] = (
    contextvars.ContextVar("praisonai_repeat_keys", default=None)
)


class RepeatKeys:
    """The idempotency keys of one task's tool calls, kept over all attempts of the task.

    The n-th call of a tool with the same arguments gets the same key in every
    attempt. A further call, or one with other arguments, gets a new key.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keys: Dict[str, List[str]] = {}

    @contextlib.contextmanager
    def attempt(self):
        """Run one attempt of the task. It has its own count, as an earlier one may still run a tool."""
        token = _active_repeat_keys.set((self, {}))
        try:
            yield
        finally:
            _active_repeat_keys.reset(token)

    def key(self, used: Dict[str, int], function_name: str, arguments: Any, new_key: Callable[[], str]) -> str:
        try:
            call = json.dumps([function_name, arguments], sort_keys=True, default=repr)
        except (TypeError, ValueError):
            return new_key()  # arguments that cannot be compared
        with self._lock:
            count = used.get(call, 0)
            used[call] = count + 1
            keys = self._keys.setdefault(call, [])
            if count == len(keys):
                keys.append(new_key())
            return keys[count]


def repeat_key(function_name: str, arguments: Any, new_key: Callable[[], str]) -> str:
    """The key of this call in an earlier attempt of the running task, else ``new_key()``."""
    active = _active_repeat_keys.get()
    if active is None:
        return new_key()
    keys, used = active
    return keys.key(used, function_name, arguments, new_key)


def _json_safe(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value))
    except (TypeError, ValueError):
        return json.loads(json.dumps(value, default=str))


def _restore_cached_tool_result(payload: Dict[str, Any]) -> Any:
    """Restore runtime failure metadata independently of the model-facing result."""
    result = payload.get("result")
    error_type = payload.get("truncated_error_type")
    if isinstance(error_type, str) and isinstance(result, dict):
        preview = result.get("error")
        if isinstance(preview, str) and preview:
            from .tool_execution import _TruncatedToolError

            return _TruncatedToolError(result, preview, error_type)
    return result


def _accepts_idempotency_key(execute_tool_fn: Callable, *, allow_kwargs: bool = True) -> bool:
    """Return whether an executor accepts an idempotency key as a keyword."""
    try:
        parameters = inspect.signature(execute_tool_fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (parameter.name == "idempotency_key" and parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
        ))
        or (allow_kwargs and parameter.kind == inspect.Parameter.VAR_KEYWORD)
        for parameter in parameters
    )


def _normalize_restart_safe(value: Any) -> Optional[bool]:
    """Accept only genuine booleans as a restart-safety declaration.

    ``None`` means undeclared. Any other type (e.g. the string ``"False"``) is a
    malformed declaration and is treated as unsafe so we fail closed rather than
    coercing a truthy value into an unintended replay.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    return False


def _canonical_tool_name(name: Any) -> str:
    """Normalise a tool name for tolerant comparison across repair variants.

    ``execute_tool`` may repair case/separator variants (e.g. ``Send-Email`` →
    ``send_email``); the declaration lookup mirrors that so an explicit
    ``restart_safe`` declaration is not missed for a repaired name.
    """
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _declared_restart_safe(
    function_name: str, executor: Optional[Callable]
) -> Optional[bool]:
    """Return an explicit ``restart_safe`` declaration for ``function_name``.

    Resolves the tool from the owning agent's active turn, its default tools,
    or the global registry, and reads its ``restart_safe`` attribute.
    Returns ``None`` when the tool is undeclared or cannot be resolved.
    """
    if not function_name:
        return False
    target = _canonical_tool_name(function_name)
    agent = getattr(executor, "__self__", None)
    turn_tools = getattr(agent, "_turn_scope_tools", None)
    if callable(turn_tools) and (scoped_tools := turn_tools()):
        name = agent._canonical_tool_name(function_name)
        selected = agent._find_declared_tool(name, scoped_tools)
        if selected is not None:
            return _normalize_restart_safe(getattr(selected, "restart_safe", None))
    tools = getattr(agent, "tools", None)
    if isinstance(tools, (list, tuple)):
        for tool in tools:
            name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if (
                name is not None
                and _canonical_tool_name(name) == target
                and getattr(tool, "restart_safe", None) is not None
            ):
                return _normalize_restart_safe(tool.restart_safe)
    try:
        from ..tools import get_registry as _get_tool_registry

        tool = _get_tool_registry().get(function_name)
    except Exception:  # pragma: no cover - registry lookup is best-effort
        tool = None
    declared = getattr(tool, "restart_safe", None) if tool is not None else None
    return _normalize_restart_safe(declared)


_READING_VERBS = frozenset({
    "get", "list", "search", "read", "find", "fetch", "show", "view", "lookup", "describe", "count", "grep", "glob",
})
# ``find_and_pay`` and ``search_replace`` do more than their first word says.
_SECOND_STEP_WORDS = frozenset({"and", "or", "then", "replace"})
# Tools shipped with PraisonAI that only read, though their names do not start with it.
_BUILTIN_READERS = frozenset({
    "code_read_file", "code_list_files", "todo_list", "schedule_list", "smtp_read_inbox", "gateway_status",
    "analyze_code", "lint_code", "disassemble_code", "ast_grep_scan", "duckduckgo", "tavily", "exa", "searxng", "ydc",
    "crawl_web", "web_crawl", "crawl4ai", "scrape_page", "extract_text", "extract_links",
    "tavily_extract", "tavily_map", "exa_search_contents", "exa_find_similar", "exa_answer", "ydc_contents", "ydc_news",
    "jira_get_issue_info", "jira_search_issues", "lsp_definition", "lsp_references", "lsp_hover",
    "lsp_document_symbols", "lsp_workspace_symbols", "lsp_implementations", "lsp_incoming_calls", "lsp_outgoing_calls",
})


def _name_only_reads(function_name: str, agent: Any = None) -> bool:
    """Whether the name says that the tool only reads: ``get_order``, ``listFiles``, ``web_search``.

    Any other name counts as one that may act, also a word nobody listed: ``charge_card``, ``pay``.
    """
    from .tool_execution import ToolExecutionMixin, _server_names

    # An MCP server's prefix says nothing about what its tool does.
    name = next(iter(_server_names(agent, function_name)), function_name)
    if name in _BUILTIN_READERS:
        return True
    words = [w.lower() for w in re.split(r"[\W_]+|(?<=[a-z0-9])(?=[A-Z])", name) if w]
    return (
        bool(words)
        and (words[0] in _READING_VERBS or words[-1] == "search")
        and _SECOND_STEP_WORDS.isdisjoint(words)
        and ToolExecutionMixin._is_read_only_tool(name)
    )


def _is_restart_safe(function_name: str, executor: Optional[Callable] = None) -> bool:
    """Resolve whether a tool is safe to re-run for an in-flight durable resume.

    An explicit ``restart_safe`` declaration on the tool contract wins. An
    undeclared (or unresolved) tool is re-run only when its name clearly reads,
    so a missing declaration never causes a duplicated side effect.
    """
    if not function_name:
        return False
    declared = _declared_restart_safe(function_name, executor)
    if declared is not None:
        return declared
    try:
        return _name_only_reads(function_name, getattr(executor, "__self__", None))
    except Exception:  # pragma: no cover - heuristic import is best-effort
        return False


class DurableRunContext:
    """Per-turn journal state; safe for parallel tool-call wrappers."""

    def __init__(
        self,
        journal: RunJournal,
        run_id: str,
        *,
        replaying: bool,
    ) -> None:
        self.journal = journal
        self.run_id = run_id
        self.replaying = replaying
        self._lock = threading.RLock()
        self._replay = journal.replay_index(run_id)
        events = journal.events(run_id)
        self._next_seq = max((event.seq for event in events), default=-1) + 1
        self._restored = False
        self._closed = False
        # Results of an earlier process: tool call id -> (call fingerprint, result).
        # Results of this process are not kept, because some servers give the
        # calls of every reply the same ids ("call_0"), so an id names no call.
        self._journalled_results: Dict[str, Tuple[str, Any]] = {}
        self._used_call_ids = set()
        self._pending_by_call_id: Dict[str, Tuple[int, str, Dict[str, Any], str]] = {}
        self._pending_by_fingerprint: Dict[str, Tuple[int, str, Dict[str, Any], str]] = {}
        # Names of in-flight tool calls (journalled tool_call with no tool_result
        # at the crash). Used only when replaying to gate replay by restart-safety.
        self._inflight_names_by_call_id: Dict[str, str] = {}
        self._inflight_names_by_fingerprint: Dict[str, str] = {}
        self._recorded_iterations = set()
        for event in events:
            if event.kind == KIND_TOOL_RESULT:
                tool_call_id = event.payload.get("tool_call_id")
                if tool_call_id:
                    call = self._replay.get((event.seq, KIND_TOOL_CALL)) or {}
                    self._journalled_results[str(tool_call_id)] = (
                        self._fingerprint(str(call.get("name") or ""), call.get("args") or {}),
                        _restore_cached_tool_result(event.payload),
                    )
            elif event.kind == KIND_ITERATION:
                self._recorded_iterations.add(
                    int(event.payload.get("index", event.seq))
                )

        for event in events:
            if event.kind != KIND_TOOL_CALL:
                continue
            call_id = str(event.payload.get("tool_call_id") or "")
            if not call_id:
                continue
            self._used_call_ids.add(call_id)
            name = str(event.payload.get("name") or "")
            args = event.payload.get("args") or {}
            entry = self._journalled_results.get(call_id)
            if entry is not None and entry[0] == self._fingerprint(name, args):
                result = entry[1]
                if isinstance(result, dict) and result.get("not_safely_resumable"):
                    # An earlier resume could not confirm it either: keep the gate.
                    self._inflight_names_by_fingerprint[
                        self._fingerprint(name, args)
                    ] = name
                continue
            key = str(
                event.payload.get("idempotency_key")
                or f"{self.run_id}:{event.seq}:{name}"
            )
            pending = (event.seq, call_id, args, key)
            fingerprint = self._fingerprint(name, args)
            self._pending_by_call_id[call_id] = pending
            self._pending_by_fingerprint[fingerprint] = pending
            self._inflight_names_by_call_id[call_id] = name
            self._inflight_names_by_fingerprint[fingerprint] = name

        self._iteration_offset = max(self._recorded_iterations, default=-1) + 1

    @property
    def completed_steps(self) -> int:
        return len(self._recorded_iterations)

    @staticmethod
    def _fingerprint(function_name: str, arguments: Dict[str, Any]) -> str:
        return f"{function_name}:{json.dumps(_json_safe(arguments), sort_keys=True)}"

    def _journalled_result(
        self,
        function_name: str,
        arguments: Dict[str, Any],
        tool_call_id: Optional[str],
    ) -> Optional[Tuple[str, Any]]:
        """The entry of this same call from before a restart, or None if it must run.

        Handed out once: a server that reuses ids sends the same id again for a new
        call, and a polling tool must then run.
        """
        if not tool_call_id:
            return None
        sent_id = str(tool_call_id)
        fingerprint = self._fingerprint(function_name, arguments)
        with self._lock:
            # A later call under a reused id was journalled as "<id>-<seq>";
            # an entry under the id itself comes first.
            reused = [
                key for key in self._journalled_results
                if key.startswith(f"{sent_id}-") and key[len(sent_id) + 1:].isdigit()
            ]
            for key in (sent_id, *reused):
                entry = self._journalled_results.get(key)
                if entry is not None and entry[0] == fingerprint:
                    return self._journalled_results.pop(key)
        return None

    def _is_inflight_call(
        self,
        function_name: str,
        arguments: Dict[str, Any],
        tool_call_id: Optional[str],
    ) -> bool:
        """Whether this call was in-flight (journalled, no result) at the crash.

        Only meaningful while replaying: such calls have a recorded ``tool_call``
        but no ``tool_result``, so re-driving the loop would re-execute their
        side effect. Completed calls (already have a result) are replayed
        upstream and never reach this check.
        """
        if not self.replaying:
            return False
        call_id = str(tool_call_id) if tool_call_id is not None else None
        # Match by (call_id, function_name) intentionally without arguments:
        # fail closed if a resumed model rewords arguments on an interrupted call id.
        if call_id and self._inflight_names_by_call_id.get(call_id) == function_name:
            return True
        return self._fingerprint(function_name, arguments) in (
            self._inflight_names_by_fingerprint
        )

    @staticmethod
    def _not_safely_resumable_result(function_name: str) -> Dict[str, Any]:
        """Typed, operator-visible outcome for a gated in-flight effectful tool."""
        return {
            "error": (
                f"Tool '{function_name}' was in-flight when the durable run "
                "crashed and is not declared restart_safe; its outcome could not "
                "be confirmed. It was not re-executed on resume to avoid a "
                "duplicate side effect. Reconcile the external action manually "
                "or mark the tool @tool(restart_safe=True) if it is idempotent."
            ),
            "error_type": "NotSafelyResumable",
            "not_safely_resumable": True,
            "restart_safe": False,
        }

    def _settle_unsafe_inflight_calls(self, execute_tool_fn: Optional[Callable]) -> None:
        """Give each call the crash cut off an outcome, unless it is safe to repeat.

        The model writes its arguments anew on resume, so matching them later is
        not enough: a reworded ``send_email`` would go out again. With the outcome
        in the history the model knows that the call was made.
        """
        with self._lock:
            for call_id, pending in list(self._pending_by_call_id.items()):
                seq, _call_id, args, _key = pending
                name = self._inflight_names_by_call_id[call_id]
                if _is_restart_safe(name, execute_tool_fn):
                    continue
                call = self._replay[(seq, KIND_TOOL_CALL)]
                iteration = call.get("iteration_index")
                # Legacy call records lack round membership. Preserve their
                # recorded count rather than guessing from adjacent call IDs.
                if type(iteration) is int and iteration >= 0:
                    # The original round was consumed before this tool began.
                    # Count it first so a second interruption cannot lose it.
                    self._record_iteration(iteration)
                result = self._not_safely_resumable_result(name)
                payload = {"tool_call_id": call_id, "result": result}
                self.journal.append(
                    JournalEvent(self.run_id, seq, KIND_TOOL_RESULT, payload)
                )
                self._journalled_results[call_id] = (self._fingerprint(name, args), result)
                self._replay[(seq, KIND_TOOL_RESULT)] = payload
                del self._pending_by_call_id[call_id]
                self._pending_by_fingerprint.pop(self._fingerprint(name, args), None)
            self._iteration_offset = max(self._recorded_iterations, default=-1) + 1

    def prepare_stream_fallback(self) -> None:
        """Let fallback chat restore the journal into its new request history."""
        with self._lock:
            self._restored = False

    def restore_messages(
        self,
        messages: List[Dict[str, Any]],
        execute_tool_fn: Optional[Callable] = None,
    ) -> List[Dict[str, Any]]:
        """Append decision/result pairs once, before the next model call.

        ``execute_tool_fn`` is the agent's executor, which knows the agent's own
        ``restart_safe`` declarations.
        """
        if not self.replaying or self._restored:
            return messages
        self._settle_unsafe_inflight_calls(execute_tool_fn)

        existing_ids = set()
        for message in messages:
            for tool_call in message.get("tool_calls") or []:
                if isinstance(tool_call, dict) and tool_call.get("id"):
                    existing_ids.add(str(tool_call["id"]))

        for seq in sorted({key[0] for key in self._replay}):
            decision = self._replay.get((seq, KIND_MODEL_DECISION))
            result = self._replay.get((seq, KIND_TOOL_RESULT))
            if not decision or result is None:
                continue
            message = decision.get("message")
            tool_call_id = result.get("tool_call_id")
            if not isinstance(message, dict) or not tool_call_id:
                continue
            if str(tool_call_id) in existing_ids:
                continue
            messages.append(_json_safe(message))
            from ..tools.result_encoding import serialize_tool_result
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tool_call_id),
                    "content": serialize_tool_result(result.get("result")),
                }
            )
            existing_ids.add(str(tool_call_id))

        self._restored = True
        return messages

    def _allocate_step(
        self,
        function_name: str,
        arguments: Dict[str, Any],
        tool_call_id: Optional[str],
        iteration_index: Optional[int],
    ) -> Tuple[int, str, str]:
        with self._lock:
            requested_call_id = str(tool_call_id) if tool_call_id is not None else None
            pending = None
            if self._inflight_names_by_call_id.get(requested_call_id) == function_name:
                pending = self._pending_by_call_id.pop(requested_call_id, None)
            fingerprint = self._fingerprint(function_name, arguments)
            if pending is None and self.replaying:
                pending = self._pending_by_fingerprint.pop(fingerprint, None)
            if pending is not None:
                seq, call_id, _args, idempotency_key = pending
                self._pending_by_call_id.pop(call_id, None)
                self._pending_by_fingerprint.pop(fingerprint, None)
                return seq, call_id, idempotency_key

            seq = self._next_seq
            self._next_seq += 1
            call_id = str(tool_call_id or f"{self.run_id}-tool-{seq}")
            if call_id in self._used_call_ids:  # one id for each call, or a resume mixes them up
                call_id = f"{call_id}-{seq}"
            self._used_call_ids.add(call_id)
            idempotency_key = repeat_key(
                function_name, arguments, lambda: f"{self.run_id}:{seq}:{function_name}")
            safe_arguments = _json_safe(arguments)
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": function_name,
                            "arguments": json.dumps(safe_arguments),
                        },
                    }
                ],
            }
            self.journal.append(
                JournalEvent(
                    self.run_id,
                    seq,
                    KIND_MODEL_DECISION,
                    {"message": message},
                )
            )
            call = {
                "name": function_name,
                "args": safe_arguments,
                "tool_call_id": call_id,
                "idempotency_key": idempotency_key,
            }
            if iteration_index is not None:
                call["iteration_index"] = self._iteration_offset + int(iteration_index)
            self.journal.append(JournalEvent(self.run_id, seq, KIND_TOOL_CALL, call))
            return seq, call_id, idempotency_key

    def _record_iteration(self, index: int) -> None:
        if index not in self._recorded_iterations:
            self.journal.append(
                JournalEvent(self.run_id, index, KIND_ITERATION, {"index": index})
            )
            self._recorded_iterations.add(index)

    def _record_result(
        self,
        seq: int,
        tool_call_id: str,
        result: Any,
        iteration_index: Optional[int],
    ) -> Any:
        # Journal what the model reads: a resumed run then sends the same content.
        from ..tools.result_encoding import serialize_tool_result
        safe_result = None if result is None else json.loads(serialize_tool_result(result))
        payload = {"tool_call_id": tool_call_id, "result": safe_result}
        if isinstance(result, dict):
            from .tool_execution import _TruncatedToolError

            if isinstance(result, _TruncatedToolError) and result.get("error") == result.error_preview:
                payload["truncated_error_type"] = result.original_error_type
        with self._lock:
            self.journal.append(JournalEvent(self.run_id, seq, KIND_TOOL_RESULT, payload))
            if iteration_index is None:
                global_iteration = max(self._recorded_iterations, default=-1) + 1
            else:
                global_iteration = self._iteration_offset + int(iteration_index)
            self._record_iteration(global_iteration)
            # As the tool gave it, so the loop treats it as on any other run, unless it now reads
            # differently from the journal: a value that can be read once, or one written as null.
            if serialize_tool_result(result) != serialize_tool_result(safe_result):
                result = safe_result
            self._replay[(seq, KIND_TOOL_RESULT)] = payload
        return result

    def _record_terminal_failure(
        self,
        seq: int,
        tool_call_id: str,
        error: ToolExecutionError,
        iteration_index: Optional[int],
    ) -> None:
        """Persist a fatal tool outcome and make the run non-resumable."""
        self._record_result(
            seq,
            tool_call_id,
            {
                "error": str(error),
                "error_type": type(error).__name__,
                "is_retryable": bool(error.is_retryable),
                "terminal": True,
            },
            iteration_index,
        )
        self.finalize("failed")

    def record_verification(self, payloads: List[Dict[str, Any]]) -> None:
        """Append verification-gate results as durable ``verification`` events.

        Each payload gets its own fresh ``seq`` so the events append cleanly
        alongside the tool-call cursor without colliding on ``(run_id, seq,
        kind)``. Best-effort: journalling never raises into the gate.
        """
        if self._closed:
            return
        with self._lock:
            for payload in payloads:
                seq = self._next_seq
                self._next_seq += 1
                try:
                    self.journal.append(
                        JournalEvent(self.run_id, seq, KIND_VERIFICATION, payload)
                    )
                except Exception:  # pragma: no cover - journalling is best-effort
                    logger.debug(
                        "Could not journal verification event for run %s (seq %s)",
                        self.run_id, seq, exc_info=True,
                    )

    def wrap_sync(self, execute_tool_fn: Optional[Callable]) -> Optional[Callable]:
        if execute_tool_fn is None:
            return None

        def execute(function_name, arguments, tool_call_id=None, **kwargs):
            iteration_index = kwargs.pop("_durable_iteration_index", None)
            journalled = self._journalled_result(function_name, arguments, tool_call_id)
            if journalled is not None:
                return journalled[1]
            gate_inflight = self._is_inflight_call(
                function_name, arguments, tool_call_id
            ) and not _is_restart_safe(function_name, execute_tool_fn)
            seq, call_id, idempotency_key = self._allocate_step(
                function_name, arguments, tool_call_id, iteration_index
            )
            if gate_inflight:
                return self._record_result(
                    seq,
                    call_id,
                    self._not_safely_resumable_result(function_name),
                    iteration_index,
                )
            token = _active_idempotency_key.set(idempotency_key)
            try:
                call_kwargs = dict(kwargs)
                call_kwargs["tool_call_id"] = tool_call_id
                if _accepts_idempotency_key(execute_tool_fn):
                    call_kwargs["idempotency_key"] = idempotency_key
                result = execute_tool_fn(function_name, arguments, **call_kwargs)
            except ToolExecutionError as exc:
                if not exc.is_retryable:
                    self._record_terminal_failure(
                        seq, call_id, exc, iteration_index
                    )
                raise
            except Exception as exc:
                result = {"error": str(exc) or type(exc).__name__}
            finally:
                _active_idempotency_key.reset(token)
            return self._record_result(seq, call_id, result, iteration_index)

        return execute

    def wrap_async(self, execute_tool_fn: Optional[Callable]) -> Optional[Callable]:
        if execute_tool_fn is None:
            return None

        async def execute(function_name, arguments, tool_call_id=None, **kwargs):
            iteration_index = kwargs.pop("_durable_iteration_index", None)
            journalled = self._journalled_result(function_name, arguments, tool_call_id)
            if journalled is not None:
                return journalled[1]
            gate_inflight = self._is_inflight_call(
                function_name, arguments, tool_call_id
            ) and not _is_restart_safe(function_name, execute_tool_fn)
            seq, call_id, idempotency_key = await asyncio.to_thread(
                self._allocate_step, function_name, arguments, tool_call_id, iteration_index
            )
            if gate_inflight:
                return await asyncio.to_thread(
                    self._record_result,
                    seq,
                    call_id,
                    self._not_safely_resumable_result(function_name),
                    iteration_index,
                )
            token = _active_idempotency_key.set(idempotency_key)
            try:
                call_kwargs = dict(kwargs)
                call_kwargs["tool_call_id"] = tool_call_id
                if _accepts_idempotency_key(execute_tool_fn):
                    call_kwargs["idempotency_key"] = idempotency_key
                result = execute_tool_fn(function_name, arguments, **call_kwargs)
                if inspect.isawaitable(result):
                    result = await result
            except ToolExecutionError as exc:
                if not exc.is_retryable:
                    await asyncio.to_thread(
                        self._record_terminal_failure,
                        seq,
                        call_id,
                        exc,
                        iteration_index,
                    )
                raise
            except Exception as exc:
                result = {"error": str(exc) or type(exc).__name__}
            finally:
                _active_idempotency_key.reset(token)
            return await asyncio.to_thread(
                self._record_result, seq, call_id, result, iteration_index
            )

        return execute

    def finalize(self, outcome: str = "succeeded") -> None:
        if not self._closed:
            self.journal.close_run(self.run_id, outcome)
            self._closed = True

    def close(self) -> None:
        self.journal.close()

    async def arestore_messages(
        self,
        messages: List[Dict[str, Any]],
        execute_tool_fn: Optional[Callable] = None,
    ) -> List[Dict[str, Any]]:
        return await asyncio.to_thread(self.restore_messages, messages, execute_tool_fn)

    async def afinalize(self, outcome: str = "succeeded") -> None:
        await asyncio.to_thread(self.finalize, outcome)

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)


def begin_durable_run(agent: Any, prompt: str):
    """Create and activate a context, or return ``(None, None)`` when disabled."""
    execution = getattr(agent, "execution", None)
    if execution is None or not getattr(execution, "durable", False):
        return None, None
    if _active_durable_run.get() is not None:
        return None, None

    context = _open_durable_run(agent, prompt)
    token = _active_durable_run.set(context)
    return context, token


def _open_durable_run(agent: Any, prompt: str) -> DurableRunContext:
    """Open journal state without mutating the caller's ContextVar."""
    execution = agent.execution

    journal = RunJournal(getattr(execution, "journal_path", None))
    resume_run_id = getattr(execution, "resume_run_id", None)
    replaying = bool(resume_run_id)
    run_id = str(resume_run_id or uuid4())

    if replaying:
        metadata = journal.run_meta(run_id)
        if metadata is None:
            journal.close()
            raise ValueError(f"Cannot resume unknown durable run {run_id!r}")
        if metadata.status != "running":
            journal.close()
            raise ValueError(
                f"Cannot resume terminal durable run {run_id!r} "
                f"(status={metadata.status!r})"
            )
        if metadata.task and metadata.task != prompt:
            journal.close()
            raise ValueError(
                "Resume prompt does not match the prompt recorded for durable "
                f"run {run_id!r}; resume with RunJournal.run_meta(run_id).task "
                "(resuming autonomous/goal loops by run id is not supported)"
            )

    journal.open_run(
        run_id,
        agent=getattr(agent, "name", ""),
        task=prompt,
        metadata={"version": 1, "explicit_resume": replaying},
    )
    context = DurableRunContext(journal, run_id, replaying=replaying)
    agent._last_durable_run_id = run_id
    return context


async def abegin_durable_run(agent: Any, prompt: str):
    """Async durable-run creation with all SQLite I/O off the event loop."""
    execution = getattr(agent, "execution", None)
    if execution is None or not getattr(execution, "durable", False):
        return None, None
    if _active_durable_run.get() is not None:
        return None, None
    context = await asyncio.to_thread(_open_durable_run, agent, prompt)
    token = _active_durable_run.set(context)
    return context, token


def end_durable_run(token) -> None:
    if token is not None:
        _active_durable_run.reset(token)


@contextlib.contextmanager
def bind_durable_run(context: DurableRunContext):
    """Make ``context`` the active run within this block."""
    token = _active_durable_run.set(context)
    try:
        yield
    finally:
        _active_durable_run.reset(token)


def get_durable_run() -> Optional[DurableRunContext]:
    return _active_durable_run.get()


def get_durable_idempotency_key() -> Optional[str]:
    """Return the stable key for the currently executing durable tool call."""
    return _active_idempotency_key.get()
