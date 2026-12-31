"""
Guardrail chain implementation for composable validation.

This module provides concrete implementation of guardrail chaining,
separated from the protocol definitions for clean architecture.
"""
import inspect
from typing import List, Dict, Any, Optional, Tuple
from .guardrail_result import GuardrailResult
from .protocols import GuardrailProtocol, is_guardrail_object
from .retry import GuardrailRetry


class _AnswerText(str):
    """The text a plain function gets, with ``.raw`` as on the TaskOutput an Agent hands it."""

    raw = property(str)


def _read_verdict(outcome: Any, content: Any) -> Tuple[bool, Any]:
    """``(ok, content or error)`` from any form a guardrail may return, a coroutine included.

    Text stays text: a verdict without a text of its own keeps ``content``.
    """
    if inspect.isawaitable(outcome):
        from ..utils.async_bridge import run_coroutine_from_any_context
        outcome = run_coroutine_from_any_context(outcome)
    if not isinstance(outcome, GuardrailResult):
        outcome = GuardrailResult.from_tuple(outcome)
    if not outcome.success:
        return False, outcome.error
    value = getattr(outcome.result, "raw", outcome.result)
    if isinstance(value, str):
        return True, str(value)
    return True, content if value is None or isinstance(content, str) else value


def _read_tool_verdict(outcome: Any, value: Any, keep_on_none: bool = False) -> Tuple[bool, Any, str]:
    """``(ok, value to thread on, denial reason)`` from any form a tool guardrail may return.

    The tool directions read a verdict exactly as ``_read_verdict`` reads one
    for input/output -- a ``(ok, value)`` tuple, a bare bool, a
    ``GuardrailResult``, a returned ``GuardrailRetry``, any of them awaited --
    so an explicit denial is a denial, never an unpacking error for
    ``fail_open`` to wave through. A tuple success is an explicit rewrite and
    threads verbatim, ``None``/``""``/``{}`` included, unless ``keep_on_none``
    applies that scope's ``(True, None)``-means-unchanged convention (the
    per-tool chain, and the arguments direction, where ``None`` is not a
    dict of arguments). A success carrying no value at all -- a bare
    ``True``, a ``GuardrailResult`` whose ``result`` is ``None`` -- keeps
    ``value``. The reason is only the text the author gave; a denial echoing
    the arguments back has none. Anything unreadable raises, for the caller
    to settle by ``fail_open`` like any other guardrail error.
    """
    if inspect.isawaitable(outcome):
        from ..utils.async_bridge import run_coroutine_from_any_context
        outcome = run_coroutine_from_any_context(outcome)
    if isinstance(outcome, GuardrailRetry):
        return False, value, outcome.feedback
    if isinstance(outcome, GuardrailResult):
        if outcome.success:
            return True, value if outcome.result is None else outcome.result, ""
        return False, value, outcome.error or ""
    if isinstance(outcome, bool):
        return outcome, value, ""
    if isinstance(outcome, (str, bytes, dict)):
        raise TypeError(f"guardrail returned {type(outcome).__name__}; expected a verdict")
    ok, data = outcome
    if ok:
        return True, value if data is None and keep_on_none else data, ""
    return False, value, data if isinstance(data, str) else ""


def run_output_function(fn: Any, content: Any) -> Tuple[bool, Any]:
    """Check ``content`` with a plain ``fn(output)``, as ``Agent(guardrails=fn)`` does."""
    return _read_verdict(fn(_AnswerText(content) if isinstance(content, str) else content), content)


def is_plain_function(guardrail: Any) -> bool:
    """Whether ``guardrail`` is a callable check without any of the protocol's methods."""
    return callable(guardrail) and not isinstance(guardrail, type) and not is_guardrail_object(guardrail)


class GuardrailChain:
    """
    Composable chain of guardrails that can validate in sequence.

    A member may also be a plain function: it checks the output, and takes and
    returns what a function given to ``Agent(guardrails=...)`` does.
    
    Supports short-circuit evaluation (stops at first failure) and
    fail-closed behavior by default.
    
    Example:
        ```python
        chain = GuardrailChain([
            ProfanityFilter(),
            SchemaValidator(my_schema), 
            PermissionPolicy(allowed_tools)
        ])
        
        is_valid, result = chain.validate_input("Hello world")
        ```
    """
    
    def __init__(self, guardrails: List[GuardrailProtocol], fail_open: bool = False):
        """
        Initialize guardrail chain.
        
        Args:
            guardrails: List of guardrail implementations
            fail_open: If True, failures in guardrail execution allow through (unsafe)
                      If False, failures in guardrail execution block content (safe)
        """
        self.guardrails = guardrails
        self.fail_open = fail_open
        
    def __call__(self, task_output) -> Tuple[bool, Any]:
        """Validate an Agent/Task output through the chain's output guardrails.

        Makes ``GuardrailChain`` directly usable as ``Agent(guardrails=chain)``:
        the Agent's guardrail runner calls the guardrail with a single
        ``TaskOutput`` (or plain string) and expects a ``(success, result)``
        tuple. Takes exactly one positional parameter so it passes the Agent's
        guardrail signature validation. On success the original ``task_output``
        is passed through so the downstream pipeline keeps its object, unless a
        guardrail rewrote the text (e.g. redaction), in which case the rewritten
        string is returned; on failure the error message is returned
        (fail-closed by default).
        """
        raw_text = task_output if isinstance(task_output, str) else getattr(task_output, "raw", str(task_output))
        is_valid, result = self.validate_output(raw_text)
        if is_valid:
            if isinstance(result, str) and result != raw_text:
                return True, result
            return True, task_output
        return False, result

    def validate_input(self, content: str, **kwargs) -> Tuple[bool, str]:
        """Validate input through all guardrails."""
        return self._validate_through_chain("validate_input", content, **kwargs)
        
    def validate_output(self, content: str, **kwargs) -> Tuple[bool, str]:
        """Validate output through all guardrails."""
        return self._validate_through_chain("validate_output", content, **kwargs)
        
    def validate_tool_call(self, tool_name: str, arguments: Dict[str, Any], **kwargs) -> Tuple[bool, Dict[str, Any]]:
        """Validate tool call through all guardrails."""
        return self._validate_tool_direction("validate_tool_call", tool_name, arguments, **kwargs)

    def validate_tool_result(self, tool_name: str, result: Any, **kwargs) -> Tuple[bool, Any]:
        """Validate a tool result through all guardrails (fail-closed)."""
        return self._validate_tool_direction("validate_tool_result", tool_name, result, **kwargs)

    def _validate_tool_direction(self, method_name: str, tool_name: str, value: Any, **kwargs) -> Tuple[bool, Any]:
        """Thread ``value`` through every member's tool verdict, async ones included.

        A member may be ``async def`` here just as for input/output, and an
        explicit denial in any verdict form -- bare ``False``, a
        ``GuardrailResult``, a ``GuardrailRetry`` returned or raised -- is
        honoured whatever ``fail_open`` says, the same discipline
        ``_validate_through_chain`` and the per-tool chain apply. Only an
        unexpected error (or an unreadable verdict) follows ``fail_open``.
        """
        for guardrail in self.guardrails:
            method = getattr(guardrail, method_name, None)
            if method is None:
                continue
            try:
                is_valid, processed, _reason = _read_tool_verdict(
                    method(tool_name, value, **kwargs), value,
                    keep_on_none=method_name == "validate_tool_call")
            except GuardrailRetry:
                return False, value
            except Exception:
                if not self.fail_open:
                    return False, value  # Fail closed on error
                continue
            if not is_valid:
                return False, value  # Failed validation
            value = processed  # Update with processing (e.g. redaction)
        return True, value

    def _validate_through_chain(self, method_name: str, content: str, **kwargs) -> Tuple[bool, str]:
        """Internal helper to validate content through the guardrail chain."""
        for guardrail in self.guardrails:
            as_function = method_name == "validate_output" and is_plain_function(guardrail)
            if as_function or hasattr(guardrail, method_name):
                try:
                    if as_function:
                        is_valid, processed_content = run_output_function(guardrail, content)
                    else:
                        method = getattr(guardrail, method_name)
                        is_valid, processed_content = _read_verdict(method(content, **kwargs), content)
                    if not is_valid:
                        return False, processed_content  # Failed validation
                    content = processed_content  # Update content with processing
                except GuardrailRetry as e:
                    # Deliberate "not acceptable, here is why" signal: surface the
                    # author's message verbatim so it can be handed to the model,
                    # instead of burying it under the generic error wrapper below.
                    return False, e.feedback
                except Exception as e:
                    if not self.fail_open:
                        return False, f"Guardrail error: {str(e)}"  # Fail closed on error
                        
        return True, content


def checks_output(guardrail: Any) -> bool:
    """Whether a guardrail checks the output. A chain does if it has members and each of them does."""
    if isinstance(guardrail, GuardrailChain):
        return bool(guardrail.guardrails) and all(checks_output(g) for g in guardrail.guardrails)
    return is_plain_function(guardrail) or callable(getattr(guardrail, "validate_output", None))


def chain_guardrail_objects(value: Any) -> Optional[GuardrailChain]:
    """The callable chain for a guardrail object or a list of them; None for any other value."""
    if is_guardrail_object(value):
        return GuardrailChain([value])
    if not isinstance(value, (list, tuple)) or not any(is_guardrail_object(g) for g in value):
        return None
    bad = [type(g).__name__ for g in value if not is_guardrail_object(g)]
    if bad:
        raise TypeError(
            f"guardrails=[...] may not mix guardrail objects with {bad}. Every item must implement "
            "validate_input/validate_output/validate_tool_call."
        )
    return GuardrailChain(list(value))
