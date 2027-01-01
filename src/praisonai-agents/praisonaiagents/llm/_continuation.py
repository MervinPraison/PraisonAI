"""Bounded auto-continuation for responses cut off by the output-token limit.

When a final (no tool calls) assistant message stops with
``finish_reason == "length"``, the turn loop re-prompts the model to continue
and stitches the pieces into one message, up to a small cap. Past the cap the
existing ``length_truncated`` outcome is surfaced unchanged.

``max_tokens`` limits each call. Disable continuation with
``ExecutionConfig(output_continuation=False)``.
"""

import re
import warnings
from typing import Any, Callable, Dict, Iterator, List, Optional

CONTINUE_PROMPT = (
    "Your previous response was cut off by the output token limit. "
    "Continue exactly where you left off. Do not repeat anything you already "
    "wrote and do not add any preamble."
)

DEFAULT_MAX_CONTINUATIONS = 3


class OutputContinuation:
    """Per-turn continuation state. ``setting``: True/None=default cap, False/0=off, int=cap."""

    __slots__ = ("client", "prefix", "remaining", "text")

    def __init__(self, setting: Any = True) -> None:
        self.client = self.prefix = None
        if setting is None or setting is True:
            self.remaining = DEFAULT_MAX_CONTINUATIONS
        elif setting is False:
            self.remaining = 0
        else:
            self.remaining = max(0, int(setting))
        self.text = ""

    def take(self, messages: list[dict[str, Any]], partial: str | None, truncated: bool, *, prefill=False) -> bool:
        """Queue a continuation request for a length-truncated ``partial``.

        Appends the partial assistant turn and, unless prefilling, a continue prompt to
        ``messages`` and returns True, or returns False (no-op) when not
        truncated, empty, or the cap is exhausted.
        """
        if not truncated or not partial or self.remaining <= 0:
            return False
        if not self.text:
            warnings.warn(
                "Answer cut off by the output-token limit; auto-continuing "
                f"(up to {self.remaining} more calls). max_tokens limits each call. "
                "Set ExecutionConfig(output_continuation=False) to disable continuation.",
                stacklevel=2,
            )
        self.remaining -= 1
        self.text += partial
        if self.prefix and messages and messages[-1] == self.prefix:
            partial = messages.pop()["content"] + partial
        messages.append({"role": "assistant", "content": partial})
        endpoint = getattr(self.client, "_prefill_base_url", None)
        enabled = prefill and endpoint and endpoint == str(self.client.base_url or "").strip().rstrip("/")
        if enabled and re.sub(r"(?is)<think(?:ing)?>.*?(?:</think(?:ing)?>|$)", "", partial).strip():
            self.prefix = messages[-1].copy()
        else:
            self.prefix = None
            messages.append({"role": "user", "content": CONTINUE_PROMPT})
        return True

    def finish_tool_turn(self, messages=None, assistant=None):
        """Streams already collect all chunks. In the tool loop, fold the open prefix into the call."""
        if self.prefix and messages and messages[-1] == self.prefix:
            assistant.content = messages.pop()["content"] + (assistant.content or "")
        self.prefix, self.text = None, ""

    def prepare(self, params, messages):
        """Apply flags only to an intact assistant prefix after hooks have run."""
        if self.prefix:
            tail = params["messages"][-1] if params.get("messages") else {}
            if tail == self.prefix:
                body = dict(params.get("extra_body") or {}, continue_final_message=True, add_generation_prompt=False)
                return dict(params, extra_body=body)
            self.prefix = None
            if tail.get("role") == "assistant" and not tail.get("tool_calls"):
                self._prompt(params, messages)
        return params

    def _prompt(self, params, messages):
        messages.append({"role": "user", "content": CONTINUE_PROMPT})
        if params["messages"] is not messages:  # mutate middleware copy in place so outer fallbacks see it
            params["messages"].append(messages[-1])

    def retry_with_prompt(self, error, params, messages):
        from .error_classifier import _extract_status_code, _refine_ambiguous_category

        if not self.prefix or _extract_status_code(error) not in (400, 422):
            return False
        detail = f"{error} {getattr(error, 'body', '')} {getattr(error, 'code', '')}".lower().strip()
        unrelated = r"context.(length|size|overflow|window)|rate.limit|invalid.model|model.not.found|server.error"
        rejection = (
            r"""(?:continue_final_message|add_generation_prompt)\b(?!['"]?\s*:\s*(?:true|false))|"""
            r"assistant prefill|trailing assistant message|last message (?:role|must (?:be|have)|cannot be)|"
            r"(?:unknown|extra|unsupported) (?:parameter|field)s?(?: not permitted)?(?:[.'\"]|$)"
        )
        cleaned = re.sub(r"\bextra_forbidden\b", "", str(error), flags=re.IGNORECASE)
        probe = Exception(f"{type(error).__name__} {cleaned}")
        if _refine_ambiguous_category(probe) or re.search(unrelated, detail) or not re.search(rejection, detail):
            raise error  # Unrelated 400/422 errors must also bypass follow-up backoff.
        self.client._prefill_base_url = self.prefix = None
        self._prompt(params, messages)
        return True

    def stitch(self, text: Optional[str]) -> Optional[str]:
        """Prefix earlier truncated pieces onto the final ``text``."""
        if not self.text:
            return text
        return self.text + (text or "")


_classify_finish_reason = None


def _get_classify_finish_reason():
    """Lazily resolve and cache ``classify_finish_reason`` without import-time coupling."""
    global _classify_finish_reason
    fn = _classify_finish_reason
    if fn is None:
        from ..agent.run_outcome import classify_finish_reason as fn
        _classify_finish_reason = fn
    return fn


def is_cut(chunk_or_response: Any) -> bool:
    """True when a chat response, or the last chunk of a stream, says that the token limit cut it."""
    choices = getattr(chunk_or_response, "choices", None)
    if not choices:
        return False
    finish_reason = getattr(choices[0], "finish_reason", None)
    if not finish_reason:
        return False
    return _get_classify_finish_reason()(finish_reason) == "length_truncated"


def continue_cut_stream(
    stream: Any, messages: List[Dict[str, Any]], continuation: OutputContinuation,
    send: Callable[[List[Dict[str, Any]]], Any], close: Callable[[Any], None],
    calls_in_text: Optional[Callable[[str], Any]] = None,
) -> Iterator[Any]:
    """Yield the chunks of ``stream``, then those of its continuations while the token limit cuts the answer.

    The reader sees one long stream. ``send(messages)`` opens the next one, or returns None to
    stop. ``close(stream)`` must not raise. An answer that calls a tool is never continued;
    ``calls_in_text(text)`` finds complete written calls in the reply so far.
    """
    if continuation.remaining <= 0:
        try:
            yield from stream
        finally:
            close(stream)
        return
    copied_messages: Optional[List[Dict[str, Any]]] = None
    reply_parts = []
    while True:
        text, cut, calls_tool = [], False, False
        try:
            for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if choices:
                    choice0 = choices[0]
                    delta = choice0.delta
                    content = getattr(delta, "content", None)
                    if content:
                        text.append(content)
                    if not calls_tool and getattr(delta, "tool_calls", None):
                        calls_tool = True
                    if not cut:
                        finish_reason = getattr(choice0, "finish_reason", None)
                        if finish_reason and _get_classify_finish_reason()(finish_reason) == "length_truncated":
                            cut = True
                yield chunk
        finally:
            close(stream)
        if not cut or calls_tool:
            return
        answer = "".join(text)
        if not answer:
            return
        if calls_in_text is not None:
            reply_parts.append(answer)
            if calls_in_text("".join(reply_parts)):
                return
        if copied_messages is None:
            copied_messages = list(messages)
        if not continuation.take(copied_messages, answer, True, prefill=finish_reason == "length"):
            return
        stream = send(copied_messages)
        if stream is None:
            return


def is_structured(response_format: Any) -> bool:
    """True when ``response_format`` enforces JSON/schema output (stitching would break it)."""
    if isinstance(response_format, dict):
        return response_format.get("type", "text") != "text"
    return bool(response_format)
