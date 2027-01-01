"""Bounded auto-continuation for responses cut off by the output-token limit.

When a final (no tool calls) assistant message stops with
``finish_reason == "length"``, the turn loop re-prompts the model to continue
and stitches the pieces into one message, up to a small cap. Past the cap the
existing ``length_truncated`` outcome is surfaced unchanged.

``max_tokens`` limits each call. Disable continuation with
``ExecutionConfig(output_continuation=False)``.
"""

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

    __slots__ = ("remaining", "text")

    def __init__(self, setting: Any = True) -> None:
        if setting is None or setting is True:
            self.remaining = DEFAULT_MAX_CONTINUATIONS
        elif setting is False:
            self.remaining = 0
        else:
            self.remaining = max(0, int(setting))
        self.text = ""

    def take(self, messages: List[Dict[str, Any]], partial: Optional[str], truncated: bool) -> bool:
        """Queue a continuation request for a length-truncated ``partial``.

        Appends the partial assistant turn plus a continue prompt to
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
        messages.append({"role": "assistant", "content": partial})
        messages.append({"role": "user", "content": CONTINUE_PROMPT})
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
        if not continuation.take(copied_messages, answer, True):
            return
        stream = send(copied_messages)
        if stream is None:
            return


def is_structured(response_format: Any) -> bool:
    """True when ``response_format`` enforces JSON/schema output (stitching would break it)."""
    if isinstance(response_format, dict):
        return response_format.get("type", "text") != "text"
    return bool(response_format)
