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


def is_cut(chunk_or_response: Any) -> bool:
    """True when a chat response, or the last chunk of a stream, says that the token limit cut it."""
    from ..agent.run_outcome import classify_finish_reason
    choices = getattr(chunk_or_response, "choices", None)
    return bool(choices) and classify_finish_reason(
        getattr(choices[0], "finish_reason", None)) == "length_truncated"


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
    messages = list(messages)
    reply_parts = []
    while True:
        text, cut, calls_tool = [], False, False
        try:
            for chunk in stream:
                if getattr(chunk, "choices", None):
                    delta = chunk.choices[0].delta
                    if getattr(delta, "content", None):
                        text.append(delta.content)
                    calls_tool = calls_tool or bool(getattr(delta, "tool_calls", None))
                    cut = cut or is_cut(chunk)
                yield chunk
        finally:
            close(stream)
        answer = "".join(text)
        if cut and not calls_tool and calls_in_text is not None:
            reply_parts.append(answer)
            calls_tool = bool(calls_in_text("".join(reply_parts)))
        if not continuation.take(messages, answer, cut and not calls_tool):
            return
        stream = send(messages)
        if stream is None:
            return


def is_structured(response_format: Any) -> bool:
    """True when ``response_format`` enforces JSON/schema output (stitching would break it)."""
    if isinstance(response_format, dict):
        return response_format.get("type", "text") != "text"
    return bool(response_format)
