"""
Unified Execution Mixin - deprecated shim retained for Issue #2644.

.. deprecated::
    UnifiedExecutionMixin's *public* methods (``unified_chat``, ``unified_achat``,
    ``unified_execute_tool``/``_async``, ``_unified_chat_impl``) are unused by
    production code and scheduled for removal (Issue #2644). These public methods
    emit a ``DeprecationWarning`` during the deprecation window and delegate to
    ``Agent.chat()`` / ``Agent.achat()`` / ``Agent.execute_tool_async()`` so
    callers get full tool execution, conversation history, hooks, and guardrails
    without duplicating the chat loop.

    NOTE: The event-loop bridge previously defined here as
    ``_run_async_in_sync_context`` **is** live production code (the sync
    tool-calling path in ``tool_execution.py`` depends on it). It has been
    relocated to the stable ``async_safety.run_async_in_sync_context`` so that
    removing this deprecated mixin from the MRO is a true no-op. The method here
    is now only a thin shim kept for the deprecated public methods above.
"""

import inspect
import warnings
from typing import Any, Dict, Optional, Tuple

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

_DEPRECATION_MESSAGE = (
    "UnifiedExecutionMixin is unused and scheduled for removal (Issue #2644); "
    "no production path calls its methods. Use Agent.chat() / Agent.achat() / "
    "Agent.execute_tool() instead."
)


_NO_RUNTIME = object()

_CHAT_POSITIONAL_PARAMS: Tuple[str, ...] = (
    "prompt",
    "temperature",
    "tools",
    "output_json",
    "output_pydantic",
    "reasoning_steps",
    "stream",
    "task_name",
    "task_description",
    "task_id",
    "config",
    "force_retrieval",
    "skip_retrieval",
    "attachments",
    "tool_choice",
    "seed",
    "cancel_token",
)


def _warn_deprecated() -> None:
    """Emit a DeprecationWarning for the unused UnifiedExecutionMixin public API."""
    warnings.warn(_DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=3)


class UnifiedExecutionMixin:
    """
    Deprecated mixin delegating unified entry points to ``chat`` / ``achat``.

    .. deprecated::
        Unused and scheduled for removal (Issue #2644). Its public methods emit a
        ``DeprecationWarning``. Use ``Agent.chat()`` / ``Agent.achat()`` /
        ``Agent.execute_tool()`` instead.
    """

    @classmethod
    def _chat_positional_param_names(cls) -> Tuple[str, ...]:
        """Return positional parameter names of ``chat()`` excluding ``self``."""
        chat_fn = getattr(cls, "chat", None)
        if callable(chat_fn):
            params = [
                p.name
                for p in inspect.signature(chat_fn).parameters.values()
                if p.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            if params and params[0] == "self":
                params = params[1:]
            if params:
                return tuple(params)
        return _CHAT_POSITIONAL_PARAMS

    async def _try_chat_via_runtime(self, *args: Any, **kwargs: Any) -> Any:
        """Resolve and execute a turn via a configured runtime, or return ``_NO_RUNTIME``."""
        runtime_instance = await self._resolve_turn_runtime()
        if runtime_instance is not None:
            call_kwargs = dict(kwargs)
            if args:
                if "prompt" in call_kwargs:
                    raise TypeError("chat() got multiple values for argument 'prompt'")
                # Existing runtimes take the first positional argument as the prompt,
                # even when a subclass names that argument differently in chat().
                call_kwargs["prompt"] = args[0]
            if len(args) > 1:
                param_names = self._chat_positional_param_names()
                if len(args) > len(param_names):
                    raise TypeError(
                        f"chat() takes at most {len(param_names)} positional arguments "
                        f"({len(args)} given)"
                    )
                for name, value in zip(param_names[1:], args[1:]):
                    if name in call_kwargs:
                        raise TypeError(
                            f"chat() got multiple values for argument '{name}'"
                        )
                    call_kwargs[name] = value
            if "prompt" not in call_kwargs:
                raise TypeError("chat() missing 1 required positional argument: 'prompt'")
            prompt = call_kwargs.pop("prompt")
            return await self._chat_via_runtime(runtime_instance, prompt, **call_kwargs)
        return _NO_RUNTIME

    async def _unified_chat_impl(self, *args: Any, **kwargs: Any) -> Optional[str]:
        """
        Deprecated async chat implementation delegating to :meth:`achat`.

        Preserves per-provider/model runtime routing when ``_runtime_config``
        resolves a registered runtime, and delegates all other turns to
        ``self.achat(*args, **kwargs)``.
        """
        if getattr(self, "_runtime_config", None) is not None:
            result = await self._try_chat_via_runtime(*args, **kwargs)
            if result is not _NO_RUNTIME:
                return result
        return await self.achat(*args, **kwargs)

    def _run_async_in_sync_context(self, coro):
        """
        Run async coroutine in sync context with proper event loop handling.

        Thin shim delegating to :func:`async_safety.run_async_in_sync_context`,
        which is the stable, non-deprecated home for this helper. Retained so
        this mixin's own (deprecated) sync entry points keep working during the
        deprecation window.
        """
        from .async_safety import run_async_in_sync_context
        return run_async_in_sync_context(coro)

    def unified_chat(self, *args: Any, **kwargs: Any) -> Optional[str]:
        """
        Deprecated sync entry point for unified chat — delegates to ``chat()``.

        Preserves per-provider/model runtime routing when ``_runtime_config``
        resolves a registered runtime, and delegates all other turns to
        ``self.chat(*args, **kwargs)``.

        .. deprecated::
            Unused and scheduled for removal (Issue #2644). Use ``Agent.chat()``.
        """
        _warn_deprecated()
        if getattr(self, "_runtime_config", None) is not None:
            result = self._run_async_in_sync_context(
                self._try_chat_via_runtime(*args, **kwargs)
            )
            if result is not _NO_RUNTIME:
                return result
        return self.chat(*args, **kwargs)

    async def unified_achat(self, *args: Any, **kwargs: Any) -> Optional[str]:
        """
        Deprecated async entry point for unified chat — delegates via ``_unified_chat_impl()``.

        .. deprecated::
            Unused and scheduled for removal (Issue #2644). Use ``Agent.achat()``.
        """
        _warn_deprecated()
        return await self._unified_chat_impl(*args, **kwargs)

    async def _unified_tool_execution(
        self,
        function_name: str,
        arguments: Dict[str, Any],
        tool_call_id: Optional[str] = None,
    ) -> Any:
        """Deprecated async tool execution delegating to ``execute_tool_async()``."""
        return await self.execute_tool_async(
            function_name=function_name,
            arguments=arguments,
            tool_call_id=tool_call_id,
        )

    def unified_execute_tool(
        self,
        function_name: str,
        arguments: Dict[str, Any],
        tool_call_id: Optional[str] = None,
    ) -> Any:
        """
        Sync entry point for unified tool execution.

        .. deprecated::
            Unused and scheduled for removal (Issue #2644). Use ``Agent.execute_tool()``.
        """
        _warn_deprecated()
        return self._run_async_in_sync_context(
            self._unified_tool_execution(function_name, arguments, tool_call_id)
        )

    async def unified_execute_tool_async(
        self,
        function_name: str,
        arguments: Dict[str, Any],
        tool_call_id: Optional[str] = None,
    ) -> Any:
        """
        Async entry point for unified tool execution.

        .. deprecated::
            Unused and scheduled for removal (Issue #2644). Use ``Agent.execute_tool()``.
        """
        _warn_deprecated()
        return await self._unified_tool_execution(function_name, arguments, tool_call_id)
