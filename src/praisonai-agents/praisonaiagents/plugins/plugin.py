"""
Plugin definitions for PraisonAI Agents.

Provides base plugin class and hook definitions.
PluginHook is now an alias for HookEvent (DRY compliance).
"""

from praisonaiagents._logging import get_logger
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING, Union

# Import HookEvent at module level for alias (DRY)
from ..hooks.types import HookEvent

if TYPE_CHECKING:
    from ..hooks.types import HookResult

logger = get_logger(__name__)

# PluginHook is now an alias for HookEvent - single source of truth
PluginHook = HookEvent


class GuardrailBlocked(Exception):
    """Raised by a plugin lifecycle method to block/deny the current action.

    A ``POLICY``/``GUARDRAIL`` plugin can raise this from any ``before_*``
    method (``before_tool``, ``before_llm``, ``before_agent``,
    ``before_message``) to stop the tool call / LLM request / agent run /
    inbound message. Raising it from ``after_message`` cancels final channel
    delivery. It may also be raised from ``after_tool`` to block
    *propagation* of a tool result (e.g. secret/PII detected) — the tool has
    already run, but the output is suppressed before it reaches the model.
    The plugin bridge converts it into a denying ``HookResult`` so the
    runtime's existing ``is_blocked`` enforcement skips the action and
    surfaces ``reason``.
    """

    def __init__(self, reason: str = "Blocked by guardrail plugin"):
        self.reason = reason
        super().__init__(reason)


class PluginDecision:
    """Lightweight deny/block signal a plugin method can return.

    This is an alternative to returning a full ``HookResult`` (which requires
    importing from ``hooks.types``) or raising :class:`GuardrailBlocked`. Return
    ``PluginDecision.deny(reason)`` or ``PluginDecision.block(reason)`` from a
    ``before_*`` method to stop the action, or from ``after_message`` to cancel
    final channel delivery; the bridge forwards it to the
    runtime's block enforcement. Returning ``allow()`` (or the usual
    ``dict``/``str``/``tuple``/``None``) keeps today's rewrite/no-op semantics.
    """

    __slots__ = ("decision", "reason")

    def __init__(self, decision: str, reason: Optional[str] = None):
        self.decision = decision
        self.reason = reason

    @classmethod
    def allow(cls, reason: Optional[str] = None) -> "PluginDecision":
        return cls("allow", reason)

    @classmethod
    def deny(cls, reason: str) -> "PluginDecision":
        return cls("deny", reason)

    @classmethod
    def block(cls, reason: str) -> "PluginDecision":
        return cls("block", reason)

    def is_denied(self) -> bool:
        return self.decision in ("deny", "block")

class PluginType(str, Enum):
    """Types of plugins that can be registered.
    
    Used to categorize plugins and enable type-specific discovery.
    """
    TOOL = "tool"           # Provides tools for agents
    HOOK = "hook"           # Intercepts lifecycle events
    SKILL = "skill"         # Provides agent capabilities (SKILL.md)
    POLICY = "policy"       # Provides execution rules
    GUARDRAIL = "guardrail" # Provides validation rules
    INTEGRATION = "integration"  # External tool integrations

@dataclass
class PluginInfo:
    """Plugin metadata."""
    
    name: str
    version: str = "1.0.0"
    description: str = ""
    author: str = ""
    hooks: List[PluginHook] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    plugin_type: PluginType = PluginType.HOOK
    requires: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "hooks": [h.value for h in self.hooks],
            "dependencies": self.dependencies,
            "plugin_type": self.plugin_type.value,
        }
        if self.requires:
            out["requires"] = list(self.requires)
        return out


def core_incompatibility(dependencies: List[str]) -> Optional[str]:
    """Check a plugin's ``dependencies`` against the running core.

    Only a ``praisonaiagents`` entry (e.g. ``"praisonaiagents>=0.9,<2"``) is
    checked; other entries are ignored. Returns an actionable reason when the
    installed core does not satisfy it, else ``None`` (permissive: no entry,
    an unparseable entry, or ``packaging`` unavailable all mean compatible).
    """
    if not dependencies:
        return None
    try:
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.utils import canonicalize_name
        from packaging.version import InvalidVersion, Version
        from .._version import __version__ as core_version
    except ImportError:
        return None
    if core_version == "unknown":
        # Wheel installs ship no pyproject.toml; read the installed metadata.
        try:
            from importlib.metadata import version
            core_version = version("praisonaiagents")
        except Exception:
            return None

    # Comma-separated manifest headers split "pkg>=1,<2" into ["pkg>=1", "<2"];
    # rejoin bare specifier fragments onto the preceding requirement.
    merged: List[str] = []
    for dep in dependencies:
        dep = str(dep).strip()
        if merged and dep[:1] in "<>=!~":
            merged[-1] = f"{merged[-1]},{dep}"
        elif dep:
            merged.append(dep)

    for dep in merged:
        try:
            req = Requirement(dep)
        except InvalidRequirement:
            continue
        if canonicalize_name(req.name) != "praisonaiagents" or not req.specifier:
            continue
        try:
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue  # e.g. "; sys_platform == 'win32'" on another OS
        except Exception:
            continue
        try:
            ok = req.specifier.contains(Version(core_version), prereleases=True)
        except InvalidVersion:
            return None
        if not ok:
            return (
                f"requires praisonaiagents{req.specifier}, installed {core_version}. "
                "Update the plugin or praisonaiagents."
            )
    return None


class Plugin(ABC):
    """
    Base class for PraisonAI plugins.
    
    Plugins can extend agent functionality by implementing
    hook methods that are called at various points in the
    agent lifecycle. Hook methods may be ``def`` or ``async def``;
    coroutines returned by async hooks are awaited by the dispatcher.

    Example:
        class MyPlugin(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(
                    name="my_plugin",
                    version="1.0.0",
                    hooks=[PluginHook.BEFORE_TOOL]
                )
            
            def before_tool(self, tool_name: str, args: dict) -> dict:
                # Modify args before tool execution
                return args
    """
    
    @property
    @abstractmethod
    def info(self) -> PluginInfo:
        """Get plugin information."""
        pass
    
    def on_init(self, context: Dict[str, Any]) -> None:
        """Initialize this plugin and bind restartable resources to ``context['scope']``.

        A plugin with scope-owned resources is initialized again when enabled
        after disposal. Register cleanup for everything that must restart, or
        make initialization of resources that outlive the scope idempotent.
        """
        pass
    
    def on_shutdown(self) -> None:
        """Called when plugin is shutting down."""
        pass
    
    def session_start(self, context: Dict[str, Any]) -> None:
        """Called when a session starts. Observe-only (source, session_name, etc.)."""
        pass

    def session_end(self, context: Dict[str, Any]) -> None:
        """Called when a session ends. Observe-only (reason, total_turns, etc.)."""
        pass

    def on_error(self, error_type: str, error_message: str, context: Dict[str, Any]) -> None:
        """Called when an error occurs during agent execution. Observe-only."""
        pass

    def before_agent(
        self, prompt: str, context: Dict[str, Any]
    ) -> Union[str, "PluginDecision", "HookResult", None]:
        """Called before agent execution.

        Return a modified ``prompt`` (rewrite), or a deny/block decision
        (``PluginDecision.deny(reason)`` / a ``HookResult`` / raise
        :class:`GuardrailBlocked`) to abort the run, or ``None`` for no-op.
        """
        return prompt
    
    def after_agent(
        self, response: str, context: Dict[str, Any]
    ) -> Union[str, "PluginDecision", "HookResult", None]:
        """Called after agent execution.

        Return a modified ``response`` (rewrite), or a deny/block decision
        (``PluginDecision.deny(reason)`` / a ``HookResult`` / raise
        :class:`GuardrailBlocked`) to replace the value returned to the caller
        (and the in-memory assistant turn) with a refusal marker, or ``None``
        for no-op. Interaction callbacks, verbose display, streamed output and
        session/DB persistence happen before this hook and are not gated by it.
        """
        return response
    
    def before_tool(
        self, tool_name: str, args: Dict[str, Any]
    ) -> Union[Dict[str, Any], "PluginDecision", "HookResult", None]:
        """Called before tool execution.

        Return modified ``args`` (rewrite), or a deny/block decision
        (``PluginDecision.deny(reason)`` / a ``HookResult`` / raise
        :class:`GuardrailBlocked`) to skip the tool call, or ``None`` for no-op.
        """
        return args
    
    def after_tool(self, tool_name: str, result: Any) -> Any:
        """Called after tool execution.

        Return a modified ``result`` (rewrite/redact) to replace the effective
        tool output before it reaches the model or a channel, a deny/block
        decision (``PluginDecision.deny(reason)`` / a ``HookResult`` / raise
        :class:`GuardrailBlocked`), or ``None`` for no-op.
        """
        return result

    def before_tool_definitions(
        self, tool_definitions: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Called after advertised tool definitions are assembled and before
        they reach the LLM. Can inspect, filter, or rewrite them."""
        return tool_definitions
    
    def before_message(
        self, message: Dict[str, Any]
    ) -> Union[Dict[str, Any], "PluginDecision", "HookResult", None]:
        """Called before message is processed.

        Return a modified ``message`` (rewrite), or a deny/block decision
        (``PluginDecision.deny(reason)`` / a ``HookResult`` / raise
        :class:`GuardrailBlocked`) to drop the inbound message, or ``None``.
        """
        return message
    
    def after_message(
        self, message: Dict[str, Any]
    ) -> Union[Dict[str, Any], "PluginDecision", "HookResult", None]:
        """Called before final channel delivery (MESSAGE_SENDING).

        Return a message dict with modified ``content`` to rewrite the reply,
        a ``PluginDecision.deny/block`` or ``HookResult`` to cancel delivery,
        or ``None`` for no-op. Raising :class:`GuardrailBlocked` also cancels.
        This hook does not cover progressive drafts or direct transport sends.
        """
        return message

    def message_sent(self, message: Dict[str, Any]) -> None:
        """Called after a reply is successfully delivered. Observe-only.

        ``message`` carries the resolved delivery context
        (``platform``/``sender_id``/``channel_id``/``channel_type``/
        ``message_id``/``session_id`` alongside ``content``).
        """
        return None

    def message_undelivered(self, message: Dict[str, Any]) -> None:
        """Called when a reply is permanently undeliverable. Observe-only.

        ``message`` carries the resolved delivery context plus ``error`` and
        ``notice_delivered`` so a plugin can alert, escalate, or dead-letter.
        """
        return None
    
    def before_llm(
        self, messages: List[Dict], params: Dict[str, Any]
    ) -> Union[tuple, "PluginDecision", "HookResult", None]:
        """Called before LLM call.

        Return a ``(messages, params)`` tuple (rewrite), or a deny/block
        decision (``PluginDecision.deny(reason)`` / a ``HookResult`` / raise
        :class:`GuardrailBlocked`) to refuse the LLM request, or ``None``.
        """
        return messages, params
    
    def after_llm(self, response: str, usage: Dict[str, Any]) -> str:
        """Called after LLM call. Can modify response."""
        return response

    def cli_backend_execute(self, context: Dict[str, Any]) -> None:
        """Called after a CLI backend delegates a turn. Observe-only."""
        pass

    def gateway_start(self, context: Dict[str, Any]) -> None:
        """Called when the gateway/BotOS starts. Observe-only (platforms, bot_count)."""
        pass

    def gateway_stop(self, context: Dict[str, Any]) -> None:
        """Called when the gateway/BotOS stops. Observe-only (platforms, reason)."""
        pass

    def schedule_add(self, context: Dict[str, Any]) -> None:
        """Called when a scheduled job is persisted. Observe-only."""
        pass

    def schedule_remove(self, context: Dict[str, Any]) -> None:
        """Called when a scheduled job is deleted. Observe-only."""
        pass

    def schedule_trigger(self, context: Dict[str, Any]) -> None:
        """Called when a scheduled job fires. Observe-only."""
        pass

    def before_compaction(self, context: Dict[str, Any]) -> None:
        """Called before conversation memory is compacted. Observe-only."""
        pass

    def after_compaction(self, context: Dict[str, Any]) -> None:
        """Called after conversation memory is compacted. Observe-only."""
        pass

    def subagent_stop(self, context: Dict[str, Any]) -> None:
        """Called when a spawned subagent reaches a terminal state. Observe-only."""
        pass

    def model_fallback(self, context: Dict[str, Any]) -> None:
        """Called when the runtime falls back to a secondary model. Observe-only."""
        pass
    
    def on_permission_ask(self, target: str, reason: str) -> Optional[bool]:
        """Called when permission is requested. Return True/False to auto-approve/deny."""
        return None
    
    def on_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Called to modify configuration."""
        return config
    
    def on_auth(self, auth_type: str, credentials: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Called for authentication. Return credentials or None."""
        return None
    
    def get_tools(self) -> List[Any]:
        """Return additional callable or provider-ready tools for agents.

        Entries may be local callables/tool instances or preformatted
        provider specifications (for example an OpenAI function or hosted
        tool dictionary). The Agent routes each supported form through its
        normal formatter and execution boundary.
        """
        return []

    def as_guardrail(self) -> Optional[Any]:
        """Return a ``GuardrailProtocol`` object for a ``GUARDRAIL`` plugin.

        Overriding this lets a plugin declared ``PluginType.GUARDRAIL``
        participate in the Agent's ``GuardrailChain`` — including
        ``validate_tool_call`` / ``validate_tool_result`` — instead of only
        rewriting the model's final text through ``after_llm``. Return an
        object exposing any of ``validate_input`` / ``validate_output`` /
        ``validate_tool_call`` / ``validate_tool_result``, or ``None`` (default)
        to opt out.
        """
        return None

    def get_skills(self) -> List[Any]:
        """Return skill directory paths for a ``SKILL`` plugin.

        Mirrors :meth:`get_tools`. Entries are filesystem path **strings** to
        skill directories (each containing a ``SKILL.md``); they are handed to
        the Agent's ``SkillManager`` so an installed plugin contributes real,
        discoverable skills. Non-string entries are ignored (the manager loads
        by path). Empty by default (opt-in).
        """
        return []

    def get_policies(self) -> List[Any]:
        """Return ``Policy`` rules for a ``POLICY`` plugin.

        Entries are ``praisonaiagents.policy.Policy`` objects added to the
        Agent's ``PolicyEngine`` so a policy plugin enforces execution rules
        rather than only answering ``on_permission_ask``. Empty by default
        (opt-in).
        """
        return []

class FunctionPlugin(Plugin):
    """
    A simple plugin that wraps functions for specific hooks.
    
    Example:
        def my_before_tool(tool_name, args):
            return args
        
        plugin = FunctionPlugin(
            name="my_plugin",
            hooks={PluginHook.BEFORE_TOOL: my_before_tool}
        )
    """
    
    def __init__(
        self,
        name: str,
        hooks: Optional[Dict[PluginHook, Callable]] = None,
        version: str = "1.0.0",
        description: str = "",
    ):
        self._name = name
        self._hooks = hooks or {}
        self._version = version
        self._description = description
    
    @property
    def info(self) -> PluginInfo:
        return PluginInfo(
            name=self._name,
            version=self._version,
            description=self._description,
            hooks=list(self._hooks.keys()),
        )
    
    def before_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if PluginHook.BEFORE_TOOL in self._hooks:
            return self._hooks[PluginHook.BEFORE_TOOL](tool_name, args)
        return args
    
    def after_tool(self, tool_name: str, result: Any) -> Any:
        if PluginHook.AFTER_TOOL in self._hooks:
            return self._hooks[PluginHook.AFTER_TOOL](tool_name, result)
        return result
    
    def before_agent(self, prompt: str, context: Dict[str, Any]) -> str:
        if PluginHook.BEFORE_AGENT in self._hooks:
            return self._hooks[PluginHook.BEFORE_AGENT](prompt, context)
        return prompt
    
    def after_agent(self, response: str, context: Dict[str, Any]) -> str:
        if PluginHook.AFTER_AGENT in self._hooks:
            return self._hooks[PluginHook.AFTER_AGENT](response, context)
        return response

    def before_message(
        self, message: Dict[str, Any]
    ) -> Union[Dict[str, Any], "PluginDecision", "HookResult", None]:
        if PluginHook.MESSAGE_RECEIVED in self._hooks:
            return self._hooks[PluginHook.MESSAGE_RECEIVED](message)
        return message

    def after_message(
        self, message: Dict[str, Any]
    ) -> Union[Dict[str, Any], "PluginDecision", "HookResult", None]:
        if PluginHook.MESSAGE_SENDING in self._hooks:
            return self._hooks[PluginHook.MESSAGE_SENDING](message)
        return message

    def message_sent(self, message: Dict[str, Any]) -> None:
        if PluginHook.MESSAGE_SENT in self._hooks:
            self._hooks[PluginHook.MESSAGE_SENT](message)
        return None

    def message_undelivered(self, message: Dict[str, Any]) -> None:
        if PluginHook.MESSAGE_UNDELIVERED in self._hooks:
            self._hooks[PluginHook.MESSAGE_UNDELIVERED](message)
        return None
