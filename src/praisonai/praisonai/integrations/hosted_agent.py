"""
Hosted Agent — canonical name for cloud-based agent runtime backends.

Holds the canonical implementation for cloud-hosted managed runtimes (Anthropic
Managed Agents API and any provider registered in ``ManagedBackendRegistry``).
Legacy ``AnthropicManagedAgent`` in :mod:`managed_agents` is a thin deprecated
subclass of :class:`HostedAgent`.

Implements ``ManagedBackendProtocol`` from the Core SDK.

Usage::

    from praisonai.integrations import HostedAgent, HostedAgentConfig
    from praisonaiagents import Agent

    # Hosted loop — entire agent runs on Anthropic's managed runtime
    agent = Agent(name="a", backend=HostedAgent(
        provider="anthropic",
        config=HostedAgentConfig(
            model="claude-sonnet-5-5",
            system="You are a concise assistant.",
        ),
    ))

Architecture:
    - Runtime provider axis: anthropic, openai-hosted, and the compute places (docker, e2b, ...)
    - Agent loop runs entirely in the cloud provider's managed runtime
    - Tools are co-located with the provider infrastructure

Provider -> backend resolution is delegated to the ``ManagedBackendRegistry``
(see :mod:`backend_registry`), so a third-party package can register a
``praisonai.managed_backends`` entry point and make ``HostedAgent(provider=...)``
work without editing this file.
"""

import asyncio
import inspect
import logging
import os
import threading
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Set, Union

from ._managed_base import ManagedBackendBase
from praisonai._errors import _WrapperError

logger = logging.getLogger(__name__)


def _compute_provider_hint(provider: str) -> Optional[str]:
    """Point users to local execution using the shared compute registry."""
    try:
        from praisonaiagents.managed._compute_bridge import available_providers
        from praisonaiagents.managed._sandbox_adapter import NEEDS_INSTANCE
        providers = available_providers()
    except Exception:
        logger.debug("compute provider discovery failed for hint", exc_info=True)
        return None

    name = provider.strip().lower()
    if name in NEEDS_INSTANCE:
        return f"Use LocalAgent(tools_run_on=...) to {NEEDS_INSTANCE[name]}."
    if name in providers:
        return (
            "For local execution with cloud compute, use: "
            f"LocalAgent(tools_run_on={name!r}, config=LocalAgentConfig(...))"
        )
    return None


class ManagedSandboxRequired(_WrapperError, RuntimeError):
    """Raised when package installation is attempted without proper sandboxing.
    
    This exception is raised when `LocalManagedAgent` is configured with packages
    but no compute provider is specified, creating a security risk where packages
    would be installed on the host system.
    
    To fix this error, either:
    1. Specify a compute provider: `LocalManagedAgent(compute="docker", ...)`
    2. Explicitly allow host packages: `LocalManagedConfig(host_packages_ok=True)`
    """
    pass


# ---------------------------------------------------------------------------
# Typed Configuration Dataclasses
# ---------------------------------------------------------------------------

class NetworkingType(str, Enum):
    """Networking configuration type."""
    UNRESTRICTED = "unrestricted"
    LIMITED = "limited"


@dataclass
class NetworkingConfig:
    """Typed networking configuration for environments.
    
    Example::
    
        # Unrestricted networking
        net = NetworkingConfig(type=NetworkingType.UNRESTRICTED)
        
        # Limited networking
        net = NetworkingConfig(
            type=NetworkingType.LIMITED,
            allowed_hosts=["api.openai.com", "anthropic.com"],
            allow_mcp_servers=True,
            allow_package_managers=False
        )
    """
    type: NetworkingType = NetworkingType.UNRESTRICTED
    allowed_hosts: Optional[List[str]] = None
    allow_mcp_servers: bool = True
    allow_package_managers: bool = True


@dataclass
class PackagesConfig:
    """Typed packages configuration for all 6 supported package managers.
    
    Example::
    
        pkg = PackagesConfig(
            pip=["pandas", "numpy"],
            npm=["express", "lodash"],
            apt=["curl", "git"],
            cargo=["serde"],
            gem=["rails"],
            go=["github.com/gin-gonic/gin"]
        )
    """
    pip: Optional[List[str]] = None
    npm: Optional[List[str]] = None
    apt: Optional[List[str]] = None
    cargo: Optional[List[str]] = None
    gem: Optional[List[str]] = None
    go: Optional[List[str]] = None

    def to_dict(self) -> Dict[str, List[str]]:
        """Convert to dict format expected by Anthropic API."""
        result = {}
        for manager, packages in [
            ("pip", self.pip),
            ("npm", self.npm), 
            ("apt", self.apt),
            ("cargo", self.cargo),
            ("gem", self.gem),
            ("go", self.go),
        ]:
            if packages:
                result[manager] = packages
        return result


class VaultManager:
    """Manager for Anthropic vaults: credentials for the MCP servers of a session.
    
    Wraps the client.beta.vaults API with convenient methods.
    
    Example::
    
        vault_mgr = VaultManager(client)
        vault_id = vault_mgr.create("github", {
            "type": "static_bearer",
            "mcp_server_url": "https://mcp.example.com/github",
            "token": "...",
        })
        vaults = vault_mgr.list()
        vault_mgr.delete(vault_id)
    """
    
    def __init__(self, client: Any):
        self.client = client
    
    @staticmethod
    def _info(vault: Any) -> Dict[str, Any]:
        """Metadata of a vault. The provider is what create() stored."""
        metadata = getattr(vault, "metadata", None) or {}
        return {
            "id": getattr(vault, "id", None),
            "provider": metadata.get("provider"),
            "name": getattr(vault, "display_name", None),
            "created_at": getattr(vault, "created_at", None),
        }
    
    def create(self, provider: str, credentials: Dict[str, Any], name: Optional[str] = None) -> str:
        """Create a new vault that holds one credential.
        
        Args:
            provider: Your word for the service (e.g. "github", "slack")
            credentials: The credential in the form of the Anthropic API, e.g.
                {"type": "static_bearer", "mcp_server_url": "...", "token": "..."} or
                {"type": "mcp_oauth", "mcp_server_url": "...", "access_token": "..."}
            name: Optional vault name (default: the provider)
            
        Returns:
            Vault ID
        """
        if "type" not in credentials:
            raise ValueError(
                "credentials needs a 'type', for example "
                "{'type': 'static_bearer', 'mcp_server_url': 'https://...', 'token': '...'}"
            )
        display_name = name or provider
        vault = self.client.beta.vaults.create(
            display_name=display_name, metadata={"provider": provider}
        )
        try:
            self.client.beta.vaults.credentials.create(
                vault.id, auth=credentials, display_name=display_name
            )
        except Exception:
            # Do not leave an empty vault behind.
            try:
                self.client.beta.vaults.delete(vault.id)
            except Exception as exc:
                logger.warning("[managed] could not delete the empty vault %s: %s", vault.id, exc)
            raise
        return vault.id
    
    def list(self, **kwargs) -> List[Dict[str, Any]]:
        """List all vaults."""
        vaults = self.client.beta.vaults.list(**kwargs)
        return [self._info(v) for v in getattr(vaults, "data", vaults)]
    
    def retrieve(self, vault_id: str) -> Dict[str, Any]:
        """Retrieve vault metadata (credentials not exposed)."""
        vault = self.client.beta.vaults.retrieve(vault_id)
        return {**self._info(vault), "updated_at": getattr(vault, "updated_at", None)}
    
    def delete(self, vault_id: str) -> None:
        """Delete a vault permanently."""
        self.client.beta.vaults.delete(vault_id)


class DeploymentManager:
    """Manager for Anthropic scheduled deployments.

    Anthropic runs the schedule, and each run is a new session. The local
    ``praisonai schedule`` timer is not involved. Needs ``anthropic>=0.109.0``.

    Example::

        deployments = DeploymentManager(client)
        created = deployments.create(
            "Weekly report", "Write the weekly report.",
            cron="0 20 * * 5", timezone="America/New_York",
            agent_id="agent_01...", environment_id="env_01...", budget_usd=20,
        )
        deployments.runs(created["id"])
        deployments.pause(created["id"])
    """

    def __init__(self, client: Any):
        self.client = client

    @staticmethod
    def _resource(client: Any, name: str = "deployments") -> Any:
        resource = getattr(client.beta, name, None)
        if resource is None:
            raise RuntimeError(
                "The installed anthropic SDK has no scheduled deployments. "
                "Install with: pip install 'anthropic>=0.109.0'"
            )
        return resource

    def create(
        self,
        name: str,
        prompt: str,
        cron: str,
        timezone: str,
        agent_id: str,
        environment_id: str,
        budget_usd: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Register a schedule that sends ``prompt`` to a new session on each run.

        The request is never repeated, because a second one would register a
        second schedule. After a lost connection, look at ``list()`` first.

        Args:
            name: Deployment name
            prompt: User message that starts each session
            cron: Five POSIX fields (e.g. "0 20 * * 5")
            timezone: IANA name (e.g. "America/New_York")
            agent_id: Agent to run
            environment_id: Environment to run it in
            budget_usd: Optional limit in US dollars for each single run

        Raises:
            ValueError: Bad cron, time zone or budget. Nothing was sent.
            RuntimeError: The installed anthropic SDK is too old.
        """
        if len(cron.split()) != 5:
            raise ValueError(f"cron needs exactly five fields, such as '0 20 * * 5': {cron!r}")
        self._check_timezone(timezone)
        kwargs: Dict[str, Any] = {}
        if budget_usd is not None:
            kwargs["budget"] = {
                "type": "limit",
                "max_list_cost": {"amount": self._cents(budget_usd), "currency": "USD"},
            }
        deployments = self._resource(self.client.with_options(max_retries=0))
        try:
            created = deployments.create(
                name=name,
                agent=agent_id,
                environment_id=environment_id,
                initial_events=[
                    {"type": "user.message", "content": [{"type": "text", "text": prompt}]}
                ],
                schedule={"type": "cron", "expression": cron, "timezone": timezone},
                **kwargs,
            )
        except TypeError as e:
            # SDK 0.109 to 0.120 knows deployments, but not their budget.
            if kwargs and "'budget'" in str(e):
                raise RuntimeError(
                    "The installed anthropic SDK has no deployment budgets. "
                    "Install with: pip install 'anthropic>=0.121.0'"
                ) from e
            raise
        return self._to_dict(created)

    def list(self, **kwargs) -> List[Dict[str, Any]]:
        """List one page: ``agent_id``, ``status``, ``include_archived``, ``limit``."""
        page = self._resource(self.client).list(**kwargs)
        return [self._to_dict(d) for d in getattr(page, "data", page)]

    def retrieve(self, deployment_id: str) -> Dict[str, Any]:
        """Retrieve one deployment. An archived one has ``archived_at`` set."""
        return self._to_dict(self._resource(self.client).retrieve(deployment_id))

    def pause(self, deployment_id: str) -> Dict[str, Any]:
        """Stop future scheduled runs. Sessions already started continue."""
        return self._to_dict(self._resource(self.client).pause(deployment_id))

    def unpause(self, deployment_id: str) -> Dict[str, Any]:
        """Let a paused deployment run on its schedule again."""
        return self._to_dict(self._resource(self.client).unpause(deployment_id))

    def archive(self, deployment_id: str) -> Dict[str, Any]:
        """Archive a deployment. This is final."""
        return self._to_dict(self._resource(self.client).archive(deployment_id))

    def runs(self, deployment_id: str, **kwargs) -> List[Dict[str, Any]]:
        """List one page of a deployment's runs: ``has_error``, ``limit``.

        A run has either a ``session_id`` or an ``error``. A session ID says
        that the session was created, not that its work finished.
        """
        # The ID is only a filter here: an empty one could match every deployment.
        if not deployment_id:
            raise ValueError("deployment_id must not be empty")
        page = self._resource(self.client, "deployment_runs").list(
            deployment_id=deployment_id, **kwargs
        )
        return [
            {
                "id": getattr(run, "id", None),
                "deployment_id": getattr(run, "deployment_id", None),
                "created_at": getattr(run, "created_at", None),
                "trigger": getattr(getattr(run, "trigger_context", None), "type", None),
                "session_id": getattr(run, "session_id", None),
                "error": self._pick(getattr(run, "error", None), "type", "message"),
            }
            for run in getattr(page, "data", page)
        ]

    @staticmethod
    def _check_timezone(timezone: str) -> None:
        from zoneinfo import ZoneInfo

        try:
            if timezone:
                ZoneInfo(timezone)
                return
        except (KeyError, ValueError, OSError):  # OSError: a folder such as "America"
            pass
        raise ValueError(
            f"Unknown time zone {timezone!r}. Use an IANA name such as 'America/New_York' "
            "(a system without time zone data needs: pip install tzdata)."
        )

    @staticmethod
    def _cents(budget_usd: float) -> str:
        """Convert dollars to the API's string of whole cents."""
        from decimal import Decimal

        try:
            cents = Decimal(str(budget_usd)) * 100
            valid = cents.is_finite() and cents > 0 and cents == int(cents)
        except ArithmeticError:
            valid = False
        if not valid:
            raise ValueError(f"budget_usd must be a positive amount in whole cents: {budget_usd!r}")
        return str(int(cents))

    @staticmethod
    def _pick(source: Any, *names: str) -> Optional[Dict[str, Any]]:
        if source is None:
            return None
        if isinstance(source, dict):  # a field that this SDK version has no type for
            return {n: source.get(n) for n in names}
        return {n: getattr(source, n, None) for n in names}

    @classmethod
    def _to_dict(cls, deployment: Any) -> Dict[str, Any]:
        result = cls._pick(
            deployment, "id", "name", "status", "paused_reason", "archived_at", "budget", "schedule"
        )
        reason = result["paused_reason"]
        if hasattr(reason, "model_dump"):
            result["paused_reason"] = reason.model_dump()
        budget = cls._pick(result["budget"], "type", "max_list_cost")
        if budget:
            budget["max_list_cost"] = cls._pick(budget["max_list_cost"], "amount", "currency")
        result["budget"] = budget
        result["schedule"] = cls._pick(
            result["schedule"], "expression", "timezone", "last_run_at", "upcoming_runs_at"
        )
        return result


# ---------------------------------------------------------------------------
# ManagedConfig — Anthropic-specific configuration dataclass
# Lives in the Wrapper (not Core SDK) because its fields map directly to
# the Anthropic Managed Agents API.  The Core SDK only defines the
# provider-agnostic ManagedBackendProtocol.
# ---------------------------------------------------------------------------

@dataclass


class HostedAgentConfig:
    """Configuration for Anthropic Managed Agent backends.

    Dataclass that describes *what* to create on Anthropic's managed
    infrastructure.  Provider-specific — not part of the Core SDK.

    Example::

        cfg = ManagedConfig(
            model="claude-haiku-4-5",
            system="You are a helpful coding assistant.",
            tools=[{"type": "agent_toolset_20260401"}],
            packages={"pip": ["pandas", "numpy"]},
            networking={"type": "unrestricted"},
        )
    """
    # ── Agent fields ──
    name: str = "Agent"
    model: str = "claude-haiku-4-5"
    system: str = "You are a helpful coding assistant."
    description: str = ""  # Added missing field
    tools: List[Dict[str, Any]] = field(default_factory=lambda: [{"type": "agent_toolset_20260401"}])
    mcp_servers: List[Dict[str, Any]] = field(default_factory=list)
    skills: List[Dict[str, Any]] = field(default_factory=list)
    callable_agents: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ── Environment fields ──
    env_name: str = "praisonai-env"
    packages: Optional[Union[Dict[str, List[str]], PackagesConfig]] = None
    networking: Union[Dict[str, Any], NetworkingConfig] = field(default_factory=lambda: NetworkingConfig())

    # ── Session fields ──
    session_title: str = "PraisonAI session"
    resources: List[Dict[str, Any]] = field(default_factory=list)
    vault_ids: List[str] = field(default_factory=list)




class HostedAgent(ManagedBackendBase):
    """Canonical hosted agent backend for cloud-based managed runtimes.

    Builds Anthropic's managed runtime itself and resolves every other provider
    through the managed-backend registry.

    Key semantic distinction: the **entire agent loop** runs on the provider's
    cloud infrastructure, including tools, context, and execution environment.

    Args:
        provider: Runtime provider name: "anthropic", "openai-hosted" (OpenAI Agents
                 API), or any other name in the managed-backend registry.
        config: HostedAgentConfig with model, system prompt, tools, etc.
        **kwargs: Additional arguments passed to the underlying provider implementation.

    Raises:
        ValueError: If the specified provider is not available as a managed runtime.

    Note:
        For non-Anthropic providers registered via the
        ``praisonai.managed_backends`` entry point, ``HostedAgent(provider=...)``
        acts as a **factory**: it returns the resolved backend instance directly
        (via ``__new__``) rather than a ``HostedAgent`` instance. This guarantees
        the foreign backend's own methods are used and no Anthropic-specific
        member can run against uninitialised Anthropic state.
    """

    def __new__(
        cls,
        provider: str = "anthropic",
        config: Optional[Any] = None,
        **kwargs,
    ):
        # Consult the managed-backend registry so entry-point plugins can add
        # providers without editing this file.
        from .backend_registry import get_backend_registry

        registry = get_backend_registry()
        if not registry.is_available(provider):
            raise ValueError(cls._unavailable_provider_message(provider))

        backend_cls = registry.resolve(provider)

        # Builtin Anthropic backend (HostedAgent itself or a subclass such as
        # legacy AnthropicManagedAgent): build ``cls`` and let __init__ run.
        if issubclass(cls, backend_cls):
            return super().__new__(cls)

        # Plugin subclassing HostedAgent: build the plugin class itself so its
        # overrides are reachable; Python then runs the plugin's __init__.
        if issubclass(backend_cls, cls):
            return super().__new__(backend_cls)

        # Any other backend is constructed and returned DIRECTLY (Python skips
        # __init__ when __new__ returns a non-cls instance). Callers get the real
        # backend class, so its own methods are used and no inherited member can
        # shadow it or read uninitialised state.
        return backend_cls(provider=provider, config=config, **kwargs)

    @staticmethod
    def _unavailable_provider_message(provider: str) -> str:
        """Build the actionable error message for an unsupported provider."""
        from .backend_registry import get_backend_registry

        _llm_hints = {"openai", "gemini", "ollama", "local"}

        if provider in _llm_hints:
            hint = (
                "For local agent loops with this LLM, use: "
                "LocalAgent(config=LocalAgentConfig(model='...')) "
                "(e.g. 'gpt-6-luna', 'gemini/gemini-3.8-flash', 'ollama/llama3')."
            )
        else:
            hint = _compute_provider_hint(provider) or (
                "Use LocalAgent(config=LocalAgentConfig(model='...')) for local loops, "
                "or LocalAgent(tools_run_on='e2b'|'modal'|'docker'|...) for "
                "cloud-sandboxed tools."
            )

        available = sorted(get_backend_registry().list_all_names())
        return (
            f"Managed runtime for provider '{provider}' is not yet available. "
            f"Currently supported: {available}. {hint}"
        )

    def __init__(
        self,
        provider: str = "anthropic",
        config: Optional[Any] = None,
        *,
        api_key: Optional[str] = None,
        timeout: int = 600,
        instructions: str = "You are a helpful coding assistant.",
        on_tool_confirmation: Optional[Callable[[Dict[str, Any]], bool]] = None,
        on_custom_tool: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ):
        self._init_hosted_agent(
            provider=provider,
            api_key=api_key,
            config=config,
            timeout=timeout,
            instructions=instructions,
            on_tool_confirmation=on_tool_confirmation,
            on_custom_tool=on_custom_tool,
        )

    def _init_hosted_agent(
        self,
        provider: str = "anthropic",
        api_key: Optional[str] = None,
        config: Optional[Any] = None,
        timeout: int = 600,
        instructions: str = "You are a helpful coding assistant.",
        on_tool_confirmation: Optional[Callable[[Dict[str, Any]], bool]] = None,
        on_custom_tool: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ) -> None:
        self.provider = provider
        self.api_key = (
            api_key
            or os.getenv("ANTHROPIC_API_KEY")
            or os.getenv("CLAUDE_API_KEY")
        )
        self.timeout = timeout
        self.instructions = instructions
        self.on_tool_confirmation = on_tool_confirmation
        self.on_custom_tool = on_custom_tool

        # Accept ManagedConfig dataclass *or* plain dict
        if config is not None and not isinstance(config, dict):
            # Assume dataclass — preserve nested typed configs; serialize later
            from dataclasses import fields
            self._cfg = {f.name: getattr(config, f.name) for f in fields(config)}
        else:
            self._cfg: Dict[str, Any] = config or {}

        # Cached IDs for reuse across calls
        self.agent_id: Optional[str] = None
        self.agent_version: Optional[int] = None
        self.environment_id: Optional[str] = None
        self._session_id: Optional[str] = None
        self._client: Any = None

        # Guards check-then-create of cloud resources (agent/environment/
        # session) and lazy client init. Without these, concurrent execute()
        # calls on a shared instance both pass the "already created?" check and
        # both hit the REST API, orphaning (and billing for) the losing agent /
        # environment / session — save_ids() records only the winner, so a later
        # restart cannot reconcile the leak. Locks wrap only check+create+assign;
        # long-running stream reads never hold them.
        self._resource_lock = threading.Lock()
        self._client_lock = threading.Lock()

        # Usage tracking (accumulated per instance)
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        
        # Lazy-initialized managers
        self._vault_manager: Optional[VaultManager] = None
        self._deployment_manager: Optional[DeploymentManager] = None

    # ------------------------------------------------------------------
    # Client
    # ------------------------------------------------------------------
    def _get_client(self):
        """Lazy-init Anthropic client (double-checked locking)."""
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            try:
                import anthropic
            except ImportError:
                raise ImportError(
                    "anthropic SDK required for managed agents. "
                    "Install with: pip install 'anthropic>=0.94.0'"
                )
            if not self.api_key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY not set. "
                    "Export it or pass api_key= to ManagedAgent."
                )
            self._client = anthropic.Anthropic(
                api_key=self.api_key,
                timeout=self.timeout,
            )
            return self._client
    
    @property
    def vaults(self) -> VaultManager:
        """Lazy-initialized vault manager for OAuth credentials."""
        if self._vault_manager is None:
            client = self._get_client()
            self._vault_manager = VaultManager(client)
        return self._vault_manager

    @property
    def deployments(self) -> DeploymentManager:
        """Lazy-initialized manager for schedules that Anthropic runs."""
        if self._deployment_manager is None:
            self._deployment_manager = DeploymentManager(self._get_client())
        return self._deployment_manager

    # ------------------------------------------------------------------
    # Agent
    # ------------------------------------------------------------------
    def _ensure_agent(self) -> str:
        """Create agent if not cached, return agent_id (double-checked locking)."""
        if self.agent_id:
            return self.agent_id

        with self._resource_lock:
            if self.agent_id:
                return self.agent_id

            client = self._get_client()
            c = self._cfg

            kwargs: Dict[str, Any] = {
                "name": c.get("name", "Agent"),
                "model": c.get("model", "claude-haiku-4-5"),
                "system": c.get("system", self.instructions),
                "tools": c.get("tools", [{"type": "agent_toolset_20260401"}]),
            }
            # Optional description field
            if c.get("description"):
                kwargs["description"] = c["description"]
            # Optional fields — only send if non-empty
            if c.get("mcp_servers"):
                kwargs["mcp_servers"] = c["mcp_servers"]
            if c.get("skills"):
                kwargs["skills"] = c["skills"]
            if c.get("callable_agents"):
                kwargs["callable_agents"] = c["callable_agents"]
            if c.get("metadata"):
                kwargs["metadata"] = c["metadata"]

            agent = client.beta.agents.create(**kwargs)
            self.agent_id = agent.id
            self.agent_version = getattr(agent, "version", None)
            logger.info(
                "[managed] agent created: %s (v%s)", agent.id, self.agent_version
            )
            return self.agent_id

    # ------------------------------------------------------------------
    # Additional Agent API methods (fill gaps)
    # ------------------------------------------------------------------
    def retrieve_agent(self) -> Dict[str, Any]:
        """Retrieve agent definition and metadata."""
        if not self.agent_id:
            return {}
        client = self._get_client()
        agent = client.beta.agents.retrieve(self.agent_id)
        return {
            "id": getattr(agent, "id", None),
            "name": getattr(agent, "name", None),
            "model": getattr(agent, "model", None),
            "system": getattr(agent, "system", None),
            "version": getattr(agent, "version", None),
            "created_at": getattr(agent, "created_at", None),
            "updated_at": getattr(agent, "updated_at", None),
        }

    def list_agents(self, **kwargs) -> List[Dict[str, Any]]:
        """List all agents."""
        client = self._get_client()
        params: Dict[str, Any] = {}
        if "limit" in kwargs:
            params["limit"] = kwargs["limit"]
        agents = client.beta.agents.list(**params)
        result: List[Dict[str, Any]] = []
        for a in getattr(agents, "data", agents):
            result.append({
                "id": getattr(a, "id", None),
                "name": getattr(a, "name", None),
                "model": getattr(a, "model", None),
                "version": getattr(a, "version", None),
                "created_at": getattr(a, "created_at", None),
            })
        return result

    def archive_agent(self) -> None:
        """Archive the current agent."""
        if not self.agent_id:
            logger.warning("[managed] archive_agent called but no agent exists")
            return
        client = self._get_client()
        archived_id = self.agent_id
        client.beta.agents.archive(self.agent_id)
        # Clear cached state immediately after successful archive
        self.agent_id = None
        self.agent_version = None
        self._session_id = None
        logger.info("[managed] agent archived: %s", archived_id)

    def list_agent_versions(self) -> List[Dict[str, Any]]:
        """List all versions of the current agent."""
        if not self.agent_id:
            return []
        client = self._get_client()
        versions = client.beta.agents.versions.list(self.agent_id)
        result: List[Dict[str, Any]] = []
        for v in getattr(versions, "data", versions):
            result.append({
                "version": getattr(v, "version", None),
                "created_at": getattr(v, "created_at", None),
            })
        return result

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    def _ensure_environment(self) -> str:
        """Create environment if not cached, return environment_id (double-checked locking)."""
        if self.environment_id:
            return self.environment_id

        with self._resource_lock:
            if self.environment_id:
                return self.environment_id

            client = self._get_client()
            c = self._cfg

            # Handle typed networking config
            networking = c.get("networking", NetworkingConfig())
            if isinstance(networking, NetworkingConfig):
                networking_dict = {
                    "type": networking.type.value,
                }
                if networking.type == NetworkingType.LIMITED:
                    if networking.allowed_hosts:
                        networking_dict["allowed_hosts"] = networking.allowed_hosts
                    if networking.allow_mcp_servers is not None:
                        networking_dict["allow_mcp_servers"] = networking.allow_mcp_servers
                    if networking.allow_package_managers is not None:
                        networking_dict["allow_package_managers"] = networking.allow_package_managers
            else:
                networking_dict = networking

            env_config: Dict[str, Any] = {
                "type": "cloud",
                "networking": networking_dict,
            }

            # Handle typed packages config
            packages = c.get("packages")
            if packages:
                if isinstance(packages, PackagesConfig):
                    env_config["packages"] = packages.to_dict()
                else:
                    env_config["packages"] = packages

            environment = client.beta.environments.create(
                name=c.get("env_name", "praisonai-env"),
                config=env_config,
            )
            self.environment_id = environment.id
            logger.info("[managed] environment created: %s", environment.id)
            return self.environment_id

    # ------------------------------------------------------------------
    # Additional Environment API methods (fill gaps)
    # ------------------------------------------------------------------
    def retrieve_environment(self) -> Dict[str, Any]:
        """Retrieve environment definition and metadata."""
        if not self.environment_id:
            return {}
        client = self._get_client()
        env = client.beta.environments.retrieve(self.environment_id)
        return {
            "id": getattr(env, "id", None),
            "name": getattr(env, "name", None),
            "config": getattr(env, "config", None),
            "created_at": getattr(env, "created_at", None),
            "updated_at": getattr(env, "updated_at", None),
        }

    def list_environments(self, **kwargs) -> List[Dict[str, Any]]:
        """List all environments."""
        client = self._get_client()
        params: Dict[str, Any] = {}
        if "limit" in kwargs:
            params["limit"] = kwargs["limit"]
        environments = client.beta.environments.list(**params)
        result: List[Dict[str, Any]] = []
        for e in getattr(environments, "data", environments):
            result.append({
                "id": getattr(e, "id", None),
                "name": getattr(e, "name", None),
                "created_at": getattr(e, "created_at", None),
            })
        return result

    def archive_environment(self) -> None:
        """Archive the current environment."""
        if not self.environment_id:
            logger.warning("[managed] archive_environment called but no environment exists")
            return
        client = self._get_client()
        archived_id = self.environment_id
        client.beta.environments.archive(self.environment_id)
        # Clear cached state
        self.environment_id = None
        self._session_id = None
        logger.info("[managed] environment archived: %s", archived_id)

    def delete_environment(self) -> None:
        """Delete the current environment."""
        if not self.environment_id:
            logger.warning("[managed] delete_environment called but no environment exists")
            return
        client = self._get_client()
        client.beta.environments.delete(self.environment_id)
        logger.info("[managed] environment deleted: %s", self.environment_id)
        self.environment_id = None
        self._session_id = None

    # ------------------------------------------------------------------
    # Session
    # ------------------------------------------------------------------
    def _ensure_session(self) -> str:
        """Create session if not cached, return session_id (double-checked locking)."""
        if self._session_id:
            return self._session_id

        # Resolve dependent resources *before* taking the session lock. Each
        # _ensure_* acquires _resource_lock itself, and threading.Lock is not
        # reentrant, so nesting these calls inside the lock would deadlock.
        client = self._get_client()
        agent_id = self._ensure_agent()
        env_id = self._ensure_environment()

        with self._resource_lock:
            if self._session_id:
                return self._session_id

            c = self._cfg

            # Support agent version pinning
            agent_ref = agent_id
            if self.agent_version is not None:
                agent_ref = {
                    "type": "agent",
                    "id": agent_id,
                    "version": self.agent_version
                }

            kwargs: Dict[str, Any] = {
                "agent": agent_ref,
                "environment_id": env_id,
                "title": c.get("session_title", "PraisonAI session"),
            }
            if c.get("resources"):
                kwargs["resources"] = c["resources"]
            if c.get("vault_ids"):
                kwargs["vault_ids"] = c["vault_ids"]

            session = client.beta.sessions.create(**kwargs)
            self._session_id = session.id
            logger.info("[managed] session created: %s", session.id)
            return self._session_id

    # ------------------------------------------------------------------
    # Event processing helpers
    # ------------------------------------------------------------------
    def _answer_tool_event(self, client, session_id: str, event) -> Set[str]:
        """Send the replies a tool event waits for; return the id if it got one.

        A tool whose policy is ``always_ask`` arrives with
        ``evaluated_permission == "ask"``. It runs only if
        ``on_tool_confirmation`` says so, and is denied when there is none.
        A call the service denied itself (``"deny"``) is over: nothing to run or send.
        """
        permission = getattr(event, "evaluated_permission", None)
        if permission == "deny":
            return set()
        name = getattr(event, "name", "unknown")
        tool_input = getattr(event, "input", {})
        tool_use_id = getattr(event, "id", "")
        replies: List[Dict[str, Any]] = []

        approved = True
        if (
            permission == "ask"
            or getattr(event, "needs_confirmation", None) is True
        ):
            confirm = self.on_tool_confirmation
            approved = False
            if confirm:
                try:
                    answer = confirm({"name": name, "input": tool_input, "tool_use_id": tool_use_id})
                except Exception as exc:
                    logger.warning(
                        "[managed] Denied the tool %r: on_tool_confirmation failed: %s",
                        name, exc,
                    )
                    answer = False
                else:
                    if inspect.isawaitable(answer):
                        logger.warning(
                            "[managed] on_tool_confirmation must be a plain function, not async; denied %r",
                            name,
                        )
                        if inspect.iscoroutine(answer):
                            answer.close()
                        answer = False
                    elif not isinstance(answer, bool):
                        logger.warning(
                            "[managed] Denied the tool %r: on_tool_confirmation must return "
                            "True or False, not %s",
                            name, type(answer).__name__,
                        )
                approved = answer is True
            reply = {
                "type": "user.tool_confirmation",
                "tool_use_id": tool_use_id,
                "result": "allow" if approved else "deny",
            }
            if not confirm:
                logger.warning(
                    "[managed] Denied the tool %r: it needs approval and no on_tool_confirmation is set. "
                    "Pass on_tool_confirmation=<function that returns True or False> to decide yourself, "
                    "or give the tool the permission policy always_allow.", name)
                reply["deny_message"] = "Nobody is available to approve this tool."
            replies.append(reply)

        if approved and getattr(event, "type", None) == "agent.custom_tool_use":
            result = ""
            if self.on_custom_tool:
                try:
                    result = self.on_custom_tool(name, tool_input)
                    if inspect.iscoroutine(result):
                        from praisonaiagents.utils.async_bridge import run_coroutine_from_any_context
                        result = run_coroutine_from_any_context(result, timeout=None)
                except Exception as exc:
                    result = f"Error: {exc}"
                    logger.warning("[managed] custom tool error: %s", exc)
            replies.append({
                "type": "user.custom_tool_result",
                "custom_tool_use_id": tool_use_id,
                "content": [{"type": "text", "text": str(result)}],
            })

        if not replies:
            return set()
        client.beta.sessions.events.send(session_id, events=replies)
        return {tool_use_id} if tool_use_id else set()

    @staticmethod
    def _turn_is_over(event, answered: Set[str]) -> bool:
        """True when no more output follows for this prompt."""
        etype = getattr(event, "type", None)
        if etype == "session.status_idle":
            stop = getattr(event, "stop_reason", None)
            reason = getattr(stop, "type", None)
            if reason == "requires_action":
                waiting = set(getattr(stop, "event_ids", None) or [])
                if waiting and waiting <= answered:
                    return False
            if reason != "end_turn" and isinstance(reason, str):
                logger.warning("[managed] session stopped before the end of the turn: %s", reason)
            return True
        if etype == "session.error":
            err = getattr(event, "error", None)
            if getattr(getattr(err, "retry_status", None), "type", None) == "retrying":
                return False
            logger.error("[managed] session error: %s", getattr(err, "message", None) or str(err) or "Unknown error")
            return True
        return etype == "session.status_terminated"

    def _process_events(self, client, session_id, stream, *, collect: bool = True, stream_live: bool = False, emitter=None):
        """Walk the SSE stream and return (text_parts, tool_log).

        Handles:
        - ``agent.message``          → collect text
        - ``agent.tool_use``         → log tool invocations
        - ``agent.custom_tool_use``  → call ``on_custom_tool`` callback
        - ``session.status_idle``    → break, unless it waits for a tool reply
          that was sent (the session then goes on)
        - tool confirmation requests → call ``on_tool_confirmation``
        - usage tracking             → accumulate token counts

        Args:
            stream_live: If True, print text chunks to stdout as they arrive.
            emitter: ContextTraceEmitter for trace events.
        """
        import sys as _sys
        import time

        text_parts: List[str] = []
        tool_log: List[str] = []
        tool_start_times = {}  # Track tool start times for duration calculation
        answered: Set[str] = set()  # tool events that have had their reply

        for event in stream:
            etype = getattr(event, "type", None)

            if etype == "agent.message":
                for block in getattr(event, "content", []):
                    text = getattr(block, "text", None)
                    if text and collect:
                        text_parts.append(text)
                    if text and stream_live:
                        _sys.stdout.write(text)
                        _sys.stdout.flush()

            elif etype in ("agent.tool_use", "agent.mcp_tool_use"):
                name = getattr(event, "name", "unknown")
                tool_id = getattr(event, "id", "")
                tool_input = getattr(event, "input", {})
                
                tool_log.append(name)
                logger.debug("[managed] tool_use: %s", name)
                if stream_live:
                    _sys.stdout.write(f"\n[Using tool: {name}]\n")
                    _sys.stdout.flush()

                # Emit tool_call_start event
                if emitter:
                    agent_name = self._cfg.get("name", "Agent")
                    emitter.tool_call_start(agent_name, name, tool_input)
                    tool_start_times[tool_id] = time.time()

                if not tool_id or tool_id not in answered:
                    answered |= self._answer_tool_event(client, session_id, event)

                # Emit synthetic tool_call_end since Anthropic doesn't provide a direct end event
                # We emit this immediately after the tool_use event for now
                if emitter and tool_id in tool_start_times:
                    duration_ms = (time.time() - tool_start_times[tool_id]) * 1000
                    agent_name = self._cfg.get("name", "Agent")
                    emitter.tool_call_end(agent_name, name, duration_ms=duration_ms)
                    del tool_start_times[tool_id]

            elif etype == "agent.custom_tool_use":
                tool_id = getattr(event, "id", "")
                logger.debug("[managed] custom_tool_use: %s", getattr(event, "name", "custom_tool"))
                if not tool_id or tool_id not in answered:
                    answered |= self._answer_tool_event(client, session_id, event)

            elif self._turn_is_over(event, answered):
                break

            # Usage tracking (from event.usage or span.model_usage)
            usage = getattr(event, "usage", None) or getattr(event, "model_usage", None)
            if usage:
                in_t = getattr(usage, "input_tokens", 0)
                out_t = getattr(usage, "output_tokens", 0)
                if isinstance(in_t, int):
                    self.total_input_tokens += in_t
                if isinstance(out_t, int):
                    self.total_output_tokens += out_t

        if tool_log:
            logger.info("[managed] tools used: %s", tool_log)

        return text_parts, tool_log

    # ------------------------------------------------------------------
    # execute() — ManagedBackendProtocol
    # ------------------------------------------------------------------
    async def execute(self, prompt: str, **kwargs) -> str:
        """Execute prompt on managed infrastructure and return the full response.

        Runs the synchronous Anthropic SDK in a thread executor to stay async-safe.
        """
        return await self._execute_in_executor(self._execute_sync, prompt, **kwargs)

    def _execute_sync(self, prompt: str, stream_live: bool = False) -> str:
        """Synchronous execution using the SDK's native streaming.

        Args:
            stream_live: If True, print text chunks to stdout as they arrive
                         (token-by-token streaming). The full text is still returned.
        """
        import sys
        
        # Get context emitter (zero-overhead when no emitter is installed)
        try:
            from praisonaiagents.trace.context_events import get_context_emitter
            emitter = get_context_emitter()
        except ImportError:
            emitter = None

        client = self._get_client()
        session_id = self._ensure_session()
        agent_name = self._cfg.get("name", "Agent")

        # Emit agent_start event
        if emitter:
            emitter.agent_start(agent_name, {
                "input": prompt,
                "goal": self._cfg.get("system", self.instructions)
            })

        try:
            with client.beta.sessions.events.stream(session_id) as stream:
                client.beta.sessions.events.send(
                    session_id,
                    events=[{
                        "type": "user.message",
                        "content": [{"type": "text", "text": prompt}],
                    }],
                )
                text_parts, _ = self._process_events(
                    client, session_id, stream, collect=True,
                    stream_live=stream_live, emitter=emitter,
                )

            if stream_live:
                sys.stdout.write("\n")
                sys.stdout.flush()

            full_response = "".join(text_parts)
            
            # Emit llm_response event for aggregated text
            if emitter and full_response:
                emitter.llm_response(
                    agent_name, 
                    response_content=full_response,
                    prompt_tokens=self.total_input_tokens,
                    completion_tokens=self.total_output_tokens
                )

            return full_response
        
        finally:
            # Emit agent_end event
            if emitter:
                emitter.agent_end(agent_name)

    # ------------------------------------------------------------------
    # stream() — ManagedBackendProtocol (via ManagedBackendBase)
    # ------------------------------------------------------------------
    def _iter_events(self, session_id: str, prompt: str):
        """Yield agent-message text chunks off the Anthropic SSE stream.

        Runs on ``ManagedBackendBase.stream``'s producer thread, so the blocking
        SDK stream context is fine here.
        """
        client = self._get_client()
        with client.beta.sessions.events.stream(session_id) as s:
            client.beta.sessions.events.send(
                session_id,
                events=[{
                    "type": "user.message",
                    "content": [{"type": "text", "text": prompt}],
                }],
            )
            answered: Set[str] = set()
            for event in s:
                etype = getattr(event, "type", None)
                if etype == "agent.message":
                    for block in getattr(event, "content", []):
                        text = getattr(block, "text", None)
                        if text:
                            yield text
                elif etype in ("agent.tool_use", "agent.mcp_tool_use", "agent.custom_tool_use"):
                    tool_id = getattr(event, "id", "")
                    if not tool_id or tool_id not in answered:
                        answered |= self._answer_tool_event(client, session_id, event)
                elif self._turn_is_over(event, answered):
                    return

    # ------------------------------------------------------------------
    # Session management — ManagedBackendProtocol
    # ------------------------------------------------------------------
    def reset_session(self) -> None:
        """Discard cached session; next execute() creates a fresh one."""
        self._session_id = None

    def reset_all(self) -> None:
        """Discard all cached state (agent, environment, session, client)."""
        self.agent_id = None
        self.agent_version = None
        self.environment_id = None
        self._session_id = None
        self._client = None
        self._vault_manager = None
        self._deployment_manager = None
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    # ------------------------------------------------------------------
    # update_agent — ManagedBackendProtocol
    # ------------------------------------------------------------------
    def update_agent(self, **kwargs) -> None:
        """Update an existing managed agent's configuration.

        Wraps ``client.beta.agents.update(agent_id, ...)`` to change the
        system prompt, tools, model, etc. without recreating the agent.
        After update, a new session should be created (old one is stale).
        """
        if not self.agent_id:
            logger.warning("[managed] update_agent called but no agent exists yet")
            return
        client = self._get_client()
        if "version" not in kwargs and self.agent_version is not None:
            kwargs["version"] = self.agent_version
        updated = client.beta.agents.update(self.agent_id, **kwargs)
        self.agent_version = getattr(updated, "version", self.agent_version)
        logger.info(
            "[managed] agent updated: %s (v%s)", self.agent_id, self.agent_version
        )
        # Invalidate session — updated agent needs a fresh session
        self._session_id = None

    # ------------------------------------------------------------------
    # interrupt — ManagedBackendProtocol
    # ------------------------------------------------------------------
    def interrupt(self) -> None:
        """Send a user.interrupt event to the active session."""
        if not self._session_id:
            logger.warning("[managed] interrupt called but no active session")
            return
        client = self._get_client()
        client.beta.sessions.events.send(
            self._session_id,
            events=[{"type": "user.interrupt"}],
        )
        logger.info("[managed] interrupt sent to session %s", self._session_id)

    # ------------------------------------------------------------------
    # retrieve_session — ManagedBackendProtocol
    # ------------------------------------------------------------------
    def retrieve_session(self) -> Dict[str, Any]:
        """Retrieve current session metadata and usage from the API.
        
        Returns unified SessionInfo schema with all fields always present:
        - id: Session ID
        - status: Session status (idle, running, error, etc.)
        - title: Session title/name
        - usage: Token usage with input_tokens and output_tokens
        """
        from ._session_info import SessionInfo
        
        if not self._session_id:
            return SessionInfo().to_dict()
        
        client = self._get_client()
        sess = client.beta.sessions.retrieve(self._session_id)
        
        # Extract usage information
        usage = getattr(sess, "usage", None)
        usage_dict = {}
        if usage:
            usage_dict = {
                "input_tokens": getattr(usage, "input_tokens", 0),
                "output_tokens": getattr(usage, "output_tokens", 0),
            }
        
        session_info = SessionInfo(
            id=getattr(sess, "id", None) or self._session_id or "",
            status=getattr(sess, "status", None) or "unknown",
            title=getattr(sess, "title", None) or "",
            usage=usage_dict if usage_dict else None,
        )
        return session_info.to_dict()

    # ------------------------------------------------------------------
    # list_sessions — ManagedBackendProtocol
    # ------------------------------------------------------------------
    def list_sessions(self, **kwargs) -> List[Dict[str, Any]]:
        """List sessions for the current agent."""
        if not self.agent_id:
            return []
        client = self._get_client()
        params: Dict[str, Any] = {"agent_id": self.agent_id}
        if "limit" in kwargs:
            params["limit"] = kwargs["limit"]
        sessions = client.beta.sessions.list(**params)
        result: List[Dict[str, Any]] = []
        for s in getattr(sessions, "data", sessions):
            result.append({
                "id": getattr(s, "id", None),
                "status": getattr(s, "status", None),
                "title": getattr(s, "title", None),
            })
        return result

    # ------------------------------------------------------------------
    # Additional Session API methods (fill gaps)
    # ------------------------------------------------------------------
    def archive_session(self, session_id: Optional[str] = None) -> None:
        """Archive a session (current session if not specified)."""
        target_id = session_id or self._session_id
        if not target_id:
            logger.warning("[managed] archive_session called but no session specified")
            return
        client = self._get_client()
        client.beta.sessions.archive(target_id)
        logger.info("[managed] session archived: %s", target_id)
        if target_id == self._session_id:
            self._session_id = None

    def delete_session(self, session_id: Optional[str] = None) -> None:
        """Delete a session permanently (current session if not specified)."""
        target_id = session_id or self._session_id
        if not target_id:
            logger.warning("[managed] delete_session called but no session specified")
            return
        client = self._get_client()
        client.beta.sessions.delete(target_id)
        logger.info("[managed] session deleted: %s", target_id)
        if target_id == self._session_id:
            self._session_id = None

    # ------------------------------------------------------------------
    # Session resume — attach to a known Anthropic session ID
    # ------------------------------------------------------------------
    def resume_session(self, session_id: str) -> None:
        """Resume an existing Anthropic session by ID.

        Anthropic assigns session IDs (``sesn_...``).  You cannot pick your own.
        But if you saved the ID from a previous run, pass it here to continue
        that session and preserve its context/memory.

        Also calls ``_ensure_agent()`` and ``_ensure_environment()`` so that
        agent_id and environment_id are populated (needed for list_sessions etc.).
        They are fetched lazily on the next real API call.

        Example::

            managed = ManagedAgent()
            managed.resume_session("sesn_01AbCdEf...")
            agent = Agent(name="coder", backend=managed)
            result = agent.start("Continue where we left off", stream=True)
        """
        self._session_id = session_id
        logger.info("[managed] resuming session: %s", session_id)

    # ------------------------------------------------------------------
    # ID persistence helpers — save/restore all Anthropic-assigned IDs
    # ------------------------------------------------------------------
    def save_ids(self) -> Dict[str, Any]:
        """Return a dict of all current Anthropic-assigned IDs.

        Anthropic assigns all IDs (agent, environment, session) — you cannot
        define your own.  Use this to snapshot them after the first run so you
        can restore them in a later process and avoid re-creating resources.

        Example::

            ids = managed.save_ids()
            # persist ids however you like: json file, env var, DB, etc.
            import json, pathlib
            pathlib.Path("managed_ids.json").write_text(json.dumps(ids))
        """
        return {
            "agent_id": self.agent_id,
            "agent_version": self.agent_version,
            "environment_id": self.environment_id,
            "session_id": self._session_id,
        }

    def restore_ids(self, ids: Dict[str, Any]) -> None:
        """Restore previously saved Anthropic-assigned IDs.

        Lets you skip agent/environment/session creation on subsequent runs
        by reusing IDs from ``save_ids()``.

        Args:
            ids: Dict returned by a previous ``save_ids()`` call.

        Example::

            import json, pathlib
            ids = json.loads(pathlib.Path("managed_ids.json").read_text())
            managed = ManagedAgent(config=cfg)
            managed.restore_ids(ids)
            agent = Agent(name="coder", backend=managed)
            result = agent.start("Continue the previous task", stream=True)
        """
        self.agent_id = ids.get("agent_id")
        self.agent_version = ids.get("agent_version")
        self.environment_id = ids.get("environment_id")
        self._session_id = ids.get("session_id")
        logger.info(
            "[managed] IDs restored — agent: %s  env: %s  session: %s",
            self.agent_id, self.environment_id, self._session_id,
        )

    # ------------------------------------------------------------------
    # PraisonAI session linkage
    # ------------------------------------------------------------------
    @property
    def session_id(self) -> Optional[str]:
        """The current Anthropic session ID (``sesn_...``)."""
        return self._session_id

    @property
    def managed_session_id(self) -> Optional[str]:
        """Backward-compatible alias for ``session_id``."""
        return self._session_id


# ---------------------------------------------------------------------------
# Tool mapping helpers
# ---------------------------------------------------------------------------
from ._tool_aliases import TOOL_ALIAS_MAP


def __getattr__(name):
    # Older names that were importable from this module.
    if name in ('AnthropicManagedAgent', 'ManagedConfig'):
        from . import managed_agents

        return getattr(managed_agents, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
