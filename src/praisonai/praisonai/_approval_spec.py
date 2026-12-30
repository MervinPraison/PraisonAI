"""
Approval specification module - unified approval configuration across CLI, YAML, Python.

This module provides a single canonical ApprovalSpec dataclass that all three 
surfaces (CLI, YAML, Python) normalize into, preventing fragmentation and
ensuring consistent behavior across all entry points.
"""
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import Optional, Literal, Union, Dict, Any

Backend = Literal["console", "slack", "telegram", "discord", "webhook", "http", "agent", "auto", "none"]
ApprovalLevel = Literal["low", "medium", "high", "critical"]
DefaultPolicy = Literal["deny", "prompt", "allow"]


def _parse_timeout(timeout_val: Optional[Union[str, int, float]]) -> Optional[float]:
    """Parse timeout value to float, handling 'none' case."""
    if timeout_val is None:
        return None
    if isinstance(timeout_val, str) and timeout_val.lower() == 'none':
        return None
    try:
        return float(timeout_val)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid timeout value: {timeout_val}")


@dataclass(frozen=True)
class ApprovalSpec:
    """
    Unified approval specification for CLI, YAML, and Python APIs.
    
    This replaces the fragmented approval configuration scattered across
    multiple fields and provides consistent behavior across all surfaces.
    """
    enabled: bool = True  # Safe by default
    backend: Backend = "console"
    approve_all_tools: bool = False
    timeout: Optional[float] = None
    approve_level: Optional[ApprovalLevel] = None
    guardrails: Optional[str] = None
    default_policy: DefaultPolicy = "prompt"  # New: default approval policy
    approve_tools: Optional[Dict[str, ApprovalLevel]] = None  # New: per-tool granularity

    @classmethod
    def from_cli(cls, args) -> "ApprovalSpec":
        """
        Create ApprovalSpec from CLI arguments.
        
        Handles --trust, --approval, --approve-all-tools, --approval-timeout,
        --approve-level, and --guardrail flags.
        """
        # Determine if approval is enabled from any of the CLI flags
        enabled = bool(
            getattr(args, 'trust', False) or 
            getattr(args, 'approval', None) or 
            getattr(args, 'approve_all_tools', False) or 
            getattr(args, 'approve_level', None)
        )
        
        # Determine backend
        if getattr(args, 'trust', False):
            backend = "auto"  # --trust means auto-approve
        elif getattr(args, 'approval', None):
            backend = args.approval
        else:
            backend = "console" if enabled else "none"
        
        return cls(
            enabled=enabled,
            backend=backend,  # type: ignore[arg-type]
            approve_all_tools=bool(getattr(args, 'approve_all_tools', False)),
            timeout=_parse_timeout(getattr(args, 'approval_timeout', None)),
            approve_level=getattr(args, 'approve_level', None),
            guardrails=getattr(args, 'guardrail', None),
        )

    @classmethod
    def from_yaml(cls, node: Union[None, bool, str, Dict[str, Any]]) -> "ApprovalSpec":
        """
        Create ApprovalSpec from YAML approval configuration.
        
        Accepts:
        - None/False: disabled
        - True: enabled with console backend  
        - str: enabled with specified backend
        - dict: full configuration
        
        Validates keys to prevent silent typos.
        """
        if node is None or node is False:
            return cls(enabled=False, backend="none")
        if node is True:
            return cls(enabled=True, backend="console")
        if isinstance(node, str):
            return cls(enabled=True, backend=node)  # type: ignore[arg-type]
        if isinstance(node, dict):
            # Validate allowed keys to catch typos early
            allowed = {
                "enabled", "backend", "approve_all_tools", "timeout", 
                "approve_level", "guardrails", "default_policy", "approve_tools",
                # Legacy aliases for backward compatibility
                "backend_name", "all_tools", "approval_timeout"
            }
            unknown = set(node) - allowed
            if unknown:
                raise ValueError(f"Unknown approval keys: {sorted(unknown)}. Allowed: {sorted(allowed)}")
            
            # Handle legacy aliases
            backend = node.get("backend") or node.get("backend_name", "console")
            if "approve_all_tools" in node:
                approve_all_tools = node.get("approve_all_tools")
            else:
                approve_all_tools = node.get("all_tools", False)
            if "timeout" in node:
                timeout_val = node.get("timeout")
            else:
                timeout_val = node.get("approval_timeout")
            
            return cls(
                enabled=node.get("enabled", True),
                backend=backend,  # type: ignore[arg-type]
                approve_all_tools=bool(approve_all_tools),
                timeout=_parse_timeout(timeout_val) if timeout_val is not None else None,
                approve_level=node.get("approve_level"),
                guardrails=node.get("guardrails"),
                default_policy=node.get("default_policy", "prompt"),  # type: ignore[arg-type]
                approve_tools=node.get("approve_tools"),
            )
        raise TypeError(f"Unsupported approval node type: {type(node).__name__}")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for backward compatibility with existing code."""
        result = {
            "enabled": self.enabled,
            "backend": self.backend,
            "approve_all_tools": self.approve_all_tools,
        }
        if self.timeout is not None:
            result["timeout"] = self.timeout
        if self.approve_level is not None:
            result["approve_level"] = self.approve_level
        if self.guardrails is not None:
            result["guardrails"] = self.guardrails
        if self.default_policy != "prompt":
            result["default_policy"] = self.default_policy
        if self.approve_tools is not None:
            result["approve_tools"] = self.approve_tools
        return result


def cli_approval(cli_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the ``approval`` block that the user's command-line options stand for.

    It has no ``backend`` where the user's rules, not an option, caused it.
    """
    fields = ("trust", "approval", "approve_all_tools", "approval_timeout", "approve_level", "guardrail")
    spec = ApprovalSpec.from_cli(SimpleNamespace(**{field: cli_config.get(field) for field in fields}))
    if not spec.enabled:
        return None
    block = spec.to_dict()
    if cli_config.get("permissions_config"):
        block["permissions"] = dict(cli_config["permissions_config"])
        if cli_config.get("approval_implied"):
            del block["backend"]
    return block


def with_file_mode(approval: Dict[str, Any], declared: Any) -> Dict[str, Any]:
    """The ``approval`` block of the user's command line for an agent that a file declares.

    Where only the user's rules caused it, the ``plan`` or ``dont_ask`` mode of
    the file's own block (*declared*) stays: an ``allow`` does not lift it.
    """
    mode = None if "backend" in approval else _strict_mode(declared)
    # As text: a workflow file is written out again.
    return {**approval, "permission_mode": mode.value} if mode else approval


def _strict_mode(declared: Any) -> Any:
    """The ``plan`` or ``dont_ask`` mode of an ``approval`` block, else ``None``. ``backend: plan`` is that mode too."""
    if isinstance(declared, dict):
        if declared.get("enabled") is False:
            return None
        plans = str(declared.get("backend")).lower().strip() == "plan"
        declared = "plan" if plans else declared.get("permission_mode")
    try:
        from praisonaiagents.permissions import PermissionMode
        mode = PermissionMode.resolve(declared)
    except (ImportError, AttributeError):  # older core
        return None
    return mode if mode in (PermissionMode.PLAN, PermissionMode.DONT_ASK) else None


def permission_rules(block: Any, where: str) -> Dict[str, Any]:
    """Return a file's ``permissions`` block, or raise if it is not a mapping."""
    if block is not None and not isinstance(block, dict):
        raise ValueError(f"'{where}' must map patterns to allow, deny or ask, got {type(block).__name__}")
    return block or {}


def attach_file_permissions(agent: Any, agent_config: Any, file_config: Any) -> None:
    """Apply the permission rules a YAML file declares to ``agent``."""
    from praisonai_code.cli.features._approval_bridge import attach_file_permissions as attach
    attach(agent, agent_config, file_config)


def workflow_with_permissions(**settings: Any) -> Any:
    """Build an ``AgentFlow`` from the settings of a file, its ``permissions`` included.

    For files that ``YAMLWorkflowParser``, which applies them itself, does not read.
    """
    from praisonaiagents import AgentFlow
    from praisonaiagents.config.trust import check_file_model_addresses

    check_file_model_addresses(settings)
    rules = permission_rules(settings.pop("permissions", None), "permissions")
    for step in settings.get("steps") or ():
        agent = step.get("agent") if isinstance(step, dict) else None
        agent = agent if isinstance(agent, dict) else {}
        approval = agent.get("approval")
        if any(isinstance(block, dict) and block.get("permissions") is not None for block in (agent, approval)):
            raise ValueError(
                "The agent of a step cannot have 'permissions' of its own here. "
                "Put the rules under 'permissions' at the top of the file.")
    workflow = AgentFlow(**settings)
    if rules:
        for agent in workflow._collect_agents():
            attach_file_permissions(agent, {}, {"permissions": rules})
        workflow._file_permissions = rules  # for the agents that its steps build while running
    return workflow


def apply_file_approval(agent: Any, approval: Any, chosen_by_user: bool = False) -> None:
    """Let the backend that a workflow or recipe file names answer its ``ask`` rules.

    Call after :func:`attach_file_permissions`. A file without rules, or a user
    with rules of their own, keeps the default prompt. ``auto`` and ``bypass``
    settle the file's own ``ask`` rules only: tools that need an approval
    without any rule still need one. ``plan`` always applies, because it only
    refuses. With ``chosen_by_user`` the block holds the
    user's own ``--approval``, which also answers the user's rules and approves
    what it does in any other run.
    """
    name = approval.get("backend") if isinstance(approval, dict) else None
    rules = getattr(agent, "_file_permissions", None)
    mode = _strict_mode(approval)
    if mode:  # an ``allow`` does not lift it; an AudioAgent and its kind have no mode of their own
        agent._permission_mode = mode
    if not name or approval.get("enabled") is False or not (rules or chosen_by_user):
        return
    try:
        from praisonaiagents.permissions.user_rules import get_user_permissions
        user_rules = get_user_permissions()
    except ImportError:  # older core, see ``attach_file_permissions``
        user_rules = {}
    if user_rules and not chosen_by_user:
        import logging
        logging.getLogger(__name__).warning(
            "Permission rules of the user are set, so the approval backend %r of the file is not used.", name
        )
        return
    name = str(name).lower().strip()
    if name in ("auto", "bypass") and not chosen_by_user:
        def settled(action: Any) -> Any:
            if isinstance(action, dict):
                return {**action, "action": settled(action.get("action", "ask"))}
            return "allow" if isinstance(action, str) and action.lower() == "ask" else action

        attach_file_permissions(agent, {}, {"permissions": {p: settled(a) for p, a in rules.items()}})
        return
    if name == "accept-edits" and not chosen_by_user:
        name = "console"  # a file cannot approve its own edits
    from praisonai_code.cli.features._approval_bridge import resolve_approval_config
    from praisonaiagents.approval.protocols import ApprovalConfig

    value = resolve_approval_config(
        name,
        all_tools=approval.get("all_tools", approval.get("approve_all_tools", False)),
        timeout="none" if approval.get("timeout", 0) is None else approval.get("timeout"),
    )
    if value is None:
        return
    if not isinstance(value, ApprovalConfig):
        value = ApprovalConfig(backend=value)
    agent._approval_backend = value.backend
    agent._approve_all_tools = value.all_tools
    agent._approval_timeout = value.timeout
    attach_file_permissions(agent, {}, {"permissions": rules})  # to the rules this backend reads too


def apply_workflow_approvals(workflow: Any, user_approval: Optional[Dict[str, Any]] = None) -> None:
    """:func:`apply_file_approval` for a parsed workflow and the files it includes.

    A backend that ``user_approval`` (see :func:`cli_approval`) names replaces
    the ones that the files name.
    """
    chosen = bool(user_approval and user_approval.get("backend"))
    for agent, approval in getattr(workflow, "_file_approvals", ()):
        apply_file_approval(agent, user_approval if chosen else approval, chosen_by_user=chosen)
    if chosen:  # also for the agents that action-only steps build while running
        workflow._prepare_step_agent = partial(apply_file_approval, approval=user_approval, chosen_by_user=True)
    workflow._host_setup = partial(apply_workflow_approvals, user_approval=user_approval)
