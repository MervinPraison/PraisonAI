"""
Policy Engine for PraisonAI Agents.

Manages and evaluates policies for execution control.
"""

import sys

from praisonaiagents._logging import get_logger
from typing import Optional, List, Dict, Any

from .types import PolicyAction, PolicyResult
from .policy import Policy, PolicyRule
from .config import PolicyConfig

logger = get_logger(__name__)


def _normalize_host(host: str) -> str:
    """Normalize a hostname for consistent egress matching.

    DNS hostnames are case-insensitive and a single trailing dot denotes the
    root; treating ``API.Example.com.`` and ``api.example.com`` as the same
    host prevents policy bypass via case/trailing-dot variants.
    """
    if not isinstance(host, str):
        return host
    return host.strip().rstrip(".").lower()

class PolicyEngine:
    """
    Policy Engine for execution control.
    
    Manages policies and evaluates them against resources
    to determine what actions are allowed.
    
    Example:
        engine = PolicyEngine()
        
        # Add a policy to block delete operations
        engine.add_policy(Policy(
            name="no_delete",
            rules=[
                PolicyRule(
                    action=PolicyAction.DENY,
                    resource="tool:delete_*",
                    reason="Delete operations are not allowed"
                )
            ]
        ))
        
        # Check if action is allowed
        result = engine.check("tool:delete_file", {})
        if not result.allowed:
            print(f"Denied: {result.reason}")
    """
    
    def __init__(self, config: Optional[PolicyConfig] = None):
        """
        Initialize the policy engine.
        
        Args:
            config: Engine configuration
        """
        self.config = config or PolicyConfig()
        self._policies: Dict[str, Policy] = {}
        self._add_config_rules()
    
    def _add_config_rules(self):
        """Enforce ``config.rules`` and, with ``learn=True``, the rules file."""
        # Both rank below every policy added with ``add_policy``, so neither
        # overrides a deny that the program configured. Saved "always allow"
        # answers come last.
        self._add_rules_policy("config_rules", self.config.rules, priority=1 - sys.maxsize)
        if self.config.learn:
            self._add_rules_policy(
                "learned_rules", self.config.load_learned_rules(), priority=-sys.maxsize
            )
    
    def _add_rules_policy(self, name: str, entries: Optional[List[Any]], priority: int = 0):
        """Add *entries* (rule dicts or ``PolicyRule`` objects) as one policy."""
        rules = []
        for entry in entries or []:
            # PolicyRule objects are kept as they are so ``condition`` survives.
            if not isinstance(entry, PolicyRule):
                # Without a resource a rule matches everything, so a misspelled
                # key must not go unnoticed.
                resource = entry.get("resource", entry.get("match"))
                if not isinstance(resource, str) or not resource.strip():
                    raise ValueError(f"{name}: rule needs a non-empty 'resource' or 'match': {entry!r}")
                entry = Policy.from_dict({"name": name, "rules": [entry]}).rules[0]
            rules.append(entry)
        if rules:
            self.add_policy(Policy(name=name, rules=rules, priority=priority))
    
    @property
    def policies(self) -> List[Policy]:
        """Get all policies sorted by priority."""
        return sorted(
            self._policies.values(),
            key=lambda p: p.priority,
            reverse=True
        )
    
    def add_policy(self, policy: Policy):
        """
        Add a policy to the engine.
        
        Args:
            policy: Policy to add
        """
        self._policies[policy.name] = policy
        logger.debug(f"Added policy: {policy.name}")
    
    def remove_policy(self, name: str) -> bool:
        """
        Remove a policy by name.
        
        Args:
            name: Policy name
            
        Returns:
            True if removed, False if not found
        """
        if name in self._policies:
            del self._policies[name]
            logger.debug(f"Removed policy: {name}")
            return True
        return False
    
    def get_policy(self, name: str) -> Optional[Policy]:
        """Get a policy by name."""
        return self._policies.get(name)
    
    def enable_policy(self, name: str) -> bool:
        """Enable a policy."""
        policy = self._policies.get(name)
        if policy:
            policy.enabled = True
            return True
        return False
    
    def disable_policy(self, name: str) -> bool:
        """Disable a policy."""
        policy = self._policies.get(name)
        if policy:
            policy.enabled = False
            return True
        return False
    
    def check(
        self,
        resource: str,
        context: Optional[Dict[str, Any]] = None
    ) -> PolicyResult:
        """
        Check if an action is allowed.
        
        Args:
            resource: Resource identifier (e.g., "tool:read_file")
            context: Additional context for policy evaluation
            
        Returns:
            PolicyResult indicating if action is allowed
        """
        if not self.config.enabled:
            return PolicyResult.allow("Policy engine disabled")
        
        context = context or {}
        
        # Evaluate policies in priority order
        for policy in self.policies:
            result = policy.evaluate(resource, context)
            if result is not None:
                if self.config.log_decisions:
                    logger.info(
                        f"Policy decision: {result.action.value} for {resource} "
                        f"(policy: {result.policy_name}, reason: {result.reason})"
                    )
                return result
        
        # No policy matched - use default action
        if self.config.strict_mode:
            return PolicyResult.deny(
                "No policy matched and strict mode is enabled"
            )
        if str(self.config.default_action).lower() == "deny":
            return PolicyResult.deny("No policy matched; default action is deny")
        
        return PolicyResult.allow("No policy matched")
    
    def check_tool(
        self,
        tool_name: str,
        tool_input: Optional[Dict[str, Any]] = None
    ) -> PolicyResult:
        """
        Check if a tool execution is allowed.
        
        Args:
            tool_name: Name of the tool
            tool_input: Tool input parameters
            
        Returns:
            PolicyResult
        """
        return self.check(
            f"tool:{tool_name}",
            {"tool_name": tool_name, "tool_input": tool_input or {}}
        )
    
    def check_server_tool(
        self,
        offered: str,
        own: str,
        tool_input: Optional[Dict[str, Any]] = None,
        own_allows: bool = False
    ) -> PolicyResult:
        """
        Check an MCP tool offered as ``<prefix>_<own>`` under both of its names.
        
        What denies either name denies the tool. A rule that covers both names
        counts for *offered* only, as does an allow unless *own_allows*.
        """
        checks = [(name, self.check_tool(name, tool_input)) for name in (offered, own)]
        allowed = [result for _, result in checks if result.allowed]
        if len(allowed) != 1:
            return checks[0][1]
        name, denied = next(check for check in checks if not check[1].allowed)
        if name == offered and not own_allows:
            return denied
        
        def covers(rule, n):
            return rule.matches(f"tool:{n}", {"tool_name": n, "tool_input": tool_input or {}})
        
        # The first rule about this name alone decides. Without one, a rule for
        # both names or the default action denied it, which the allow outweighs.
        other = own if name == offered else offered
        rules = (r for policy in self.policies if policy.enabled for r in policy.rules)
        rule = next((r for r in rules if covers(r, name) and not covers(r, other)), None)
        result = rule.evaluate(f"tool:{name}", {"tool_name": name, "tool_input": tool_input or {}}) if rule else None
        return allowed[0] if result is None or result.allowed else result
    
    def check_file(
        self,
        operation: str,
        file_path: str
    ) -> PolicyResult:
        """
        Check if a file operation is allowed.
        
        Args:
            operation: Operation type (read, write, delete)
            file_path: Path to the file
            
        Returns:
            PolicyResult
        """
        return self.check(
            f"file:{operation}",
            {"operation": operation, "file_path": file_path}
        )
    
    def check_network(
        self,
        host: str,
        context: Optional[Dict[str, Any]] = None
    ) -> PolicyResult:
        """
        Check if an outbound network request to a host is allowed.
        
        This is the deterministic egress decision every outbound request
        (tool HTTP call, MCP request, provider/LLM call) can be routed
        through. It mirrors ``check_tool``/``check_file`` and evaluates a
        ``net:<host>`` resource against the configured policies.
        
        Args:
            host: Destination host (e.g., "api.example.com")
            context: Additional context (e.g., purpose, agent_id)
            
        Returns:
            PolicyResult indicating if the egress is allowed
        """
        normalized = _normalize_host(host)
        # Destination host stays authoritative: a caller-supplied context can
        # add metadata but must not override the host seen by rule conditions.
        return self.check(
            f"net:{normalized}",
            {**(context or {}), "host": normalized}
        )
    
    def clear(self):
        """Remove all policies."""
        self._policies.clear()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert engine state to dictionary."""
        return {
            "config": {
                "enabled": self.config.enabled,
                "default_action": self.config.default_action,
                "strict_mode": self.config.strict_mode
            },
            "policies": [p.to_dict() for p in self.policies]
        }
    
    def load_from_dict(self, data: Dict[str, Any]):
        """Load policies from a dictionary.

        ``default_action`` and ``strict_mode`` are read from the top level or
        from a ``config`` block (the shape ``to_dict`` writes).
        """
        settings = {**data, **(data.get("config") or {})}
        if "default_action" in settings:
            self.config.default_action = settings["default_action"]
        if "strict_mode" in settings:
            self.config.strict_mode = bool(settings["strict_mode"])
        for policy_data in data.get("policies", []):
            policy = Policy.from_dict(policy_data)
            self.add_policy(policy)
    
    def load_from_yaml(self, filepath: str) -> None:
        """Load policies from a YAML file.
        
        Args:
            filepath: Path to YAML policy file
            
        Raises:
            ImportError: If PyYAML is not installed
            FileNotFoundError: If the file doesn't exist
            ValueError: If the YAML is malformed or invalid
            
        Example YAML format:
            policies:
              - name: deny_shell
                priority: 100
                rules:
                  - match: "tool:shell_*"
                    action: deny
                    reason: "Shell tools disabled"
        """
        try:
            import yaml
        except ImportError:
            raise ImportError(
                "PyYAML is required for YAML policy loading. "
                "Install with: pip install pyyaml"
            )
        
        import os
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Policy file not found: {filepath}")
        
        try:
            with open(filepath, 'r') as f:
                data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"Invalid YAML in policy file: {e}")
        
        if data is None:
            raise ValueError("Policy file is empty")
        
        if not isinstance(data, dict):
            raise ValueError("Policy file must contain a YAML dictionary")
        
        self.load_from_dict(data)

# Convenience functions for common policies

def create_deny_tools_policy(
    tool_patterns: List[str],
    name: str = "deny_tools",
    reason: str = "Tool not allowed"
) -> Policy:
    """
    Create a policy that denies specific tools.
    
    Args:
        tool_patterns: List of tool name patterns to deny
        name: Policy name
        reason: Reason for denial
        
    Returns:
        Policy
    """
    rules = [
        PolicyRule(
            action=PolicyAction.DENY,
            resource=f"tool:{pattern}",
            reason=reason,
            name=f"deny_{pattern}"
        )
        for pattern in tool_patterns
    ]
    
    return Policy(name=name, rules=rules)

def create_allow_tools_policy(
    tool_patterns: List[str],
    name: str = "allow_tools"
) -> Policy:
    """
    Create a policy that allows specific tools.
    
    Args:
        tool_patterns: List of tool name patterns to allow
        name: Policy name
        
    Returns:
        Policy
    """
    rules = [
        PolicyRule(
            action=PolicyAction.ALLOW,
            resource=f"tool:{pattern}",
            name=f"allow_{pattern}"
        )
        for pattern in tool_patterns
    ]
    
    return Policy(name=name, rules=rules, priority=10)

def create_network_policy(
    allow_hosts: Optional[List[str]] = None,
    deny_hosts: Optional[List[str]] = None,
    name: str = "network_egress"
) -> Policy:
    """
    Create a network-egress policy for outbound host access.
    
    Semantics (evaluated by ``PolicyEngine.check_network``):
    - ``deny_hosts`` wins: a match on the deny-list is always denied.
    - A non-empty ``allow_hosts`` means default-deny: only hosts matching
      the allow-list are permitted; everything else is denied.
    - If ``allow_hosts`` is empty/None, hosts not on the deny-list fall
      through to the engine's default action (allow unless strict_mode).
    
    Host patterns support fnmatch wildcards (e.g. ``*.mycorp.com``).
    
    Args:
        allow_hosts: Hosts permitted egress (non-empty => default-deny)
        deny_hosts: Hosts always denied (takes precedence over allow)
        name: Policy name
        
    Returns:
        Policy
    """
    # Normalize patterns so they match the normalized host that
    # ``check_network`` evaluates (case-insensitive, no trailing dot).
    allow_hosts = [_normalize_host(h) for h in (allow_hosts or [])]
    deny_hosts = [_normalize_host(h) for h in (deny_hosts or [])]
    rules: List[PolicyRule] = []
    
    # Deny-list wins: highest priority.
    for pattern in deny_hosts:
        rules.append(PolicyRule(
            action=PolicyAction.DENY,
            resource=f"net:{pattern}",
            reason=f"Host denied by egress policy: {pattern}",
            name=f"deny_host_{pattern}",
            priority=100
        ))
    
    if allow_hosts:
        # Allow the listed hosts...
        for pattern in allow_hosts:
            rules.append(PolicyRule(
                action=PolicyAction.ALLOW,
                resource=f"net:{pattern}",
                name=f"allow_host_{pattern}",
                priority=10
            ))
        # ...and default-deny everything else.
        rules.append(PolicyRule(
            action=PolicyAction.DENY,
            resource="net:*",
            reason="Host not in egress allow-list",
            name="deny_host_default",
            priority=0
        ))
    
    return Policy(name=name, rules=rules, priority=100)

def create_read_only_policy(name: str = "read_only") -> Policy:
    """
    Create a read-only policy that denies write operations.
    
    Args:
        name: Policy name
        
    Returns:
        Policy
    """
    return Policy(
        name=name,
        rules=[
            PolicyRule(
                action=PolicyAction.DENY,
                resource="file:write",
                reason="Write operations not allowed in read-only mode",
                name="deny_write"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="file:delete",
                reason="Delete operations not allowed in read-only mode",
                name="deny_delete"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:write_*",
                reason="Write tools not allowed in read-only mode",
                name="deny_write_tools"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:*_write*",
                reason="Write tools not allowed in read-only mode",
                name="deny_write_tools_suffix"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:delete_*",
                reason="Delete tools not allowed in read-only mode",
                name="deny_delete_tools"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:*_delete*",
                reason="Delete tools not allowed in read-only mode",
                name="deny_delete_tools_suffix"
            ),
            # Other built-in mutating tools shipped by the SDK
            # (edit_file, apply_patch, copy_file, move_file, append_file, ...)
            # whose names don't contain "write"/"delete".
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:edit_*",
                reason="Edit tools not allowed in read-only mode",
                name="deny_edit_tools"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:apply_patch*",
                reason="Patch tools not allowed in read-only mode",
                name="deny_patch_tools"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:copy_*",
                reason="Copy tools not allowed in read-only mode",
                name="deny_copy_tools"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:move_*",
                reason="Move tools not allowed in read-only mode",
                name="deny_move_tools"
            ),
            PolicyRule(
                action=PolicyAction.DENY,
                resource="tool:append_*",
                reason="Append tools not allowed in read-only mode",
                name="deny_append_tools"
            ),
        ],
        priority=100
    )
