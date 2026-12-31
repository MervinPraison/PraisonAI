"""
Configuration validator with fail-fast validation and aggregated error reporting.
"""

import os

import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from pydantic import ValidationError

from .schema import YAMLConfig, ValidationResult, AgentConfig, TaskConfig
from ..tool_resolver import ToolResolver


# Field names are derived from the Pydantic schema so there is a single source
# of truth. Adding a field to the schema automatically teaches the validator
# about it — no parallel hand-maintained set to drift out of sync.
_KNOWN_TOP_LEVEL = frozenset(YAMLConfig.model_fields.keys())
# Agent-only fields. TaskConfig fields are intentionally NOT unioned in: an
# agent declaration with a task-only key (``expected_output``, ``output_file``,
# ``async_execution``, ``context``, ``condition``) is a genuine mistake the
# runtime ignores, so it must still warn. ``name`` is accepted as an alias the
# runtime tolerates but the schema doesn't declare.
_KNOWN_AGENT_FIELDS = frozenset(AgentConfig.model_fields.keys()) | {"name"}
# Task fields, likewise schema-derived. The extras are task keys the runtime
# reads beyond TaskConfig, so they must not warn: ``name`` names a task in the
# top-level ``tasks:`` list form, and the CrewAI adapter reads the rest from
# the task mapping (framework_adapters/crewai_adapter.py).
_KNOWN_TASK_FIELDS = frozenset(TaskConfig.model_fields.keys()) | {
    "name",
    "config",
    "output_json",
    "output_pydantic",
    "callback",
    "human_input",
    "create_directory",
}
# Task keys that only the workflow parser reads, from tasks under a role
# (workflows/yaml_parser.py, _extract_steps_from_roles). A team ignores them, except
# ``guardrail``, which a team checks as it checks ``guardrails``.
_WORKFLOW_TASK_FIELDS = _KNOWN_TASK_FIELDS | {
    "action",
    "guardrail",
    "max_retries",
    "on_error",
    "retry_delay",
    "skip_on_failure",
}


def runs_as_workflow(config: Dict[str, Any]) -> bool:
    """True when ``praisonai file.yaml`` runs this configuration as a workflow, not as a team."""
    return (
        config.get('process', 'sequential') == 'workflow'
        or ('steps' in config and 'workflow' in config)
        or config.get('type') in ('job', 'hybrid')
    )


class ConfigValidator:
    """Validator for YAML configuration with schema and cross-reference validation."""
    
    def __init__(self, tool_resolver: Optional[ToolResolver] = None):
        """Initialize validator with optional tool resolver.
        
        Args:
            tool_resolver: Tool resolver for validating tool references.
                Defaults to the shared (scope-aware) resolver the runtime
                generator uses, so validation and execution agree.
        """
        if tool_resolver is None:
            from ..tool_resolver import _get_default_resolver
            tool_resolver = _get_default_resolver()
        self.tool_resolver = tool_resolver
    
    def validate_yaml_string(self, yaml_content: str, strict: bool = False) -> ValidationResult:
        """Validate YAML configuration from string.
        
        Args:
            yaml_content: YAML configuration as string
            strict: If True, treat warnings as errors
            
        Returns:
            ValidationResult with errors and warnings
        """
        try:
            config_dict = yaml.safe_load(yaml_content)
        except yaml.YAMLError as e:
            return ValidationResult(
                valid=False,
                errors=[f"YAML syntax error: {e}"]
            )
        
        return self._validate_as_run(config_dict, strict)
    
    def validate_yaml_file(self, file_path: str, strict: bool = False) -> ValidationResult:
        """Validate YAML configuration from file.
        
        Args:
            file_path: Path to YAML file
            strict: If True, treat warnings as errors
            
        Returns:
            ValidationResult with errors and warnings
        """
        path = Path(file_path)
        
        if not path.exists():
            return ValidationResult(
                valid=False,
                errors=[f"File not found: {file_path}"]
            )
        
        try:
            from praisonaiagents.utils.text_file import open_text
            with open_text(path) as f:
                config_dict = yaml.safe_load(f)
        except yaml.YAMLError as e:
            return ValidationResult(
                valid=False,
                errors=[f"YAML syntax error in {file_path}: {e}"]
            )
        except Exception as e:
            return ValidationResult(
                valid=False,
                errors=[f"Error reading file {file_path}: {e}"]
            )
        
        return self._validate_as_run(config_dict, strict, file_path)

    def _validate_as_run(self, config: Any, strict: bool, file_path: Optional[str] = None) -> ValidationResult:
        """Validate the configuration that a run makes of the YAML."""
        prefix = f"{file_path}: " if file_path else ""
        try:
            config, duplicates = self._as_the_run_reads_it(config)
        except ValueError as e:
            return ValidationResult(valid=False, errors=[f"{prefix}{e}"])
        result = self.validate_config(config, strict=strict, file_path=file_path)
        # A strict run refuses a name that is used twice, another one renames the second.
        if strict and duplicates:
            result.errors.extend(f"[strict mode] {prefix}{text}" for text in duplicates)
            result.valid = False
        else:
            result.warnings.extend(prefix + text for text in duplicates)
        return result

    @staticmethod
    def _as_the_run_reads_it(config: Any) -> Tuple[Any, List[str]]:
        """Fill in what the run fills in, so a file that runs is not refused.

        ``agents`` and ``roles`` may be lists, and an entry under ``agents`` needs no
        ``role`` or ``goal``. ``tasks`` stay as written, so that a task of an unknown
        agent is still an error here. Also returns a message for each section that uses a
        name twice. Raises ``ValueError`` for a name that is no text.
        """
        if not isinstance(config, dict):
            return config, []
        from ..agents_generator import _agent_with_defaults, _list_to_dict

        config = dict(config)
        duplicates = []
        for section, prefix in (("agents", "agent"), ("roles", "role")):
            entries = config.get(section)
            if not isinstance(entries, list):
                continue
            names = []
            for i, entry in enumerate(entries):
                name = entry.get("name") if isinstance(entry, dict) else None
                if name and not isinstance(name, str):
                    raise ValueError(f"{section}.{i}.name: Input should be a valid string")
                if name:
                    names.append(name)
            repeated = sorted({name for name in names if names.count(name) > 1})
            if repeated:
                duplicates.append(f"Duplicate {prefix} name(s): {', '.join(repeated)}")
            config[section] = _list_to_dict(entries, prefix, prefix, strict=False)
        agents = config.get("agents")
        if isinstance(agents, dict):
            config["agents"] = {
                name: _agent_with_defaults(name, entry) if entry is None or isinstance(entry, dict) else entry
                for name, entry in agents.items()
            }
        # An empty ``roles:`` entry does not discard the ``agents:`` entry
        # for the same name in the run; mirror that here.
        roles = config.get("roles")
        filled_agents = config.get("agents")
        if isinstance(roles, dict) and isinstance(filled_agents, dict):
            config["roles"] = {
                name: filled_agents[name]
                if (entry is None or entry == {})
                and isinstance(filled_agents.get(name), dict)
                else entry
                for name, entry in roles.items()
            }
        # Normalization grafts top-level tasks onto roles and fills the
        # shorthand defaults there, so a task-targeted empty role runs;
        # mirror that here or validate refuses a file the run accepts.
        roles = config.get("roles")
        tasks = config.get("tasks")
        if isinstance(roles, dict) and isinstance(tasks, list):
            targeted = {
                task.get("agent")
                for task in tasks
                if isinstance(task, dict) and isinstance(task.get("agent"), str)
            }
            config["roles"] = {
                name: _agent_with_defaults(name, entry)
                if name in targeted and (entry is None or isinstance(entry, dict))
                else entry
                for name, entry in roles.items()
            }
        return config, duplicates
    
    def validate_config(self, config: Dict[str, Any], strict: bool = False, file_path: Optional[str] = None) -> ValidationResult:
        """Validate configuration dictionary.
        
        Args:
            config: Configuration dictionary
            strict: If True, treat warnings as errors
            file_path: Optional file path for better error messages
            
        Returns:
            ValidationResult with errors and warnings
        """
        errors = []
        warnings = []
        file_prefix = f"{file_path}: " if file_path else ""
        
        if config is None:
            return ValidationResult(
                valid=False,
                errors=[f"{file_prefix}Configuration is empty. Expected a YAML mapping at the root."]
            )
        if not isinstance(config, dict):
            return ValidationResult(
                valid=False,
                errors=[f"{file_prefix}Invalid root type '{type(config).__name__}'. Expected a YAML mapping/object."]
            )
        
        # Validate against schema
        try:
            yaml_config = YAMLConfig(**config)
        except ValidationError as e:
            # Parse Pydantic errors into readable messages
            for error in e.errors():
                field_path = '.'.join(str(x) for x in error['loc'])
                msg = f"{file_prefix}{field_path}: {error['msg']}"
                
                # Add context for common errors
                if error['type'] == 'missing':
                    msg += f" (required field)"
                elif error['type'] == 'type_error':
                    msg += f" (expected {error.get('ctx', {}).get('expected_type', 'different type')})"
                elif error['type'] == 'value_error':
                    if 'ctx' in error and 'error' in error['ctx']:
                        msg = f"{file_prefix}{field_path}: {error['ctx']['error']}"
                
                errors.append(msg)
            
            return ValidationResult(valid=False, errors=errors, warnings=warnings)
        
        # Validate cross-references
        cross_ref_errors = yaml_config.validate_cross_references()
        for error in cross_ref_errors:
            errors.append(f"{file_prefix}{error}")
        
        # Validate tool references
        tool_errors, tool_warnings = self._validate_tools(yaml_config, file_prefix)
        errors.extend(tool_errors)
        warnings.extend(tool_warnings)
        
        # Check for unknown fields (as warnings)
        unknown_warnings = self._check_unknown_fields(config, file_prefix)
        warnings.extend(unknown_warnings)
        
        if strict:  # otherwise the rule is reported when it is loaded
            errors.extend(self._check_permission_actions(config, file_prefix))

        # In strict mode, treat warnings as errors
        if strict and warnings:
            errors.extend([f"[strict mode] {w}" for w in warnings])
            warnings = []
        
        return ValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )
    
    def _validate_tools(self, config: YAMLConfig, file_prefix: str = "") -> tuple[List[str], List[str]]:
        """Validate tool references in configuration.
        
        Args:
            config: Validated YAML configuration
            file_prefix: File path prefix for error messages
            
        Returns:
            Tuple of (errors, warnings)
        """
        errors = []
        warnings = []
        
        # Collect all tool references
        tool_refs = set()
        
        # Global tools
        if config.tools:
            tool_refs.update(config.tools)
        if config.toolsets:
            tool_refs.update(config.toolsets)
        
        # Agent tools
        for agents_dict in [config.roles, config.agents]:
            if agents_dict:
                for agent_name, agent in agents_dict.items():
                    if agent.tools:
                        tool_refs.update(agent.tools)
                    if agent.toolsets:
                        tool_refs.update(agent.toolsets)
                    if agent.planning_tools:
                        tool_refs.update(agent.planning_tools)
        
        # Task tools
        if config.tasks:
            for task in config.tasks:
                if task.tools:
                    tool_refs.update(task.tools)
        
        # Older praisonai-code versions only support exact lookup.
        resolve_tool = getattr(self.tool_resolver, "_resolve_with_name_variations", None)
        if resolve_tool is None:
            resolve_tool = self.tool_resolver.resolve

        load_error_for = getattr(self.tool_resolver, "_load_error_for", None)
        if not callable(load_error_for):
            load_error_for = getattr(self.tool_resolver, "_load_errors", {}).get

        hint = self._skipped_tools_py_hint()
        for tool_name in tool_refs:
            try:
                resolved = resolve_tool(tool_name)
                if resolved is None:
                    load_error = load_error_for(tool_name)
                    # Check if it might be a valid tool that's not installed
                    if load_error is not None:
                        warnings.append(f"{file_prefix}Tool '{tool_name}' cannot be loaded: {load_error}")
                    elif self._is_known_optional_tool(tool_name):
                        warnings.append(
                            f"{file_prefix}Tool '{tool_name}' requires additional dependencies. "
                            f"Install with: pip install 'praisonai[tools]' or the specific tool package."
                        )
                    else:
                        errors.append(
                            f"{file_prefix}Unknown tool '{tool_name}'. "
                            f"Ensure it's properly installed or defined in your configuration.{hint}"
                        )
            except Exception as e:
                # Tool resolution failed
                warnings.append(
                    f"{file_prefix}Could not validate tool '{tool_name}': {e}"
                )
        
        return errors, warnings
    
    def _skipped_tools_py_hint(self) -> str:
        """Say how to have an existing ``tools.py`` loaded while local tools are off ("" otherwise)."""
        if os.environ.get("PRAISONAI_ALLOW_LOCAL_TOOLS", "").lower() == "true":
            return ""
        tools_py = Path(str(getattr(self.tool_resolver, "_tools_py_path", "tools.py")))
        try:
            if not tools_py.is_file():
                return ""
            outside = Path.cwd().resolve() not in tools_py.resolve().parents
        except OSError:  # e.g. a folder the user may not read
            return ""
        if outside:  # the loader refuses it whatever the variable says
            return (f" {tools_py} was not loaded: it is outside the working directory. "
                    "Run from its folder, or move it into the working directory.")
        return (f" {tools_py.name} was not loaded: set PRAISONAI_ALLOW_LOCAL_TOOLS=true in the environment "
                "(a project .env cannot set it).")

    def _is_known_optional_tool(self, tool_name: str) -> bool:
        """Check if a tool name is a known optional tool.

        The single source of truth is ``praisonaiagents.tools.TOOL_MAPPINGS``:
        adding an optional tool upstream teaches the validator about it with no
        wrapper edit. ``resolve()`` returns None for such tools when their
        optional dependencies aren't installed; that's a "needs deps" warning,
        not an "unknown tool" error.

        Args:
            tool_name: Tool name to check

        Returns:
            True if it's a known optional tool
        """
        try:
            from praisonaiagents import tools as agent_tools
            tool_mappings = getattr(agent_tools, 'TOOL_MAPPINGS', None)
            if tool_mappings and tool_name in tool_mappings:
                return True
        except Exception:
            pass

        return False
    
    @staticmethod
    def _check_permission_actions(config: Dict[str, Any], file_prefix: str = "") -> List[str]:
        """Return an error for each permission rule whose action is not allow, deny or ask."""
        blocks = {"permissions": config.get("permissions")}
        for section in ("agents", "roles"):
            for name, agent in (config.get(section) or {}).items():
                blocks[f"{section}.{name}.permissions"] = agent.get("permissions")
                if isinstance(agent.get("approval"), dict):
                    blocks[f"{section}.{name}.approval.permissions"] = agent["approval"].get("permissions")
        errors = []
        for where, rules in blocks.items():
            for pattern, rule in (rules.items() if isinstance(rules, dict) else ()):
                action = rule.get("action", "ask") if isinstance(rule, dict) else rule
                if not (isinstance(action, str) and action.lower() in ("allow", "deny", "ask")):
                    errors.append(f"{file_prefix}{where}: '{pattern}' must be allow, deny or ask, got {action!r}")
        return errors

    def _check_unknown_fields(self, config: Dict[str, Any], file_prefix: str = "") -> List[str]:
        """Check for unknown fields in configuration.
        
        Args:
            config: Raw configuration dictionary
            file_prefix: File path prefix for messages
            
        Returns:
            List of warnings about unknown fields
        """
        warnings = []
        # The workflow parser makes steps of the tasks only when the file has no steps
        # and names its agents under ``roles``.
        reads_tasks = runs_as_workflow(config) and not {'agents', 'steps'} & set(config)
        task_fields = _WORKFLOW_TASK_FIELDS if reads_tasks else _KNOWN_TASK_FIELDS
        if runs_as_workflow(config) and not reads_tasks:
            # The workflow runs its own steps, so nothing checks what a task asks for.
            task_fields = task_fields - {"guardrail", "guardrails"}

        # Check top-level unknown fields (derived from YAMLConfig schema)
        for field in config:
            if field not in _KNOWN_TOP_LEVEL:
                warnings.append(
                    f"{file_prefix}Unknown top-level field '{field}'. "
                    f"This field will be ignored."
                )

        # Check agent/role fields (derived from AgentConfig/TaskConfig schema)
        for section in ['agents', 'roles']:
            if section in config and isinstance(config[section], dict):
                for agent_name, agent_config in config[section].items():
                    if isinstance(agent_config, dict):
                        tasks = agent_config.get("tasks")
                        entries = {"": agent_config}
                        if isinstance(tasks, dict):
                            entries.update({f".tasks.{name}": task for name, task in tasks.items()})
                        for where, entry in entries.items():
                            if isinstance(entry, dict) and entry.get("guardrail") and entry.get("guardrails") is not None:
                                warnings.append(
                                    f"{file_prefix}{section}.{agent_name}{where}: 'guardrail' is ignored, "
                                    f"because 'guardrails' is set too."
                                )
                        for field in agent_config:
                            if field not in _KNOWN_AGENT_FIELDS:
                                warnings.append(
                                    f"{file_prefix}{section}.{agent_name}: Unknown field '{field}'. "
                                    f"This field will be ignored."
                                )
                        # Tasks nested under the agent: roles.<agent>.tasks.<task>
                        tasks = agent_config.get('tasks')
                        if isinstance(tasks, dict):
                            for task_name, task_config in tasks.items():
                                warnings.extend(self._unknown_task_fields(
                                    task_config,
                                    f"{section}.{agent_name}.tasks.{task_name}",
                                    file_prefix,
                                    task_fields,
                                ))

        # Top-level tasks: list form
        if isinstance(config.get('tasks'), list):
            for index, task_config in enumerate(config['tasks']):
                warnings.extend(self._unknown_task_fields(
                    task_config, f"tasks[{index}]", file_prefix, task_fields,
                ))

        return warnings

    @staticmethod
    def _unknown_task_fields(
        task_config: Any, where: str, file_prefix: str, known: frozenset,
    ) -> List[str]:
        """Warn about each task field the runtime will ignore."""
        if not isinstance(task_config, dict):
            return []
        return [
            f"{file_prefix}{where}: Unknown field '{field}'. "
            f"This field will be ignored."
            for field in task_config
            if field not in known
        ]
