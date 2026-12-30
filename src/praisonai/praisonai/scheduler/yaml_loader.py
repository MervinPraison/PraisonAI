"""
YAML loader for agent scheduler configuration.

Loads agent and schedule configuration from agents.yaml files.
"""

import yaml
import logging
from typing import Any, Dict, Optional, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)


def _read_yaml(yaml_path: str) -> Dict[str, Any]:
    """Return the content of a schedule file."""
    yaml_path = Path(yaml_path)
    
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML file not found: {yaml_path}")
    
    try:
        from praisonaiagents.utils.text_file import open_text
        with open_text(yaml_path) as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML file: {e}")
    
    if not config:
        raise ValueError("Empty YAML file")
    return config


def _read_schedule(schedule_section: Dict[str, Any]) -> Dict[str, Any]:
    """Return the settings of a ``schedule`` block, with the defaults filled in."""
    # Set defaults for schedule if not provided. ``every`` is accepted as an
    # alias for ``interval`` so the terser scheduler-block form validates too.
    cron_expr = schedule_section.get('cron')
    interval = schedule_section.get(
        'interval',
        schedule_section.get(
            'every', f"cron:{cron_expr}" if cron_expr else 'hourly'
        ),
    )
    # YAML reads ``interval: 3600`` as an int; the schedule parsers expect
    # the string form of raw seconds ("3600").
    if isinstance(interval, int) and not isinstance(interval, bool):
        interval = str(interval)
    return {
        'interval': interval,
        'tz': schedule_section.get('tz', schedule_section.get('timezone')),
        'max_retries': schedule_section.get('max_retries', 3),
        'run_immediately': schedule_section.get('run_immediately', False),
        'timeout': schedule_section.get('timeout'),  # Optional timeout in seconds
        'max_cost': schedule_section.get('max_cost', 1.00),  # Default $1.00 budget limit for safety
        # Optional delivery target token (e.g. "telegram:123456"); routed to
        # the resolved chat target on each successful run when set.
        'deliver': schedule_section.get('deliver', ''),
    }


def load_recipe_schedule(yaml_path: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Load a schedule file that runs a recipe, as ``praisonai schedule save`` writes it.
    
    Returns:
        Tuple of (recipe name, schedule_config), or None when the file names no recipe.
        A setting that the file leaves out is None, so that the recipe decides.
        
    Example YAML structure:
        recipe: news-monitor
        
        schedule:
          interval: "hourly"
    """
    config = _read_yaml(yaml_path)
    recipe = config.get('recipe')
    if not recipe or config.get('agents'):
        return None
    section = config.get('schedule') or {}
    schedule = _read_schedule(section)
    if not {'interval', 'every', 'cron'} & set(section):
        schedule['interval'] = None
    for key in ('max_retries', 'max_cost'):
        if key not in section:
            schedule[key] = None
    return str(recipe), schedule


def load_agent_yaml_with_schedule(yaml_path: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Load agents.yaml file and extract agent and schedule configuration.
    
    Args:
        yaml_path: Path to agents.yaml file
        
    Returns:
        Tuple of (agent_config, schedule_config)
        
    Raises:
        FileNotFoundError: If YAML file doesn't exist
        ValueError: If YAML is invalid or missing required fields
        
    Example YAML structure:
        framework: praisonai
        
        agents:
          - name: "AI News Monitor"
            role: "News Analyst"
            goal: "Monitor AI news"
            instructions: "Search and summarize"
            tools:
              - search_tool
            verbose: true
        
        task: "Search for latest AI news"
        
        schedule:
          interval: "hourly"
          max_retries: 3
          run_immediately: true
    """
    config = _read_yaml(yaml_path)
    
    # Extract agent configuration
    agent_config = {}
    
    # Get agents list (can be single agent or multiple)
    agents = config.get('agents', [])
    if not agents:
        raise ValueError("No agents defined in YAML file")
    
    # Use first agent for scheduling (can be extended for multi-agent later)
    from ..framework_adapters.base import _SAFETY_FIELDS
    # Fields of one flat agent that may hold a mapping, so not agents of these names
    flat = (_SAFETY_FIELDS | _MAPPING_FIELDS) & agents.keys() if isinstance(agents, dict) else ()
    if isinstance(agents, list):
        agent_config = agents[0]
    elif not flat and all(isinstance(agent, dict) for agent in agents.values()):
        # The form of ``praisonai run``: a mapping from names to agents
        agent_name, agent = next(iter(agents.items()))
        agent_config = {'name': agent_name, **agent}
    else:
        agent_config = agents
        for name, agent in agents.items():
            blocks = (agent, agent.get('approval')) if isinstance(agent, dict) and name != 'approval' else ()
            if any(isinstance(block, dict) and block.get('permissions') is not None for block in blocks):
                raise ValueError(
                    f"A scheduled file reads its agent from a list, so the 'permissions' of agent {name!r} "
                    f"would not be used. Write 'agents' as a list: '- name: {name}'."
                )
    
    # Get task
    task = config.get('task', '')
    if not task:
        # Try to get from agent's tasks
        if 'tasks' in agent_config and agent_config['tasks']:
            first_task = list(agent_config['tasks'].values())[0]
            task = first_task.get('description', '')
            task_tools = first_task.get('tools')
            if task and task_tools:
                # Only the fallback task selected here contributes its tools.
                agent_tools = list(agent_config.get('tools') or [])
                agent_config['tools'] = agent_tools + [
                    name for name in task_tools if name not in agent_tools
                ]
    
    agent_config['task'] = task
    if config.get('permissions') is not None:
        agent_config['file_permissions'] = config['permissions']
    
    # Get framework (registry is the single source of truth for the default)
    from ..framework_adapters.registry import get_default_registry
    agent_config['framework'] = get_default_registry().resolve_or_default(
        config.get('framework')
    )
    
    # Extract schedule configuration (optional)
    schedule_config = _read_schedule(config.get('schedule', {}))
    
    logger.info(f"Loaded agent '{agent_config.get('name', 'Unknown')}' with schedule interval '{schedule_config['interval']}'")
    
    return agent_config, schedule_config


# Fields create_agent_from_config consumes (plus loader-injected keys).
_SCHEDULED_AGENT_FIELDS = frozenset({
    'name', 'role', 'goal', 'instructions', 'backstory', 'verbose', 'tools',
    'tasks', 'llm', 'task', 'framework', 'permissions', 'file_permissions',
})
_MAPPING_FIELDS = frozenset({'tasks', 'llm', 'permissions', 'file_permissions'})


def create_agent_from_config(agent_config: Dict[str, Any]) -> Any:
    """
    Create a PraisonAI Agent instance from configuration.
    
    Args:
        agent_config: Agent configuration dictionary
        
    Returns:
        Agent instance
        
    Raises:
        ImportError: If praisonaiagents is not installed
    """
    try:
        from praisonaiagents import Agent
    except ImportError:
        raise ImportError("praisonaiagents package is required. Install with: pip install praisonaiagents")
    
    # Only the fields below are honoured for scheduled agents. Fail closed on
    # dropped safety gates (approval/guardrails) and warn on anything else,
    # instead of silently running a differently-configured agent.
    from types import SimpleNamespace
    from ..framework_adapters.base import (
        _SAFETY_FIELDS, _is_active_gate, warn_unsupported_fields,
    )
    declared = dict(agent_config)
    rules_only = isinstance(declared.get('approval'), dict) and set(declared['approval']) == {'permissions'}
    if rules_only:
        del declared['approval']  # applied below
    try:
        warn_unsupported_fields(
            SimpleNamespace(name="scheduler", SUPPORTED_YAML_FIELDS=_SCHEDULED_AGENT_FIELDS),
            declared,
        )
    except ValueError:
        # The shared message suggests "framework: praisonai", which does not
        # exist on this path; give a scheduler-specific remediation hint.
        fields = sorted(
            f for f in _SAFETY_FIELDS - _SCHEDULED_AGENT_FIELDS
            if f in declared and _is_active_gate(f, declared[f])
        )
        hint = " Permission rules work here: put them under `permissions:` on the agent." if 'approval' in fields else ""
        raise ValueError(
            f"Scheduled agents cannot enforce {fields} yet (agent "
            f"{agent_config.get('role')!r}); remove the field(s) to run ungated, "
            f"or run the agent with `praisonai run` instead.{hint}"
        ) from None

    # Extract agent parameters
    name = agent_config.get('name', 'Scheduled Agent')
    role = agent_config.get('role', '')
    goal = agent_config.get('goal', '')
    instructions = agent_config.get('instructions', agent_config.get('backstory', ''))
    verbose = agent_config.get('verbose', False)
    
    # Handle tools through the wrapper's canonical ToolResolver — the same code
    # path AgentsGenerator._build_tools_dict uses for `praisonai run`. This keeps
    # the 3-way surface (CLI + YAML + Python) consistent: a scheduled agents.yaml
    # resolves its tools identically to running the same file directly, instead
    # of silently dropping everything but a hardcoded name.
    tools = []
    tool_names = list(agent_config.get('tools') or [])
    if tool_names:
        try:
            from praisonai.tool_resolver import _get_default_resolver
        except ImportError:
            _get_default_resolver = None

        if _get_default_resolver is not None:
            try:
                resolver = _get_default_resolver()
                # Reuse the same YAML shape resolve_all_from_yaml expects so a
                # scheduled agents.yaml behaves like `praisonai run agents.yaml`.
                resolved = resolver.resolve_all_from_yaml(
                    {"roles": {name: agent_config}}
                )
                # resolve_all_from_yaml also returns every local tool it
                # discovered; keep only the ones this agent and the task it
                # runs list, as `praisonai run` does.
                from ..framework_adapters._config_builder import _resolve_tools
                tools = _resolve_tools(tool_names, resolved)
            except Exception as e:
                logger.warning(f"Tool resolution failed for scheduled agent: {e}")
        else:
            logger.warning(
                "tool_resolver unavailable; scheduled agent will have no tools"
            )
    
    # Create agent
    agent_kwargs = {}
    if agent_config.get('llm') is not None:
        agent_kwargs['llm'] = agent_config['llm']
    file_rules = {'permissions': agent_config.get('file_permissions')}
    inline = agent_config['approval']['permissions'] if rules_only else None
    if inline or agent_config.get('permissions') or file_rules['permissions']:
        # What the rules allow or ask is settled as in `praisonai run` of the file.
        from ..framework_adapters.praisonai_adapter import PraisonAIAdapter
        details = {'permissions': agent_config.get('permissions')}
        if inline:
            details['approval'] = agent_config['approval']
        agent_kwargs['approval'] = PraisonAIAdapter()._resolve_agent_approval(details, file_rules)

    agent = Agent(
        name=name,
        role=role,
        goal=goal,
        instructions=instructions,
        tools=tools,
        output="verbose" if verbose else "silent",
        **agent_kwargs,
    )
    from .._approval_spec import attach_file_permissions
    attach_file_permissions(agent, agent_config, file_rules)
    
    return agent


def validate_schedule_config(schedule_config: Dict[str, Any]) -> None:
    """
    Validate schedule configuration.
    
    Args:
        schedule_config: Schedule configuration dictionary
        
    Raises:
        ValueError: If configuration is invalid
    """
    required_fields = ['interval']
    for field in required_fields:
        if field not in schedule_config:
            raise ValueError(f"Missing required schedule field: {field}")
    
    # Validate interval format
    interval = schedule_config['interval']
    valid_intervals = ['hourly', 'daily']
    
    if interval not in valid_intervals:
        if isinstance(interval, str) and interval.startswith('cron:'):
            if not interval[len('cron:'):].strip():
                raise ValueError("Cron expression must not be empty")
        # Check if it's a custom format (*/Nm, */Nh, */Ns, or plain number)
        elif not (isinstance(interval, str) and (interval.startswith('*/') or interval.isdigit())):
            raise ValueError(
                f"Invalid interval format: {interval}. "
                f"Use 'hourly', 'daily', 'cron:0 8 * * *', '*/30m', "
                f"'*/6h', or seconds as number"
            )
        else:
            from .shared import ScheduleParser

            if ScheduleParser.parse(interval) <= 0:
                raise ValueError("Schedule interval must be at least 1 second")

    tz = schedule_config.get('tz')
    if tz:
        from praisonaiagents.scheduler.due import resolve_schedule_timezone

        resolve_schedule_timezone(tz)
    
    # Validate max_retries
    max_retries = schedule_config.get('max_retries', 3)
    if not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer, got: {max_retries}")
