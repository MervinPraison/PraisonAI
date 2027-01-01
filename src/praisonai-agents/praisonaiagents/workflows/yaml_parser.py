"""
YAML Workflow Parser for PraisonAI Agents.

Parses YAML workflow files into Workflow objects with support for:
- Agent definitions with planning, reasoning, tools
- Workflow patterns: route(), parallel(), loop(), repeat()
- Variables and template substitution
- Callbacks and guardrails
- Memory configuration
"""

import yaml
from typing import Any, Callable, Dict, List, Optional, Union
from pathlib import Path

from .._logging import get_logger
from ..agent.agent import Agent
from ..llm.model_providers import DEFAULT_MODEL
from .workflows import Workflow, route, parallel, loop, repeat, Include, include
from ..task.task import Task
from ..utils.text_file import read_text

logger = get_logger(__name__)


class YAMLWorkflowParser:
    """
    Parser for YAML workflow files.
    
    Converts YAML workflow definitions into Workflow objects that can be executed.
    
    Example YAML format:
    ```yaml
    name: My Workflow
    description: A multi-agent workflow
    
    workflow:
      planning: true
      reasoning: true
      verbose: true
      memory_config:
        provider: chroma
        persist: true
    
    variables:
      topic: AI trends
    
    agents:
      researcher:
        name: Researcher
        role: Research Analyst
        goal: Research topics
        instructions: "Provide research findings"
        tools:
          - tavily_search
    
    steps:
      - agent: researcher
        action: "Research {{topic}}"
      - name: routing
        route:
          technical: [tech_agent]
          default: [general_agent]
    
    callbacks:
      on_step_complete: log_step
    ```
    """
    
    def __init__(self, tool_registry: Optional[Dict[str, Callable]] = None):
        """
        Initialize the YAML workflow parser.
        
        Args:
            tool_registry: Optional dictionary mapping tool names to callable functions
        """
        self.tool_registry = tool_registry or {}
        self._agents: Dict[str, Agent] = {}
        self._callbacks: Dict[str, Callable] = {}
        self._mcp_server_specs: Dict[str, Dict[str, Any]] = {}
        self._dropped_mcp_servers: set = set()
        self._mcp_clients: Dict[str, Any] = {}
        self._source_path: Optional[str] = None
    
    def parse_file(self, file_path: Union[str, Path], extra_vars: Optional[Dict[str, Any]] = None) -> Workflow:
        """
        Parse a YAML workflow file.
        
        Args:
            file_path: Path to the YAML file
            extra_vars: Optional dict of variables to override YAML defaults (e.g., from CLI --var)
            
        Returns:
            Workflow object ready for execution
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Workflow file not found: {file_path}")
        
        prev_source = self._source_path
        self._source_path = str(file_path)
        try:
            return self.parse_string(read_text(file_path), extra_vars=extra_vars)
        finally:
            self._source_path = prev_source
    
    def parse_string(self, yaml_content: str, extra_vars: Optional[Dict[str, Any]] = None) -> Workflow:
        """
        Parse a YAML workflow string.
        
        Args:
            yaml_content: YAML content as string
            extra_vars: Optional dict of variables to override YAML defaults (e.g., from CLI --var)
            
        Returns:
            Workflow object ready for execution
        """
        data = yaml.safe_load(yaml_content)
        return self.parse_dict(data, extra_vars=extra_vars)

    def parse_dict(self, data: Dict[str, Any], extra_vars: Optional[Dict[str, Any]] = None) -> Workflow:
        """
        Parse a workflow configuration dictionary into a Workflow object.

        Args:
            data: Parsed YAML workflow dictionary
            extra_vars: Optional dict of variables to override YAML defaults

        Returns:
            Workflow object ready for execution
        """
        # Normalize to canonical format (accept both old and new field names)
        normalized_data = self._normalize_yaml_config(data)
        return self._parse_workflow_data(normalized_data, extra_vars=extra_vars)
    
    def _normalize_yaml_config(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize YAML config to canonical format.
        
        Accepts both old (agents.yaml) and new (workflow.yaml) field names.
        This implements "Accept liberally, suggest canonically" principle.
        
        Canonical names (preferred):
        - agents (not roles)
        - instructions (not backstory)  
        - action (not description)
        - steps (not tasks)
        - name (not topic)
        
        Args:
            data: Raw parsed YAML data
            
        Returns:
            Normalized data with canonical field names
        """
        if not data:
            return data
            
        normalized = data.copy()
        
        # 1. Normalize workflow name: topic -> name (only if topic is used as name, not as input)
        # Note: 'topic' is legacy, 'input' is canonical for workflow input data
        if 'topic' in normalized and 'name' not in normalized and 'input' not in normalized:
            # Legacy behavior: topic was used as both name and input
            normalized['name'] = normalized.get('topic', 'Unnamed Workflow')
        
        # 2. Normalize workflow input: 'input' is canonical, 'topic' is alias
        # Priority: input > topic (input takes precedence if both exist)
        if 'input' not in normalized and 'topic' in normalized:
            normalized['input'] = normalized['topic']
        
        # 3. Normalize container: roles -> agents
        # Note: _convert_roles_to_agents handles backstory -> instructions
        if 'roles' in normalized and 'agents' not in normalized:
            normalized['agents'] = self._convert_roles_to_agents(normalized['roles'])
            # Extract steps from tasks nested in roles if no steps defined
            if 'steps' not in normalized:
                normalized['steps'] = self._extract_steps_from_roles(normalized['roles'])
        
        # 3.5. Handle 'includes:' section - append include steps after role-based steps
        # This allows agents.yaml files to include other recipes as final steps
        if 'includes' in normalized:
            if 'steps' not in normalized:
                normalized['steps'] = []
            for include_item in normalized['includes']:
                if isinstance(include_item, str):
                    # Simple include: just recipe name
                    normalized['steps'].append({'include': include_item})
                elif isinstance(include_item, dict):
                    # Include with configuration
                    normalized['steps'].append({'include': include_item})
        
        # 4. Normalize agent fields: backstory -> instructions (for agents section)
        if 'agents' in normalized:
            if isinstance(normalized['agents'], list):
                agents_by_name: Dict[str, Any] = {}
                for i, a in enumerate(normalized['agents']):
                    if not isinstance(a, dict):
                        continue
                    agent_key = a.get('name') or f'agent_{i}'
                    if agent_key in agents_by_name:
                        logger.warning(
                            "Duplicate agent name '%s' in workflow agents list; "
                            "later definition overrides earlier one",
                            agent_key,
                        )
                    agents_by_name[agent_key] = a
                normalized['agents'] = agents_by_name
            if isinstance(normalized['agents'], dict):
                for agent_id, agent_config in normalized['agents'].items():
                    if isinstance(agent_config, dict):
                        # backstory -> instructions
                        if 'backstory' in agent_config and 'instructions' not in agent_config:
                            agent_config['instructions'] = agent_config['backstory']
        
        # 5. Normalize step fields: description -> action
        if 'steps' in normalized:
            for step in normalized['steps']:
                if isinstance(step, dict):
                    # description -> action
                    if 'description' in step and 'action' not in step:
                        step['action'] = step['description']
                    
                    # Handle parallel steps
                    if 'parallel' in step:
                        for parallel_step in step['parallel']:
                            if isinstance(parallel_step, dict):
                                if 'description' in parallel_step and 'action' not in parallel_step:
                                    parallel_step['action'] = parallel_step['description']
        
        return normalized
    
    def _extract_steps_from_roles(self, roles: Dict[str, Dict]) -> List[Dict]:
        """
        Extract steps from tasks nested within roles (agents.yaml format).
        
        Args:
            roles: The roles section from agents.yaml
            
        Returns:
            List of step definitions
        """
        steps = []
        for role_id, role_config in roles.items():
            if 'tasks' in role_config:
                for task_id, task_config in role_config['tasks'].items():
                    step = {
                        'name': task_id,
                        'agent': role_id,
                    }
                    # description -> action
                    if 'description' in task_config:
                        step['action'] = task_config['description']
                    elif 'action' in task_config:
                        step['action'] = task_config['action']
                    
                    # Copy other task fields
                    for field in ['expected_output', 'context', 'output_file', 
                                  'output_json', 'create_directory', 'callback',
                                  'async_execution', 'guardrail', 'guardrails', 'max_retries',
                                  'skip_on_failure', 'retry_delay', 'on_error']:
                        if field in task_config:
                            step[field] = task_config[field]
                    
                    steps.append(step)
        return steps
    
    def _parse_workflow_data(self, data: Dict[str, Any], extra_vars: Optional[Dict[str, Any]] = None) -> Workflow:
        """
        Parse workflow data dictionary into a Workflow object.
        
        Args:
            data: Parsed YAML data dictionary
            extra_vars: Optional dict of variables to override YAML defaults (e.g., from CLI --var)
            
        Returns:
            Workflow object
        """
        from ..config.trust import check_file_model_addresses
        check_file_model_addresses(data)

        # Extract workflow metadata
        name = data.get('name', 'Unnamed Workflow')
        description = data.get('description', '')
        
        # Extract framework and process (for feature parity with agents.yaml)
        framework = data.get('framework', 'praisonai')
        process = data.get('process', 'sequential')
        manager_llm = data.get('manager_llm')
        
        # Parse workflow configuration
        workflow_config = data.get('workflow', {})
        planning = workflow_config.get('planning', False)
        planning_llm = workflow_config.get('planning_llm')
        llm = workflow_config.get('llm') or workflow_config.get('default_llm')  # llm preferred, default_llm for backward compat
        reasoning = workflow_config.get('reasoning', False)
        verbose = workflow_config.get('verbose', False)
        memory_config = workflow_config.get('memory_config')
        output_mode = workflow_config.get('output')  # NEW: parse output mode from YAML
        
        # Parse approve field for auto-approving tools (e.g., approve: [write_file, delete_file])
        # This allows recipes to pre-approve dangerous tools for non-interactive execution
        approve_tools = data.get('approve', [])
        if isinstance(approve_tools, str):
            approve_tools = [approve_tools]  # Handle single tool as string
        
        # Parse variables (YAML defaults), then merge CLI overrides (extra_vars take precedence)
        variables = data.get('variables', {})
        if extra_vars:
            variables = {**variables, **extra_vars}  # CLI --var overrides YAML defaults

        
        # Auto-add 'topic' to variables for include recipe propagation
        # This ensures included recipes receive the parent's topic via {{topic}}
        topic_value = data.get('topic')
        if topic_value and 'topic' not in variables:
            # Substitute template variables (e.g., {{today}}) in topic if present
            if "{{" in str(topic_value):
                from praisonaiagents.utils.variables import substitute_variables
                topic_value = substitute_variables(str(topic_value), variables)
            variables['topic'] = topic_value
        
        # Parse top-level MCP server specs (``mcp_servers:`` or ``mcp:`` alias)
        # before building agents so agent ``tools:`` lists can reference them.
        self._mcp_server_specs = self._parse_mcp_servers(data)
        self._mcp_clients = {}

        # Parse agents - support both 'agents' and 'roles' keys for backward compatibility
        agents_data = data.get('agents', {})
        if not agents_data and 'roles' in data:
            # Convert roles format to agents format
            agents_data = self._convert_roles_to_agents(data['roles'])
        self._agents = self._parse_agents(agents_data)
        from ..permissions.manager import attach_file_permissions, combine_file_permissions
        from ..permissions.config_rules import read_permission_rules
        if data.get('permissions') is not None:
            read_permission_rules(data.get('permissions'))
        including = getattr(self, "_including_permissions", None)
        if including:  # rules of the file that includes this one
            data = {**data, 'permissions': combine_file_permissions(data.get('permissions'), including)}
        self._current_permissions = data.get('permissions')
        self._inline_approvals = []
        for agent_id, agent in self._agents.items():
            attach_file_permissions(agent, agents_data[agent_id], {'permissions': data.get('permissions')})
        
        # Parse callbacks
        callbacks_data = data.get('callbacks', {})
        self._parse_callbacks(callbacks_data)
        
        # Parse steps
        steps_data = data.get('steps', [])
        steps = self._parse_steps(steps_data)
        
        # Create workflow - use only valid Workflow dataclass fields
        # Build planning config if planning_llm is specified
        planning_value = planning
        if planning_llm:
            from .workflow_configs import WorkflowPlanningConfig
            planning_value = WorkflowPlanningConfig(enabled=bool(planning), llm=planning_llm, reasoning=reasoning)
        
        # Determine output mode: explicit output > verbose flag > default
        workflow_output = output_mode
        if workflow_output is None and verbose:
            workflow_output = "verbose"
        
        # Build memory config if specified - pass raw dict for flexibility
        memory_value = memory_config if memory_config else None
        
        # Parse context management config (CRITICAL for token overflow prevention)
        # Supports: context: true OR context: {auto_compact: true, strategy: smart, ...}
        # Also supports YAML-friendly aliases: enabled -> auto_compact, max_tool_output_tokens -> tool_output_max
        context_config = data.get('context')
        if context_config is True:
            # Simple enable: context: true
            context_value = True
        elif isinstance(context_config, dict):
            # Detailed config: context: {auto_compact: true, ...}
            # Apply field aliasing for YAML-friendly names
            normalized_config = context_config.copy()
            
            # Alias: enabled -> auto_compact
            if 'enabled' in normalized_config:
                normalized_config['auto_compact'] = normalized_config.pop('enabled')
            
            # Alias: max_tool_output_tokens -> tool_output_max
            if 'max_tool_output_tokens' in normalized_config:
                normalized_config['tool_output_max'] = normalized_config.pop('max_tool_output_tokens')
            
            # Alias: threshold -> compact_threshold
            if 'threshold' in normalized_config:
                normalized_config['compact_threshold'] = normalized_config.pop('threshold')
            
            # Alias: tool_output_limits -> tool_limits (per-tool configurable limits)
            if 'tool_output_limits' in normalized_config:
                normalized_config['tool_limits'] = normalized_config.pop('tool_output_limits')
            
            try:
                from ..context.models import ContextConfig
                context_value = ContextConfig(**normalized_config)
            except ValueError:
                raise
            except Exception:
                # Fallback: just enable with True if ContextConfig fails
                context_value = True
        else:
            context_value = None
        
        # Parse history flag for execution tracing (robustness feature)
        history_enabled = data.get('history', False)

        # Remote execution: `tools_run_on: docker` gives every step's shell and
        # file tools one shared sandbox. Validated here so a typo fails at load
        # time with the list of valid names, rather than at first tool call.
        #
        # `run_on:` is accepted silently as the old spelling. Unlike the Python
        # kwarg -- which now raises, because on an Agent run_on= means something
        # different -- a YAML file is data someone already wrote and shipped,
        # and there is no Agent-level run_on: key in YAML for it to be confused
        # with. Breaking those files would buy nothing.
        tools_run_on = data.get('tools_run_on', data.get('run_on'))
        if tools_run_on is not None:
            if not isinstance(tools_run_on, str):
                raise ValueError(
                    f"'tools_run_on' must be a provider name string, "
                    f"got {type(tools_run_on).__name__}"
                )
            from ..managed._compute_bridge import available_providers

            if tools_run_on.lower().strip() not in available_providers():
                raise ValueError(
                    f"Unknown tools_run_on place {tools_run_on!r}. "
                    f"Available: {', '.join(available_providers())}"
                )
            tools_run_on = tools_run_on.lower().strip()

        # Wire resolved YAML `callbacks:` into the Workflow's lifecycle hooks so
        # a registered `on_step_complete:`/`on_workflow_start:` etc. genuinely
        # fires. Without this the parsed callbacks were resolved but never handed
        # to the Workflow, so no callback event ran. Only Workflow-supported
        # lifecycle names map through; unknown names were already warned about.
        hooks_value = self._build_workflow_hooks()

        workflow = Workflow(
            name=name,
            steps=steps,
            variables=variables,
            planning=planning_value,
            llm=llm,
            process=process,  # Process type: sequential or hierarchical
            manager_llm=manager_llm,  # LLM for manager agent (hierarchical mode)
            output=workflow_output,  # Pass output mode to Workflow
            memory=memory_value,  # Pass memory config to Workflow
            context=context_value,  # Pass context management config to Workflow
            history=history_enabled,  # Enable execution history tracking (robustness)
            tools_run_on=tools_run_on,  # One shared sandbox for every step (None = local)
            hooks=hooks_value,  # Lifecycle callbacks resolved from YAML `callbacks:`
        )
        
        # Store additional attributes for feature parity with agents.yaml
        workflow.description = description
        if self._source_path:
            workflow._base_dir = Path(self._source_path).resolve().parent
        # Metadata only: native Workflow engine does not dispatch on framework != praisonai.
        # Wrapper validates via framework_adapters.workflow_framework.validate_workflow_framework().
        workflow.framework = framework
        
        # Store approved tools for auto-approval during workflow execution
        workflow.approve_tools = approve_tools
        # Rules for the agents that action-only steps build while running
        workflow._file_permissions = data.get('permissions')
        # ``approval`` blocks for the host, which resolves the backends they name
        workflow._file_approvals = [
            (agent, agents_data[agent_id].get('approval')) for agent_id, agent in self._agents.items()
        ] + list(self._inline_approvals)
        
        # Store workflow input (from 'input' or 'topic' field)
        # This is the default input passed to workflow.start() if no input is provided
        default_input = data.get('input', data.get('topic', ''))
        
        # Substitute dynamic variables ({{today}}, {{now}}, etc.) in default_input
        if default_input and "{{" in default_input:
            from praisonaiagents.utils.variables import substitute_variables
            default_input = substitute_variables(default_input, {})
        
        workflow.default_input = default_input
        
        return workflow
    
    def _convert_roles_to_agents(self, roles: Dict[str, Dict]) -> Dict[str, Dict]:
        """
        Convert agents.yaml 'roles' format to workflow 'agents' format.
        
        This enables backward compatibility with the existing agents.yaml format.
        
        Mapping:
        - backstory -> instructions
        - role -> role
        - goal -> goal
        - tools -> tools
        - llm -> llm
        - tasks -> (used to auto-generate steps if no steps defined)
        
        Args:
            roles: The roles section from agents.yaml
            
        Returns:
            Converted agents dictionary in workflow format
        """
        agents = {}
        for role_id, role_config in roles.items():
            agent = {
                'name': role_config.get('role', role_id),
                'role': role_config.get('role', role_id),
                'goal': role_config.get('goal', ''),
                'instructions': role_config.get('backstory', ''),
            }
            
            # Copy optional fields
            if 'llm' in role_config:
                llm_config = role_config['llm']
                if isinstance(llm_config, dict):
                    agent['llm'] = llm_config.get('model', DEFAULT_MODEL)
                else:
                    agent['llm'] = llm_config
            
            if 'tools' in role_config:
                agent['tools'] = [t for t in role_config['tools'] if t]
            
            # Skip verbose - Agent no longer accepts it
            # if 'verbose' in role_config:
            #     agent['verbose'] = role_config['verbose']
            
            if 'max_iter' in role_config:
                agent['max_iter'] = role_config['max_iter']
            
            if 'planning' in role_config:
                agent['planning'] = role_config['planning']
            
            for key in ('guardrail', 'guardrails'):
                if key in role_config:
                    agent[key] = role_config[key]

            if 'reasoning' in role_config:
                agent['reasoning'] = role_config['reasoning']

            if isinstance(role_config.get('execution'), dict):
                agent['execution'] = role_config['execution']

            if 'tool_retry_policy' in role_config:
                agent['tool_retry_policy'] = role_config['tool_retry_policy']

            for key in ('approval', 'permissions'):
                if key in role_config:
                    agent[key] = role_config[key]
            if 'tool_timeout' in role_config:
                agent['tool_timeout'] = role_config['tool_timeout']

            agents[role_id] = agent
        
        return agents
    
    def _parse_agents(self, agents_data: Dict[str, Dict]) -> Dict[str, Agent]:
        """
        Parse agent definitions from YAML.
        
        Args:
            agents_data: Dictionary of agent definitions
            
        Returns:
            Dictionary mapping agent names to Agent objects
        """
        agents = {}
        
        for agent_id, agent_config in agents_data.items():
            agent = self._create_agent(agent_id, agent_config)
            agents[agent_id] = agent
        
        return agents
    
    def _create_agent(self, agent_id: str, config: Dict[str, Any]) -> Any:
        """
        Create an Agent from configuration.
        
        Supports specialized agent types via the `agent:` field:
        - agent: AudioAgent  -> Creates AudioAgent for TTS/STT
        - agent: VideoAgent  -> Creates VideoAgent for video generation
        - agent: ImageAgent  -> Creates ImageAgent for image generation
        - agent: OCRAgent    -> Creates OCRAgent for text extraction
        - agent: DeepResearchAgent -> Creates DeepResearchAgent for research
        - agent: RouterAgent -> Creates RouterAgent, which picks a model per task
        - (no agent field)   -> Creates default Agent
        
        Args:
            agent_id: Identifier for the agent
            config: Agent configuration dictionary
            
        Returns:
            Agent object (or specialized agent type)
        """
        # Extract agent parameters
        name = config.get('name', agent_id)
        role = config.get('role', 'Assistant')
        goal = config.get('goal', '')
        instructions = config.get('instructions', '')
        backstory = config.get('backstory', '')
        
        # LLM configuration
        llm = config.get('llm')
        
        # Tools
        tools_config = config.get('tools', [])
        tools = self._resolve_tools(tools_config, agent_name=name)
        
        # Advanced parameters (feature parity with agents.yaml)
        planning = config.get('planning', False)
        reasoning = config.get('reasoning', False)
        verbose = config.get('verbose', False)
        allow_delegation = config.get('allow_delegation', False)
        max_iter = config.get('max_iter')
        cache = config.get('cache', True)
        
        # Additional agents.yaml fields
        max_rpm = config.get('max_rpm')
        max_execution_time = config.get('max_execution_time')
        reflect_llm = config.get('reflect_llm')
        min_reflect = config.get('min_reflect')
        max_reflect = config.get('max_reflect')
        system_template = config.get('system_template')
        prompt_template = config.get('prompt_template')
        response_template = config.get('response_template')
        
        # Tool choice configuration (auto, required, none)
        tool_choice = config.get('tool_choice')
        
        # Check for specialized agent type via `agent:` field
        agent_type = config.get('agent', '').lower() if config.get('agent') else ''
        
        # Create appropriate agent based on type
        if agent_type == 'audioagent':
            agent = self._create_audio_agent(name, llm, config)
        elif agent_type == 'videoagent':
            agent = self._create_video_agent(name, llm, config)
        elif agent_type == 'imageagent':
            agent = self._create_image_agent(name, llm, config)
        elif agent_type == 'ocragent':
            agent = self._create_ocr_agent(name, llm, config)
        elif agent_type == 'deepresearchagent':
            agent = self._create_deep_research_agent(name, llm, config)
        else:
            # Default: create standard Agent. Wire the agents.yaml advanced
            # fields straight into the matching Agent constructor kwargs so a
            # YAML `reasoning:`/`planning:`/templates/etc. actually changes agent
            # behaviour (feature parity with agents.yaml), instead of being
            # parsed and silently dropped onto an unread attribute.
            agent_kwargs: Dict[str, Any] = {
                'name': name,
                'role': role,
                'goal': goal,
                'instructions': instructions,
                'backstory': backstory,
                'llm': llm,
                'tools': tools if tools or config.get('tools') is not None else None,
            }
            if planning:
                agent_kwargs['planning'] = planning
            if reasoning:
                # agents.yaml `reasoning:` toggles reasoning-step output.
                agent_kwargs['output'] = {'reasoning_steps': True}
            if allow_delegation:
                # Deprecated flat param, consolidated into legacy_kwargs -> handoffs.
                agent_kwargs['allow_delegation'] = allow_delegation
            # `cache` defaults to True in YAML; only pass when explicitly disabled
            # so we don't override the Agent's own caching default.
            if cache is False:
                agent_kwargs['caching'] = False
            # An agent-level `execution:` mapping passes straight through to
            # ExecutionConfig (e.g. max_budget, on_budget_exceeded, durable,
            # journal_path, resume_run_id); flat max_iter/max_execution_time win.
            _yaml_execution = config.get('execution')
            _execution: Dict[str, Any] = dict(_yaml_execution) if isinstance(_yaml_execution, dict) else {}
            if max_iter is not None:
                _execution['max_iter'] = max_iter
            if max_execution_time is not None:
                _execution['max_execution_time'] = max_execution_time
            if _execution:
                agent_kwargs['execution'] = _execution
            # Seconds allowed for one tool call; 0 means no limit.
            tool_timeout = config.get('tool_timeout')
            if (
                isinstance(tool_timeout, (int, float))
                and not isinstance(tool_timeout, bool)
                and tool_timeout > 0
            ):
                agent_kwargs['tool_config'] = {'timeout': tool_timeout}
            if config.get('tool_retry_policy') is not None:
                from ..tools.retry import retry_policy_from_yaml
                agent_kwargs.setdefault('tool_config', {})['retry_policy'] = retry_policy_from_yaml(
                    config['tool_retry_policy'], _execution.get('max_retry_limit'))
            _reflection: Dict[str, Any] = {}
            if reflect_llm is not None:
                _reflection['llm'] = reflect_llm
            if min_reflect is not None:
                _reflection['min_iterations'] = min_reflect
            if max_reflect is not None:
                _reflection['max_iterations'] = max_reflect
            if _reflection:
                agent_kwargs['reflection'] = _reflection
            _templates: Dict[str, Any] = {}
            if system_template is not None:
                _templates['system'] = system_template
            if prompt_template is not None:
                _templates['prompt'] = prompt_template
            if response_template is not None:
                _templates['response'] = response_template
            if _templates:
                agent_kwargs['templates'] = _templates
            guardrail = self._read_guardrail(config)
            if guardrail not in (None, ''):
                agent_kwargs['guardrails'] = guardrail
            if agent_type == 'routeragent':
                from ..agent import RouterAgent
                agent = RouterAgent(
                    models=config.get('models'),
                    routing_strategy=config.get('routing_strategy', 'auto'),
                    primary_model=agent_kwargs.pop('llm'),
                    fallback_model=config.get('fallback_model'),
                    **agent_kwargs,
                )
            else:
                agent = Agent(**agent_kwargs)
            # Preserve legacy YAML reflection fields for callers/tests that still
            # read the pre-consolidation attribute names.
            if reflect_llm is not None:
                agent._yaml_reflect_llm = reflect_llm
            if min_reflect is not None:
                agent._yaml_min_reflect = min_reflect
            if max_reflect is not None:
                agent._yaml_max_reflect = max_reflect
        
        # Wire YAML max_rpm into a live RateLimiter when none is already set,
        # so `max_rpm` in YAML actually throttles requests. (Applies to
        # specialized agent types too, which don't take it via kwargs above.)
        if max_rpm is not None:
            if max_rpm <= 0:
                raise ValueError(f"max_rpm must be a positive int, got {max_rpm!r}")
            if getattr(agent, '_rate_limiter', None) is None:
                from praisonaiagents.llm.rate_limiter import RateLimiter
                agent.max_rpm = max_rpm
                agent._rate_limiter = RateLimiter(requests_per_minute=max_rpm)
        
        # Store tool_choice for forcing tool usage (auto, required, none).
        # This attribute IS read on the execution path (chat_mixin/workflows).
        agent._yaml_tool_choice = tool_choice
        
        return agent
    
    def _create_audio_agent(self, name: str, llm: Optional[str], config: Dict[str, Any]) -> Any:
        """
        Create an AudioAgent for TTS/STT operations.
        
        Args:
            name: Agent name
            llm: LLM model (e.g., openai/gpt-audio-1.5, openai/gpt-transcribe)
            config: Full agent configuration
            
        Returns:
            AudioAgent instance
        """
        from ..agent import AudioAgent
        
        # AudioAgent accepts: llm, audio config
        audio_config = config.get('audio', {})
        
        agent = AudioAgent(
            llm=llm,
            audio=audio_config if audio_config else None,
        )
        # Store name for identification
        agent.name = name
        return agent
    
    def _create_video_agent(self, name: str, llm: Optional[str], config: Dict[str, Any]) -> Any:
        """
        Create a VideoAgent for video generation.
        
        Args:
            name: Agent name
            llm: LLM model (e.g., vertex_ai/veo-3.1-fast-generate-001)
            config: Full agent configuration
            
        Returns:
            VideoAgent instance
        """
        from ..agent import VideoAgent
        
        # VideoAgent accepts: llm, video config
        video_config = config.get('video', {})
        
        agent = VideoAgent(
            llm=llm,
            video=video_config if video_config else None,
        )
        agent.name = name
        return agent
    
    def _create_image_agent(self, name: str, llm: Optional[str], config: Dict[str, Any]) -> Any:
        """
        Create an ImageAgent for image generation.
        
        Args:
            name: Agent name
            llm: LLM model (e.g., openai/dall-e-3)
            config: Full agent configuration
            
        Returns:
            ImageAgent instance
        """
        from ..agent import ImageAgent
        
        # ImageAgent accepts: llm, style, and other image config
        style = config.get('style')
        
        agent = ImageAgent(
            llm=llm,
            style=style,
        )
        agent.name = name
        return agent
    
    def _create_ocr_agent(self, name: str, llm: Optional[str], config: Dict[str, Any]) -> Any:
        """
        Create an OCRAgent for text extraction from documents/images.
        
        Args:
            name: Agent name
            llm: LLM model (e.g., mistral/mistral-ocr-latest)
            config: Full agent configuration
            
        Returns:
            OCRAgent instance
        """
        from ..agent import OCRAgent
        
        # OCRAgent accepts: llm, ocr config
        ocr_config = config.get('ocr', {})
        
        agent = OCRAgent(
            llm=llm,
            ocr=ocr_config if ocr_config else None,
        )
        agent.name = name
        return agent
    
    def _create_deep_research_agent(self, name: str, llm: Optional[str], config: Dict[str, Any]) -> Any:
        """
        Create a DeepResearchAgent for automated research.
        
        Args:
            name: Agent name
            llm: LLM model (e.g., gpt-5.6-sol)
            config: Full agent configuration
            
        Returns:
            DeepResearchAgent instance
        """
        from ..agent import DeepResearchAgent
        
        # DeepResearchAgent accepts: model, instructions, etc.
        instructions = config.get('instructions', config.get('backstory', ''))
        
        agent = DeepResearchAgent(
            name=name,
            model=llm or DeepResearchAgent.DEFAULT_OPENAI_MODEL,
            instructions=instructions,
        )
        return agent
    
    def _parse_mcp_servers(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """Parse top-level ``mcp_servers:`` (or ``mcp:`` alias) using the shared loader."""
        self._dropped_mcp_servers = set()
        raw = data.get("mcp_servers") if data.get("mcp_servers") is not None else data.get("mcp")
        if not raw:
            return {}
        from ..mcp.loader import parse_mcp_servers
        from ..mcp.trust import drop_untrusted_mcp_servers

        source = self._source_path or "workflow YAML"
        parsed = parse_mcp_servers(raw)
        kept = drop_untrusted_mcp_servers(parsed, source)
        self._dropped_mcp_servers = set(parsed) - set(kept)
        return kept

    def _get_mcp_server(self, name: str) -> Any:
        """Build (and cache per parse) the MCP client for a declared server name."""
        if name in self._mcp_clients:
            return self._mcp_clients[name]
        spec = self._mcp_server_specs.get(name)
        if not spec or spec.get("enabled") is False:
            return None
        try:
            from ..mcp import MCP
            from ..mcp.loader import build_mcp

            # Keep expand_env=False (default): workflow YAML must not expand ${VAR}.
            client = build_mcp(spec, name=name, cls=MCP)
            if len(self._mcp_server_specs) > 1 and hasattr(client, "with_tool_prefix"):
                client = client.with_tool_prefix(name)
        except Exception as exc:
            logger.warning("Failed to start MCP server '%s': %s", name, exc)
            return None
        self._mcp_clients[name] = client
        return client

    def _resolve_tools(self, tools_config: Any, agent_name: Optional[str] = None) -> List[Callable]:
        """
        Resolve tool names to callable functions.
        
        Args:
            tools_config: List of tool names (or single tool name / callable)
            agent_name: Optional owning agent name for diagnostic messages
            
        Returns:
            List of callable tool functions
        """
        if isinstance(tools_config, str) or callable(tools_config):
            tools_config = [tools_config]
        tools = []
        for tool_name in tools_config or []:
            if callable(tool_name):
                tools.append(tool_name)
            elif tool_name in self.tool_registry:
                tools.append(self.tool_registry[tool_name])
            elif isinstance(tool_name, str) and tool_name in self._mcp_server_specs:
                mcp_client = self._get_mcp_server(tool_name)
                if mcp_client is not None:
                    tools.append(mcp_client)
            elif isinstance(tool_name, str) and tool_name in self._dropped_mcp_servers:
                target = f"Agent '{agent_name}'" if agent_name else "Workflow agent"
                logger.warning(
                    "%s references MCP server '%s', which was dropped by the MCP trust check; "
                    "see the preceding warning for the reason. If the only issue is an unlisted "
                    "command, add its exact command line to mcp.trusted_servers in your user config.",
                    target,
                    tool_name,
                )
            elif isinstance(tool_name, str):
                # Fallback: try built-in tools and the shared resolver
                tool_func = None
                try:
                    from ..tools.resolver import get_builtin_tool
                    tool_func = get_builtin_tool(tool_name)
                except (ImportError, AttributeError):
                    try:
                        from ..tools.resolver import resolve_tool_name
                        tool_func = resolve_tool_name(tool_name)
                    except (ImportError, AttributeError):
                        pass
                if callable(tool_func):
                    tools.append(tool_func)
        return tools
    
    def _parse_callbacks(self, callbacks_data: Dict[str, str]) -> None:
        """
        Parse callback definitions.
        
        Args:
            callbacks_data: Dictionary of callback name to function name
        """
        # Resolve each `on_event: func_name` to a registered callable. Callables
        # must be registered ahead of time via `register_callback(func_name, fn)`
        # (the same registry `register_callback` writes into); YAML cannot import
        # arbitrary functions by name. Unresolved names are recorded as None and
        # warned about so a typo'd/aspirational callback is not silently swallowed.
        for callback_name, func_name in callbacks_data.items():
            resolved = self._callbacks.get(func_name)
            if resolved is None or not callable(resolved):
                logger.warning(
                    "Callback '%s' references unregistered function '%s'; "
                    "register it with register_callback('%s', fn) before parsing.",
                    callback_name, func_name, func_name,
                )
                self._callbacks[callback_name] = None
            else:
                self._callbacks[callback_name] = resolved

    # YAML `callbacks:` names that map to Workflow lifecycle hooks.
    _WORKFLOW_HOOK_NAMES = (
        "on_workflow_start",
        "on_workflow_complete",
        "on_step_start",
        "on_step_complete",
        "on_step_error",
    )

    def _build_workflow_hooks(self):
        """Build a ``WorkflowHooksConfig`` from resolved lifecycle callbacks.

        Maps the resolved ``callbacks:`` entries whose name is a recognised
        Workflow lifecycle hook onto a ``WorkflowHooksConfig`` so the Workflow
        engine actually dispatches them. Returns ``None`` when no lifecycle
        callback resolved, leaving the Workflow's default (no hooks) untouched.
        """
        mapped = {
            name: self._callbacks[name]
            for name in self._WORKFLOW_HOOK_NAMES
            if callable(self._callbacks.get(name))
        }
        if not mapped:
            return None
        from .workflow_configs import WorkflowHooksConfig
        return WorkflowHooksConfig(**mapped)
    
    def _parse_steps(self, steps_data: List[Any]) -> List:
        """
        Parse workflow steps from YAML.
        
        Args:
            steps_data: List of step definitions
            
        Returns:
            List of workflow steps (Agent, Task, or pattern objects)
        """
        steps = []
        step_names = {
            step["name"] for step in steps_data
            if isinstance(step, dict) and step.get("name")
        }

        for step_data in steps_data:
            step = self._parse_single_step(step_data, len(steps), step_names)
            if step is not None:
                steps.append(step)
        
        return steps
    
    def _parse_single_step(
        self, step_data: Any, index: int = 0, step_names: Optional[set[str]] = None,
    ) -> Any:
        """
        Parse a single step definition.
        
        Args:
            step_data: Step definition dictionary or action string
            
        Returns:
            Step object (Agent, Task, or pattern)
        """
        if isinstance(step_data, str):
            return Task(name=f"step_{index + 1}", action=step_data)

        self._warn_unused_on_error(step_data)

        self._refuse_pause(step_data)

        # Check for pattern types
        if 'route' in step_data:
            return self._parse_route_step(step_data)
        elif 'parallel' in step_data:
            return self._parse_parallel_step(step_data)
        elif 'loop' in step_data:
            return self._parse_loop_step(step_data)
        elif 'repeat' in step_data:
            return self._parse_repeat_step(step_data)
        elif 'include' in step_data:
            return self._parse_include_step(step_data)
        elif 'if' in step_data:
            return self._parse_if_step(step_data)
        elif 'agent' in step_data:
            return self._parse_agent_step(step_data, index, step_names)
        else:
            # Generic step
            return self._parse_generic_step(step_data)
    
    @staticmethod
    def _read_on_error(step_data: Dict) -> Optional[str]:
        """Return the step's ``on_error`` as ``Task`` expects it, or None for the default.

        The engine continues past a failure for every value but ``"stop"``, so a
        value it does not know is dropped here rather than passed on.
        """
        value = step_data.get("on_error")
        if value is None:
            return None
        step_name = step_data.get("name") or step_data.get("agent") or "step"
        policy = value.strip().lower() if isinstance(value, str) else None
        if policy not in ("stop", "continue", "retry"):
            logger.warning(
                "Ignoring on_error=%r on step '%s': expected 'stop', 'continue' or 'retry'. "
                "The default, 'stop', applies.", value, step_name,
            )
            return None
        if policy == "retry":
            logger.warning(
                "on_error='retry' on step '%s' adds no attempts ('max_retries' sets those, with "
                "any on_error): if the step still fails, the workflow continues, as with 'continue'.",
                step_name,
            )
        return policy

    # Where ``on_error`` belongs when a step only holds other steps.
    _ON_ERROR_ADVICE = {
        "route": "a route lists agent names, which take no step settings, and stops when one "
                 "fails. To choose per agent, use an 'if' step and set it on the agent steps inside",
        "parallel": "set it on the agent steps inside it",
        "loop": "set it on the agent steps inside it",
        "if": "set it on the agent steps under 'then' and 'else'",
        "include": "set it on the steps of the included recipe",
    }

    @staticmethod
    def _refuse_pause(step_data: Any) -> None:
        """Raise for a step that waits for an answer: ignored, the flow would go on without it."""
        if isinstance(step_data, dict) and 'pause' in step_data:
            raise ValueError(
                "A 'pause:' step works only in the JavaScript SDK: "
                "run the file with `praisonai-ts workflow <file> --cache`"
            )

    def _warn_unused_on_error(self, step_data: Dict) -> None:
        """Say so when ``on_error`` sits on a step that only holds other steps."""
        if step_data.get("on_error") is None:
            return
        # Same order as the dispatch in _parse_single_step.
        forms = ("route", "parallel", "loop", "repeat", "include", "if")
        form = next((key for key in forms if key in step_data), None)
        if form == "loop":
            loop_config = step_data["loop"]
            in_loop = loop_config if isinstance(loop_config, dict) else {}
            if not (step_data.get("steps") or in_loop.get("steps")):
                # A single-step loop passes the key on, unless that step is an include.
                runs_agent = "agent" in step_data or "step" in step_data or "step" in in_loop
                form = "include" if "include" in step_data and not runs_agent else None
        if form in self._ON_ERROR_ADVICE:
            logger.warning(
                "'on_error' on a '%s' step has no effect: %s.", form, self._ON_ERROR_ADVICE[form]
            )

    @staticmethod
    def _read_guardrail(data: Dict[str, Any]) -> Any:
        """The guardrail of an agent, a task or a step: ``guardrails``, else ``guardrail``, as in ``Task``."""
        value = data.get("guardrails")
        return value if value is not None else data.get("guardrail")

    def _parse_agent_step(
        self, step_data: Dict, index: int = 0, step_names: Optional[set[str]] = None,
        position: Optional[int] = None,
    ) -> Union[Agent, Task]:
        """Bind step settings to a Task while retaining the configured agent.

        ``position`` picks the default prompt when it differs from ``index``
        (a parallel branch's prompt must not depend on its branch number).
        """
        agent_id = step_data["agent"]
        if isinstance(agent_id, dict):
            approval = agent_id.get("approval")
            if any(
                isinstance(block, dict) and block.get("permissions") is not None
                for block in (agent_id, approval)
            ):
                raise ValueError(
                    "The agent of a step cannot have 'permissions' of its own here. "
                    "Put the rules under 'permissions' at the top of the file."
                )
            inline_name = agent_id.get("name") or step_data.get("name") or f"step_{index + 1}"
            agent = self._create_agent(inline_name, agent_id)
            from ..permissions.manager import attach_file_permissions
            attach_file_permissions(
                agent, {}, {"permissions": getattr(self, "_current_permissions", None)}
            )
            if hasattr(self, "_inline_approvals"):
                self._inline_approvals.append((agent, approval))
        else:
            if agent_id not in self._agents:
                raise ValueError(f"Agent '{agent_id}' not defined in agents section")
            agent = self._agents[agent_id]
        fields = (
            "context", "expected_output", "max_retries", "output_file", "output_json",
            "output_pydantic", "create_directory", "callback", "async_execution",
            "output_variable", "skip_on_failure", "retry_delay",
        )
        options = {key: step_data[key] for key in fields if step_data.get(key) is not None}
        on_error = self._read_on_error(step_data)
        if on_error is not None:
            options["on_error"] = on_error
        guardrail = self._read_guardrail(step_data)
        if guardrail:
            options["guardrails"] = guardrail
        name = step_data.get("name")
        default_name = getattr(agent, "name", f"agent_{index + 1}")
        if not name and step_names is not None:
            if default_name in step_names:
                suffix = index + 1
                while f"{default_name}_{suffix}" in step_names:
                    suffix += 1
                name = f"{default_name}_{suffix}"
            step_names.add(name or default_name)
        action = step_data.get("action")
        if not (name or action or options):
            return agent

        default_action = "{{previous_output}}" if (index if position is None else position) > 0 else "{{input}}"
        task = Task(
            name=name or default_name,
            agent=agent,
            tools=getattr(agent, "tools", None),
            action=action or default_action,
            **options,
        )
        if action:
            task._yaml_has_action = True
        else:
            task._yaml_default_action = True
        return task

    def _parse_include_step(self, step_data: Dict) -> Include:
        """
        Parse an include pattern step.
        
        Args:
            step_data: Step definition with 'include' key
            
        Returns:
            Include pattern object
            
        YAML syntax:
            # Simple include
            - include: wordpress-publisher
            
            # Include with configuration
            - include:
                recipe: wordpress-publisher
                input: "{{previous_output}}"
        """
        include_config = step_data['include']
        
        if isinstance(include_config, str):
            # Simple form: include: recipe-name
            recipe_name = include_config
            input_template = None
        else:
            # Config form: include: {recipe: ..., input: ...}
            recipe_name = include_config.get('recipe', '')
            input_template = include_config.get('input')
        
        return Include(recipe=recipe_name, input=input_template)
    
    def _parse_if_step(self, step_data: Dict):
        """
        Parse a conditional branching (if:) pattern step.
        
        Args:
            step_data: Step definition with 'if' key
            
        Returns:
            If pattern object
            
        YAML syntax:
            - if:
                condition: "{{score}} > 80"
                then:
                  - agent: approver
                else:
                  - agent: rejector
        """
        from .workflows import If
        
        if_config = step_data['if']
        
        condition = if_config.get('condition', '')
        
        then_steps = self._parse_steps(if_config.get('then', []))
        else_steps = self._parse_steps(if_config.get('else', []))

        return If(
            condition=condition,
            then_steps=then_steps,
            else_steps=else_steps if else_steps else None
        )
    
    def _parse_route_step(self, step_data: Dict) -> Dict:
        """
        Parse a route pattern step.
        
        Args:
            step_data: Step definition with 'route' key
            
        Returns:
            Route pattern object
        """
        route_config = step_data['route']
        
        # Build routes dictionary with resolved agents
        routes = {}
        for route_key, agent_ids in route_config.items():
            if not isinstance(agent_ids, list):
                agent_ids = [agent_ids]
            try:
                routes[route_key] = [self._agents[aid] for aid in agent_ids]
            except KeyError as exc:
                raise ValueError(
                    f"Agent '{exc.args[0]}' in route '{route_key}' "
                    "not defined in agents section"
                ) from exc
        
        return route(routes)
    
    def _parse_parallel_step(self, step_data: Dict) -> Dict:
        """
        Parse a parallel pattern step.
        
        Args:
            step_data: Step definition with 'parallel' key
            
        Returns:
            Parallel pattern object
        """
        parallel_config = step_data['parallel']
        
        # Build list of parallel steps
        parallel_steps = []
        for item in parallel_config:
            self._refuse_pause(item)
            if isinstance(item, dict) and 'agent' in item:
                # position 0: only the run knows whether earlier output exists, so
                # a specialized agent's default prompt is settled there.
                parallel_steps.append(self._parse_agent_step(item, len(parallel_steps), position=0))

        # Forward optional fan-out controls so YAML has parity with the Python
        # API. context defaults to "full" (exact pass-through, no data loss);
        # opt into token savings with context: truncate|summarize.
        context_mode = step_data.get('context', 'full')
        on_failure = step_data.get('on_failure', 'partial_ok')
        return parallel(parallel_steps, on_failure=on_failure, context=context_mode)
    
    def _parse_loop_step(self, step_data: Dict):
        """
        Parse a loop pattern step.
        
        Args:
            step_data: Step definition with 'loop' key
            
        Returns:
            Loop pattern object
            
        Supports multiple syntax forms:
            # Simple form with agent at step level (on_error: continue keeps
            # looping past an item whose agent failed)
            - loop:
                over: items
              agent: processor
              on_error: continue
              
            # Nested step form
            - loop:
                over: items
                parallel: true
              step:
                agent: processor
                
            # Full nested form
            - loop:
                over: items
                parallel: true
                max_workers: 4
                step: processor
            
            # Multi-step form (NEW) - steps at step_data level
            - loop:
                over: items
                parallel: true
              steps:
                - agent: researcher
                - agent: writer
            
            # Multi-step form (NEW) - steps inside loop config
            - loop:
                over: items
                parallel: true
                steps:
                  - agent: researcher
                  - agent: writer
        """
        loop_config = step_data['loop']
        
        # Get loop parameters
        over = loop_config.get('over')
        from_csv = loop_config.get('from_csv')
        from_file = loop_config.get('from_file')
        var_name = loop_config.get('var_name', 'item')
        parallel_flag = loop_config.get('parallel', False)
        # context defaults to "full" (exact pass-through); opt into lossy token
        # savings for parallel iterations with context: truncate.
        context_mode = loop_config.get('context', 'full')
        max_workers_raw = loop_config.get('max_workers')
        # Ensure max_workers is int (YAML may parse as string or contain template)
        max_workers = None
        if max_workers_raw is not None:
            try:
                max_workers = int(max_workers_raw)
            except (ValueError, TypeError):
                # If it's a template variable like {{max_workers}}, leave as None
                max_workers = None
        
        # Check for multi-step form (NEW) - steps: at step_data level or inside loop config
        nested_steps = step_data.get('steps') or loop_config.get('steps')
        if nested_steps and isinstance(nested_steps, list) and len(nested_steps) > 0:
            parsed_steps = self._parse_steps(nested_steps)

            if parsed_steps:
                # Extract output_variable from step level
                output_variable = step_data.get('output_variable')
                
                return loop(
                    steps=parsed_steps,
                    over=over, 
                    from_csv=from_csv, 
                    from_file=from_file,
                    var_name=var_name,
                    parallel=parallel_flag, 
                    max_workers=max_workers,
                    output_variable=output_variable,
                    context=context_mode
                )
        
        # Resolve the step/agent to execute (single step - backward compat)
        agent_or_step = None
        
        # First check for agent at step level (original syntax)
        agent_id = step_data.get('agent')
        if agent_id and agent_id in self._agents:
            agent_or_step = self._parse_agent_step({
                "agent": agent_id, "action": step_data.get("action"),
                "on_error": step_data.get("on_error"),
                "max_retries": step_data.get("max_retries"),
            })

        # Check for step: syntax (nested form)
        if 'step' in step_data:
            step_def = step_data['step']
            if isinstance(step_def, dict) and 'agent' in step_def:
                agent_id = step_def['agent']
                if agent_id in self._agents:
                    agent_or_step = self._parse_agent_step({
                        "on_error": step_data.get("on_error"),
                        "max_retries": step_data.get("max_retries"),
                        **step_def,
                    })
            elif isinstance(step_def, str):
                # step: agent_name shorthand
                if step_def in self._agents:
                    agent_or_step = self._parse_agent_step({
                        "agent": step_def, "on_error": step_data.get("on_error"),
                        "max_retries": step_data.get("max_retries"),
                    })
        
        # Check for step inside loop config
        if 'step' in loop_config:
            step_def = loop_config['step']
            if isinstance(step_def, str) and step_def in self._agents:
                agent_or_step = self._parse_agent_step({
                    "agent": step_def, "on_error": step_data.get("on_error"),
                    "max_retries": step_data.get("max_retries"),
                })
        
        # Check for include at step level (include inside loop)
        if agent_or_step is None and 'include' in step_data:
            include_value = step_data['include']
            if isinstance(include_value, str):
                agent_or_step = Include(recipe=include_value)
            elif isinstance(include_value, dict):
                agent_or_step = Include(
                    recipe=include_value.get('recipe', ''),
                    input=include_value.get('input')
                )
        
        if agent_or_step is None:
            raise ValueError("Loop step requires an agent, include, or steps")
        
        # Extract output_variable from step level (where user specifies it in YAML)
        output_variable = step_data.get('output_variable')
        
        return loop(
            step=agent_or_step, 
            over=over, 
            from_csv=from_csv, 
            from_file=from_file,
            var_name=var_name,
            parallel=parallel_flag, 
            max_workers=max_workers,
            output_variable=output_variable,
            context=context_mode
        )
    
    def _parse_repeat_step(self, step_data: Dict) -> Dict:
        """
        Parse a repeat pattern step.
        
        Args:
            step_data: Step definition with 'repeat' key
            
        Returns:
            Repeat pattern object
        """
        repeat_config = step_data['repeat']
        agent_id = step_data.get('agent')
        
        if agent_id and agent_id in self._agents:
            agent = self._parse_agent_step({
                "agent": agent_id, "action": step_data.get("action"),
                "on_error": step_data.get("on_error"),
                "max_retries": step_data.get("max_retries"),
            })

            # Get repeat parameters
            until = repeat_config.get('until')
            max_iterations = repeat_config.get('max_iterations', 5)
            
            # Create condition function from 'until' string
            if isinstance(until, str):
                condition = self._create_condition_from_string(until)
            else:
                condition = until
            
            return repeat(agent, until=condition, max_iterations=max_iterations)
        
        raise ValueError("Repeat step requires an agent")
    
    def _create_condition_from_string(self, condition_str: str) -> Callable:
        """
        Create a condition function from a string.
        
        Args:
            condition_str: Condition string (e.g., "approved", "comprehensive")
            
        Returns:
            Callable condition function
        """
        if "{{" in condition_str:
            from ..conditions.evaluator import evaluate_condition

            def expression(ctx) -> bool:
                return evaluate_condition(
                    condition_str, ctx.variables, previous_output=ctx.previous_result
                )
            return expression

        def condition(ctx) -> bool:
            result = str(ctx.previous_result).lower()
            return condition_str.lower() in result
        return condition
    
    def _parse_generic_step(self, step_data: Dict) -> Task:
        """
        Parse a generic workflow step.
        
        Args:
            step_data: Step definition dictionary
            
        Returns:
            Task object
        """
        name = step_data.get('name', 'step')
        action = step_data.get('action', '')
        on_error = self._read_on_error(step_data)
        options = {} if on_error is None else {'on_error': on_error}
        
        return Task(
            name=name,
            action=action,
            **options,
        )
    
    def register_tool(self, name: str, tool: Callable) -> None:
        """
        Register a tool for use in workflows.
        
        Args:
            name: Tool name as referenced in YAML
            tool: Callable tool function
        """
        self.tool_registry[name] = tool
    
    def register_callback(self, name: str, callback: Callable) -> None:
        """
        Register a callback function.
        
        Args:
            name: Callback name as referenced in YAML
            callback: Callable callback function
        """
        self._callbacks[name] = callback
