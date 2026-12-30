"""
AutoAgents - A class for automatically creating and managing AI agents and tasks.

This class provides a simplified interface for creating and running AI agents with tasks.
It automatically handles agent creation, task setup, and execution flow.
"""

from .agents import AgentManager
from ..agent.agent import Agent
from ..llm.model_providers import DEFAULT_MODEL, resolve_provider
from ..task.task import Task
from typing import List, Any, Optional, Dict, Tuple, Union
from praisonaiagents._logging import get_logger
import os
from pydantic import BaseModel, ConfigDict
from ..main import display_instruction, display_tool_call, display_interaction
import json
import sys
import warnings

logger = get_logger(__name__)


def __getattr__(name):
    """Lazily expose selected llm symbols as module attributes.

    Keeps ``praisonaiagents.agents`` import light (the heavy ``llm.llm`` and
    ``llm.openai_client`` module bodies are only loaded on first use) while
    still allowing these names to be resolved and patched as module-level
    attributes (e.g. ``patch('...autoagents.LLM')``).
    """
    if name in ("get_openai_client", "LLM", "OpenAIClient"):
        from .. import llm as _llm
        value = getattr(_llm, name)
        setattr(sys.modules[__name__], name, value)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Define Pydantic models for structured output
class TaskConfig(BaseModel):
    name: str
    description: str
    expected_output: str
    tools: List[str]

class AgentConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str
    role: str
    goal: str
    backstory: str
    tools: List[str]
    tasks: List[TaskConfig]

class AutoAgentsConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    main_instruction: str
    process_type: str
    agents: List[AgentConfig]

class AutoAgents(AgentManager):
    def __init__(
        self,
        instructions: str,
        tools: Optional[List[Any]] = None,
        verbose: bool = False,
        process: str = "sequential",
        manager_llm: Optional[str] = None,
        max_retries: int = 5,
        completion_checker: Optional[Any] = None,
        allow_code_execution: bool = False,
        memory: bool = True,
        markdown: bool = True,
        self_reflect: Optional[bool] = None,
        max_reflect: Optional[int] = None,
        min_reflect: Optional[int] = None,
        llm: Optional[str] = None,
        code_execution_mode: str = "safe",
        embedder_config: Optional[Dict[str, Any]] = None,
        knowledge_sources: Optional[List[Any]] = None,
        use_system_prompt: bool = True,
        cache: bool = True,
        allow_delegation: bool = False,
        step_callback: Optional[Any] = None,
        system_template: Optional[str] = None,
        prompt_template: Optional[str] = None,
        response_template: Optional[str] = None,
        max_rpm: Optional[int] = None,
        max_execution_time: Optional[int] = None,
        max_iter: Optional[int] = None,
        reflect_llm: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_agents: int = 3,  # Maximum number of agents
        autonomy: Optional[Any] = None,  # Union[bool, dict, AutonomyConfig] - Enable autonomy for all agents
        # ============================================================
        # CONSOLIDATED PARAMS (new SDK contract - take precedence)
        # ============================================================
        output: Optional[Any] = None,  # Union[str, OutputConfig] - overrides verbose/markdown
        reflection: Optional[Any] = None,  # Union[bool, ReflectionConfig] - overrides self_reflect/max_reflect/min_reflect/reflect_llm
        caching: Optional[Any] = None,  # Union[bool, CachingConfig] - overrides cache
        knowledge: Optional[Any] = None,  # Union[bool, List[str], KnowledgeConfig] - overrides knowledge_sources/embedder_config
        execution: Optional[Any] = None,  # Union[str, ExecutionConfig] - overrides max_iter
        guardrails: Optional[Any] = None,  # Union[bool, Callable, GuardrailConfig]
        web: Optional[Any] = None,  # Union[bool, WebConfig]
        hooks: Optional[Any] = None,  # HooksConfig
    ):
        """Initialize AutoAgents with configuration for automatic agent and task creation."""
        if max_agents < 1:
            raise ValueError("max_agents must be at least 1")
        if max_agents > 10:
            raise ValueError("max_agents cannot exceed 10")
            
        # Store all configuration parameters first
        self.instructions = instructions
        self.tools = tools or []
        self._no_tools = tools is not None and not tools  # an empty list: not even default tools
        self.verbose = verbose  # Store verbose parameter
        self.max_agents = max_agents  # Store max_agents parameter
        self.allow_code_execution = allow_code_execution
        self.memory = memory
        self.markdown = markdown
        self.self_reflect = self_reflect
        self.max_reflect = max_reflect
        self.min_reflect = min_reflect
        self.llm = llm or os.getenv('OPENAI_MODEL_NAME', DEFAULT_MODEL)
        self.code_execution_mode = code_execution_mode
        self.embedder_config = embedder_config
        self.knowledge_sources = knowledge_sources
        self.use_system_prompt = use_system_prompt
        self.cache = cache
        self.allow_delegation = allow_delegation
        self.step_callback = step_callback
        self.system_template = system_template
        self.prompt_template = prompt_template
        self.response_template = response_template
        self.max_rpm = max_rpm
        self.max_execution_time = max_execution_time
        self.max_iter = max_iter
        self.reflect_llm = reflect_llm
        self.base_url = base_url
        self.api_key = api_key
        self.llm = self._with_provider(self.llm)
        self.autonomy = autonomy  # Store autonomy config for agents
        
        # Store consolidated params (new SDK contract - take precedence over legacy)
        self._output = output
        self._reflection = reflection
        self._caching = caching
        self._knowledge = knowledge
        self._execution = execution
        self._guardrails = guardrails
        self._web = web
        self._hooks = hooks
        if allow_delegation:
            warnings.warn(
                "AutoAgents(allow_delegation=True) has no effect. "
                "Use Agent(handoffs=[...]) for agents that pass work on.",
                UserWarning, stacklevel=2,
            )
        
        # Display initial instruction
        if self.verbose:
            display_instruction(f"🎯 Main Task: {self.instructions}")
            display_instruction(f"📊 Maximum Agents: {self.max_agents}")
            if self.tools:
                tool_names = [t.__name__ if hasattr(t, '__name__') else str(t) for t in self.tools]
                display_tool_call(f"🛠️  Available Tools: {', '.join(tool_names)}")
        
        # Generate agents and tasks configuration
        config = self._generate_config()
        agents, tasks = self._create_agents_and_tasks(config)
        
        # Display agents and their tasks
        if self.verbose:
            self._display_agents_and_tasks(agents, tasks)
        
        # Initialize parent class with generated agents and tasks
        # Use consolidated output= instead of legacy verbose=
        super().__init__(
            agents=agents,
            tasks=tasks,
            process=process,
            manager_llm=manager_llm or self.llm,
            model=self.llm,  # Default model for the generated members
            output=self._output,  # Consolidated output param
            execution=self._execution,
            hooks=self._hooks,
            memory=self.memory,
            reflection=self._reflection,
            caching=self._caching,
            guardrails=self._guardrails,
            web=self._web,
            autonomy=self.autonomy,
        )

    def _display_agents_and_tasks(self, agents: List[Agent], tasks: List[Task]):
        """Display the created agents and their assigned tasks"""
        display_instruction("\n🤖 Generated Agents and Tasks:")
        
        # Create a mapping of agents to their tasks
        agent_tasks = {}
        for task in tasks:
            if task.agent not in agent_tasks:
                agent_tasks[task.agent] = []
            agent_tasks[task.agent].append(task)
        
        # Display each agent and their tasks
        for agent in agents:
            agent_tools = [t.__name__ if hasattr(t, '__name__') else str(t) for t in agent.tools]
            display_interaction(
                f"\n👤 Agent: {agent.name}",
                f"""Role: {agent.role}
Goal: {agent.goal}
Tools: {', '.join(agent_tools)}"""
            )
            
            # Display tasks for this agent
            if agent in agent_tasks:
                for i, task in enumerate(agent_tasks[agent], 1):
                    task_tools = [t.__name__ if hasattr(t, '__name__') else str(t) for t in task.tools]
                    display_instruction(
                        f"""  📋 Task {i}: {task.name}
     Description: {task.description}
     Expected Output: {task.expected_output}
     Tools: {', '.join(task_tools)}"""
                    )

    def _get_available_tools(self) -> List[str]:
        """Get list of available tools"""
        if not self.tools:
            return []
        return [t.__name__ if hasattr(t, '__name__') else str(t) for t in self.tools]

    def _get_tool_by_name(self, tool_name: str) -> Optional[Any]:
        """Get tool object by its name"""
        for tool in self.tools:
            if (hasattr(tool, '__name__') and tool.__name__ == tool_name) or str(tool) == tool_name:
                return tool
        return None

    def _assign_tools_to_agent(self, agent_config: AgentConfig) -> List[Any]:
        """
        Assign appropriate tools to an agent based on its role and tasks.
        
        Args:
            agent_config: The agent configuration containing role and required tools
            
        Returns:
            List of tool objects assigned to this agent
        """
        assigned_tools = []
        tool_names = set(agent_config.tools)
        
        # Also look at task requirements
        for task in agent_config.tasks:
            tool_names.update(task.tools)
        
        # Assign tools that match the requirements
        for tool_name in tool_names:
            tool = self._get_tool_by_name(tool_name)
            if tool:
                assigned_tools.append(tool)
        
        # If no specific tools matched but we have tools available,
        # assign all tools to ensure functionality
        if not assigned_tools and self.tools:
            assigned_tools = self.tools
            
        return assigned_tools

    def _validate_config(self, config: AutoAgentsConfig) -> tuple[bool, str]:
        """
        Validate that the configuration has proper TaskConfig objects.
        
        Returns:
            Tuple of (is_valid, error_message)
        """
        for agent_idx, agent in enumerate(config.agents):
            if not hasattr(agent, 'tasks') or not agent.tasks:
                return False, f"Agent '{agent.name}' has no tasks defined"
            
            for task_idx, task in enumerate(agent.tasks):
                # Check if task is a proper TaskConfig instance
                if not isinstance(task, TaskConfig):
                    return False, f"Task at index {task_idx} for agent '{agent.name}' is not a proper TaskConfig object"
                
                # Check required fields
                if not task.name:
                    return False, f"Task at index {task_idx} for agent '{agent.name}' has no name"
                if not task.description:
                    return False, f"Task at index {task_idx} for agent '{agent.name}' has no description"
                if not task.expected_output:
                    return False, f"Task at index {task_idx} for agent '{agent.name}' has no expected_output"
                if task.tools is None:
                    return False, f"Task at index {task_idx} for agent '{agent.name}' has no tools field"
        
        return True, ""

    def _with_provider(self, model: str) -> str:
        """Name the provider of a bare Claude or Gemini model.

        An agent sends a bare name to its OpenAI client, and LiteLLM sends a bare Gemini name to
        Vertex AI, which takes no key. With a ``base_url`` or a compatible server the name stays.
        """
        if self.base_url or not isinstance(model, str) or not model.lower().startswith(("claude-", "gemini-", "gemma-")):
            return model
        from ..llm.openai_client import _env_base_url, _is_openai_url
        if not _is_openai_url(_env_base_url()):
            return model
        if model.lower().startswith("claude-"):
            return f"anthropic/{model}"
        has_key = self.api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return f"gemini/{model}" if has_key else model

    def _plans_on_openai_client(self) -> bool:
        """Whether the built-in OpenAI client sends the planning request; ``LLM`` sends the rest."""
        from ..llm import supports_structured_outputs
        if not self.llm or not supports_structured_outputs(self.llm):
            return False
        routed = "/" in self.llm
        if resolve_provider(self.llm) in (None, "openai"):
            return not routed  # LiteLLM takes the prefix of ``openai/<name>`` off, the client does not
        # Another provider's model, with the key or URL of that provider.
        if self.base_url or (routed and self.api_key):
            return False
        # Else only an OpenAI-compatible server set in the environment takes such a name.
        from ..llm.openai_client import _env_base_url, _is_openai_url
        return not _is_openai_url(_env_base_url())

    def _generate_config(self) -> AutoAgentsConfig:
        """Generate the configuration for agents and tasks with retry logic"""
        base_prompt = f"""
Generate a configuration for AI agents to accomplish this task: "{self.instructions}"

The configuration should include:
1. A main instruction that clearly states the overall goal
2. A process type (sequential, workflow, or hierarchical)
3. A list of maximum {self.max_agents} agents (no more, no less), each with:
   - Name, role, goal, and backstory
   - List of required tools from: {self._get_available_tools()}
   - Only add tools that are needed for the agent to perform its task
   - Only one task per agent. Add more than one task if absolutely necessary.
   - List of specific tasks they need to perform
   - Whether they should self-reflect or allow delegation

Requirements:
1. Each agent should have clear, focused responsibilities
2. Tasks should be broken down into manageable steps
3. Tool selection should be appropriate for each task
4. The process type should match the task requirements
5. Generate maximum {self.max_agents} agents to handle this task efficiently

Return the configuration in a structured JSON format matching this exact schema:
{{
  "main_instruction": "Overall goal description",
  "process_type": "sequential|workflow|hierarchical",
  "agents": [
    {{
      "name": "Agent Name",
      "role": "Agent Role",
      "goal": "Agent Goal",
      "backstory": "Agent Backstory",
      "tools": ["tool1", "tool2"],
      "tasks": [
        {{
          "name": "Task Name",
          "description": "Detailed task description",
          "expected_output": "What the task should produce",
          "tools": ["tool1", "tool2"]
        }}
      ]
    }}
  ]
}}

IMPORTANT: Each task MUST be an object with name, description, expected_output, and tools fields, NOT a simple string.
"""
        
        max_retries = 3
        last_response = None
        last_error = None
        
        for attempt in range(max_retries):
            # Initialize variables for this attempt
            use_openai_structured = False
            client = None
            
            # Prepare prompt for this attempt
            if attempt > 0 and last_error:
                # On retry, include the previous response (when one was received) and error
                previous = (
                    f"Your previous response was:\n```json\n{last_response}\n```\n\n"
                    if last_response else ""
                )
                prompt = f"""{base_prompt}

PREVIOUS ATTEMPT FAILED!
{previous}Error: {last_error}

REMEMBER: Tasks MUST be objects with the following structure:
{{
  "name": "Task Name",
  "description": "Task Description",
  "expected_output": "Expected Output",
  "tools": ["tool1", "tool2"]
}}

DO NOT use strings for tasks. Each task MUST be a complete object with all four fields."""
            else:
                prompt = base_prompt
            # A reply that fails to parse must not be paired with an older one.
            last_response = None

            # Resolve get_openai_client / OpenAIClient / LLM via module attributes so
            # they stay lazily loaded yet remain patchable in tests (see module __getattr__).
            _module = sys.modules[__name__]
            try:
                if self._plans_on_openai_client():
                    if self.base_url or self.api_key:
                        # Private client: honour the configured endpoint without
                        # replacing the process-wide client.
                        client = _module.OpenAIClient(api_key=self.api_key, base_url=self.base_url)
                    else:
                        client = _module.get_openai_client()
                    use_openai_structured = True
            except Exception as e:
                # If OpenAI client is not available, we'll use the LLM class
                get_logger(__name__).debug(f"OpenAI client not available, falling back to LLM class: {e}")
            
            try:
                if use_openai_structured and client:
                    # Use OpenAI's structured output for OpenAI models (backward compatibility)
                    config = client.parse_structured_output(
                        messages=[
                            {"role": "system", "content": "You are a helpful assistant designed to generate AI agent configurations."},
                            {"role": "user", "content": prompt}
                        ],
                        response_format=AutoAgentsConfig,
                        model=self.llm
                    )
                    # Store the response for potential retry
                    last_response = json.dumps(config.model_dump(), indent=2)
                else:
                    # Use LLM class for all other providers (Gemini, Anthropic, etc.)
                    llm_instance = _module.LLM(model=self.llm, base_url=self.base_url, api_key=self.api_key)

                    response_text = llm_instance.get_response(
                        prompt=prompt,
                        system_prompt="You are a helpful assistant designed to generate AI agent configurations.",
                        output_pydantic=AutoAgentsConfig,
                        temperature=0.7,
                        stream=False,
                        verbose=False
                    )
                    
                    # Store the raw response for potential retry
                    last_response = response_text
                    
                    # Parse the JSON response
                    try:
                        # First try to parse as is
                        config_dict = json.loads(response_text)
                        config = AutoAgentsConfig(**config_dict)
                    except json.JSONDecodeError:
                        # If that fails, try to extract JSON from the response
                        # Handle cases where the model might wrap JSON in markdown blocks
                        cleaned_response = response_text.strip()
                        if cleaned_response.startswith("```json"):
                            cleaned_response = cleaned_response[7:]
                        if cleaned_response.startswith("```"):
                            cleaned_response = cleaned_response[3:]
                        if cleaned_response.endswith("```"):
                            cleaned_response = cleaned_response[:-3]
                        cleaned_response = cleaned_response.strip()
                        
                        config_dict = json.loads(cleaned_response)
                        config = AutoAgentsConfig(**config_dict)
                
                # Validate the configuration
                is_valid, error_msg = self._validate_config(config)
                if not is_valid:
                    last_error = error_msg
                    if attempt < max_retries - 1:
                        logger.warning(f"Configuration validation failed (attempt {attempt + 1}/{max_retries}): {error_msg}")
                        continue
                    else:
                        raise ValueError(f"Configuration validation failed after {max_retries} attempts: {error_msg}")
                
                # Ensure we have exactly max_agents number of agents
                if len(config.agents) > self.max_agents:
                    config.agents = config.agents[:self.max_agents]
                elif len(config.agents) < self.max_agents:
                    logger.warning(f"Generated {len(config.agents)} agents, expected {self.max_agents}")
                
                return config
                
            except Exception as e:
                # JSONDecodeError and pydantic ValidationError are ValueErrors too;
                # retry them, and re-raise the original exception after the last attempt.
                last_error = str(e)
                if attempt < max_retries - 1:
                    logger.warning(f"Error generating configuration (attempt {attempt + 1}/{max_retries}): {e}")
                    continue
                else:
                    logger.error(f"Error generating configuration after {max_retries} attempts: {e}")
                    raise
        
        # This should never be reached due to the raise statements above
        raise RuntimeError(f"Failed to generate valid configuration after {max_retries} attempts")

    def _member_execution(self):
        if self._execution is not None:
            return self._execution
        overrides = {}
        if self.max_iter is not None:
            # A file's max_steps would otherwise take precedence over this explicit limit.
            overrides.update(max_iter=self.max_iter, max_steps=None)
        if self.max_rpm is not None:
            overrides["max_rpm"] = self.max_rpm
        if self.max_execution_time is not None:
            overrides["max_execution_time"] = self.max_execution_time
        if self.allow_code_execution or self.code_execution_mode != "safe":
            # Legacy code execution never granted generated code access to member tools.
            overrides.update(
                code_execution=bool(self.allow_code_execution), code_mode=self.code_execution_mode,
                code_tools=False, code_tools_allow=None,
            )
        if not overrides:
            return None

        # Passing an explicit config bypasses Agent's file defaults, so overlay only supplied limits.
        from ..config.feature_configs import ExecutionConfig
        from ..config.loader import apply_config_defaults
        defaults = apply_config_defaults("execution", None, dict) or {}
        return ExecutionConfig(**{**defaults, **overrides})

    def _legacy_reflection_config(self):
        # Omission lets Agent read project defaults. Only True explicitly opts into extra calls.
        if self.self_reflect is not True:
            return None if self.self_reflect is None else False
        from ..config.feature_configs import ReflectionConfig
        from ..config.loader import get_default
        defaults = get_default("reflection")
        settings = {}
        if isinstance(defaults, dict):
            keys = ("min_iterations", "max_iterations", "llm", "prompt")
            settings = {key: defaults[key] for key in keys if key in defaults}
            for legacy, canonical in (("min_reflect", "min_iterations"), ("max_reflect", "max_iterations")):
                if legacy in defaults:
                    settings.setdefault(canonical, defaults[legacy])
        if self.min_reflect is not None:
            settings["min_iterations"] = self.min_reflect
        if self.max_reflect is not None:
            settings["max_iterations"] = self.max_reflect
        if self.reflect_llm is not None:
            settings["llm"] = self.reflect_llm
        return ReflectionConfig(**settings)

    def _member_caching(self):
        # cache=True is the default, so it leaves the project's own setting alone.
        return False if self._caching is None and not self.cache else self._caching

    def _member_hooks(self):
        if self._hooks is not None or self.step_callback is None:
            return self._hooks
        from ..config.feature_configs import HooksConfig
        return HooksConfig(on_step=self.step_callback)

    def _member_templates(self):
        if self.use_system_prompt and not (self.system_template or self.prompt_template or self.response_template):
            return None
        from ..config.feature_configs import TemplateConfig
        return TemplateConfig(
            system=self.system_template, prompt=self.prompt_template,
            response=self.response_template, use_system_prompt=self.use_system_prompt,
        )

    def _create_agents_and_tasks(self, config: AutoAgentsConfig) -> Tuple[List[Agent], List[Task]]:
        """Create agents and tasks from configuration"""
        agents = []
        tasks = []
        
        for agent_config in config.agents:
            # Get appropriate tools for this agent
            agent_tools = self._assign_tools_to_agent(agent_config)
            
            # Create the agent with all parameters
            # Consolidated params take precedence over legacy params
            # Use consolidated knowledge if provided, else fall back to legacy knowledge_sources
            effective_knowledge = self._knowledge if self._knowledge is not None else self.knowledge_sources
            
            agent = Agent(
                name=agent_config.name,
                role=agent_config.role,
                goal=agent_config.goal,
                backstory=agent_config.backstory,
                tools=agent_tools or ([] if self._no_tools else None),
                memory=self.memory,
                model=self.llm,  # model= is canonical; llm= warns as deprecated
                base_url=self.base_url,
                api_key=self.api_key,
                # Consolidated params (new SDK contract)
                output=self._output,  # Overrides verbose/markdown
                reflection=self._reflection if self._reflection is not None else self._legacy_reflection_config(),
                caching=self._member_caching(),
                knowledge=effective_knowledge,  # Overrides knowledge_sources/embedder_config
                execution=self._member_execution(),
                guardrails=self._guardrails,
                web=self._web,
                hooks=self._member_hooks(),
                templates=self._member_templates(),
                autonomy=self.autonomy,
            )
            agents.append(agent)
            
            # Create tasks for this agent
            for task_config in agent_config.tasks:
                # Get task-specific tools
                task_tools = [self._get_tool_by_name(t) for t in task_config.tools]
                task_tools = [t for t in task_tools if t]  # Remove None values
                
                # If no specific tools matched, use agent's tools
                if not task_tools:
                    task_tools = agent_tools
                
                task = Task(
                    name=task_config.name,
                    description=task_config.description,
                    expected_output=task_config.expected_output,
                    agent=agent,
                    tools=task_tools  # Use task-specific tools
                )
                tasks.append(task)
        
        return agents, tasks

    async def astart(self) -> Union[str, Dict[str, Any]]:
        """
        Async version of start() method.
        Creates tasks based on the instructions, then starts execution.
        Returns the task status and results dictionary.
        """
        return await super().astart()

    def start(self) -> Union[str, Dict[str, Any]]:
        """
        Creates tasks based on the instructions, then starts execution.
        Returns the task status and results dictionary.
        """
        return super().start()
# AutoAgents is now the primary class name (no alias needed)
