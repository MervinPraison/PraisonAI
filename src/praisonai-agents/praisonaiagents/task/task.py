from praisonaiagents._logging import get_logger
import asyncio
import inspect
from typing import List, Optional, Dict, Any, Type, Callable, Union, Coroutine, Literal, Tuple
from pydantic import BaseModel
from ..output.models import TaskOutput
from ..agent.agent import Agent
import uuid
import os
import time

from .protocols import TaskStatus, TaskLifecycleManager
from ..llm.model_providers import default_auxiliary_model

# Set up logger
logger = get_logger(__name__)

# Shared lifecycle manager (stateless, thread-safe)
_lifecycle_manager = TaskLifecycleManager()

class Task:
    """
    A unit of work that can be executed by an Agent or a custom handler function.
    
    Task is the unified abstraction for both AgentManager tasks and Workflow steps.
    It supports all features from the legacy Task class.
    
    Simple Usage:
        task = Task(description="Research AI trends")
        
    With action alias (from Task):
        task = Task(action="Write a blog post about {{topic}}")
        
    With custom handler function:
        task = Task(
            name="process_data",
            action="Process the input",
            handler=my_custom_function
        )
        
    With loop iteration:
        task = Task(
            action="Process {{item}}",
            loop_over="items",
            loop_var="item"
        )

    Grouped settings (each replaces several flat parameters, which keep working):
        output=TaskOutputConfig(file=, json_model=, pydantic_model=, variable=)
        execution=TaskExecutionConfig(async_exec=, quality_check=, rerun=, max_retries=, on_error=)
        routing=TaskRoutingConfig(next_steps=, branches=)
        context=TaskContextConfig(from_steps=, retain_full=)
    (from ``praisonaiagents.workflows.workflow_configs``).

    Runtime state: ``status``, ``result``, ``id``, ``retry_count`` and
    ``loop_state`` are set by the framework while the task runs. They are
    accepted for backward compatibility; leave them at their defaults.

    In an AgentTeam, a positive ``max_retries=N`` retains its legacy cap of N
    attempts; zero still runs once. Omitted budgets inherit explicitly configured
    team caps; untouched settings retain the legacy 3 attempts.
    The public ``max_retries`` attribute is the task-level value (3 when
    omitted), not the effective inherited budget used by an AgentTeam.
    """
    def __init__(
        self,
        description: Optional[str] = None,
        expected_output: Optional[str] = None,
        agent: Optional[Agent] = None,
        name: Optional[str] = None,
        tools: Optional[List[Any]] = None,
        context: Optional[List[Union[str, List, 'Task']]] = None,
        depends_on: Optional[List[Union[str, List, 'Task']]] = None,  # Alias for context (clearer semantics)
        async_execution: Optional[bool] = False,
        config: Optional[Dict[str, Any]] = None,
        output_file: Optional[str] = None,
        output_json: Optional[Type[BaseModel]] = None,
        output_pydantic: Optional[Type[BaseModel]] = None,
        callback: Optional[Union[Callable[[TaskOutput], Any], Callable[[TaskOutput], Coroutine[Any, Any, Any]]]] = None,
        on_task_complete: Optional[Union[Callable[[TaskOutput], Any], Callable[[TaskOutput], Coroutine[Any, Any, Any]]]] = None,
        status: str = "not started",
        result: Optional[TaskOutput] = None,
        create_directory: Optional[bool] = False,
        id: Optional[int] = None,
        images: Optional[List[str]] = None,
        next_tasks: Optional[List[str]] = None,
        task_type: str = "task",
        human_input: bool = False,
        human_review_prompt: Optional[str] = None,
        condition: Optional[Dict[str, List[str]]] = None,
        is_start: bool = False,
        loop_state: Optional[Dict[str, Union[str, int]]] = None,
        memory=None,
        quality_check=True,
        input_file: Optional[str] = None,
        rerun: bool = False,
        retain_full_context: bool = False,
        guardrail: Optional[Union[Callable[[TaskOutput], Tuple[bool, Any]], str]] = None,
        guardrails: Optional[Union[Callable[[TaskOutput], Tuple[bool, Any]], str]] = None,
        max_retries: Optional[int] = None,
        retry_count: int = 0,
        agent_config: Optional[Dict[str, Any]] = None,
        variables: Optional[Dict[str, Any]] = None,
        # ============================================================
        # ROBUSTNESS PARAMS (graceful degradation & retry control)
        # ============================================================
        skip_on_failure: bool = False,  # Allow workflow to continue if this task fails
        retry_delay: float = 0.0,  # Seconds between retries (supports exponential backoff)
        on_error: str = "stop",  # Flow control: "stop", "continue", or "retry"
        # ============================================================
        # NEW PARAMS FROM WORKFLOWSTEP (Phase 4 Consolidation)
        # ============================================================
        # Action alias - alternative to description (user-friendly)
        action: Optional[str] = None,
        # Handler function - custom function instead of agent
        handler: Optional[Callable] = None,
        # Condition function - check if task should run
        should_run: Optional[Callable] = None,
        # Loop support - iterate over a list
        loop_over: Optional[str] = None,
        loop_var: str = "item",
        # Consolidated config objects (from Task)
        execution: Optional[Any] = None,
        routing: Optional[Dict[str, List[str]]] = None,  # Renamed from condition for clarity
        output_config: Optional[Any] = None,
        # ============================================================
        # UNIFIED OUTPUT PARAMETER (consolidates all output configs)
        # ============================================================
        # Single output param that handles: file path (str), Pydantic model, TaskOutputConfig
        output: Optional[Any] = None,
        # ============================================================
        # UNIFIED CONDITION SYNTAX (same as AgentFlow)
        # ============================================================
        # String-based condition expression (e.g., "{{score}} > 80")
        when: Optional[str] = None,
        # Task to route to when condition is True
        then_task: Optional[str] = None,
        # Task to route to when condition is False
        else_task: Optional[str] = None,
        # Feature configs (from Task)
        autonomy: Optional[Any] = None,
        knowledge: Optional[Any] = None,
        web: Optional[Any] = None,
        reflection: Optional[Any] = None,
        planning: Optional[Any] = None,
        hooks: Optional[Any] = None,
        caching: Optional[Any] = None,
        # Output variable name for workflow variable assignment
        output_variable: Optional[str] = None,
        # Failure handling policy configuration
        fail_on_callback_error: bool = False,
        fail_on_memory_error: bool = False,
        max_retry_delay: float = 300,  # Longest wait in seconds between two retries in an AgentTeam
    ):
        # Add check if memory config is provided
        if memory is not None or (config and config.get('memory_config')):
            try:
                from ..memory.memory import Memory
                MEMORY_AVAILABLE = True
            except ImportError as e:
                logger.warning(f"Memory dependency missing: {e}")
                logger.warning("Some memory features may not work. Install with: pip install \"praisonaiagents[memory]\"")
                MEMORY_AVAILABLE = False
                # Don't raise - let it continue with limited functionality

        # Handle action as alias for description (from Task)
        # If action provided but description not, use action as description
        if action is not None and description is None:
            description = action
        # Store both - action is the user-friendly alias
        self.action = action if action is not None else description
        
        # Validate that we have either description, action, or handler
        # A handler (callable) is valid on its own - it IS the task logic
        if description is None and handler is None:
            raise ValueError("Task requires either 'description', 'action', or 'handler' parameter")
        
        self.input_file = input_file
        self.id = str(uuid.uuid4()) if id is None else str(id)
        self.name = name
        self.description = description
        self.expected_output = expected_output if expected_output is not None else "Complete the task successfully"
        self.agent = agent
        self.tools = tools if tools else []
        self._no_tools = tools is not None and not tools  # an empty list was given: not even default tools
        # A TaskContextConfig (markdown workflows build one) carries settings, not
        # tasks: unpack it so the engine sees context_from / retain_full_context
        # and .context stays a list of tasks (F-20).
        if hasattr(context, "from_steps") and hasattr(context, "retain_full"):
            self.context_from = list(context.from_steps) if context.from_steps else None
            retain_full_context = bool(context.retain_full)
            context = None
        # Handle depends_on as alias for context (depends_on takes precedence)
        if depends_on is not None:
            self.context = depends_on
        else:
            self.context = context if context else []
        # Store depends_on as property alias for context
        self._depends_on = self.context
        self.async_execution = async_execution
        self.config = config if config else {}
        self.output_file = output_file
        self.output_json = output_json
        self.output_pydantic = output_pydantic
        # Handle callback/on_task_complete: on_task_complete is canonical, callback is deprecated
        if callback is not None and on_task_complete is None:
            from ..utils import warn_deprecated_param
            warn_deprecated_param(
                "callback",
                since="1.0.0",
                removal="2.0.0",
                alternative="use 'on_task_complete' instead. Example: Task(on_task_complete=my_fn)",
                stacklevel=3
            )
            self.callback = callback
        elif callback is not None and on_task_complete is not None:
            raise ValueError(
                "Cannot specify both 'callback' and 'on_task_complete'. "
                "Use 'on_task_complete' only (callback is deprecated)."
            )
        else:
            # on_task_complete takes precedence (or both are None)
            self.callback = on_task_complete
        self.status = TaskStatus(status) if status in TaskStatus._value2member_map_ else status
        self.result = result
        self._last_agent_error: Optional[Exception] = None
        self._guardrail_emptied = False
        self.create_directory = create_directory
        self.images = images if images else []
        self.next_tasks = next_tasks if next_tasks else []
        self.task_type = task_type
        #: Require a person to approve this task's OUTPUT before the next task
        #: consumes it. Distinct from the approval system, which gates a TOOL
        #: CALL, and from guardrails, which validate automatically. Python
        #: parity target: CrewAI's Task(human_input=True).
        self.human_input = human_input
        #: What the reviewer is asked. Defaults to a generic prompt.
        self.human_review_prompt = human_review_prompt
        self.condition = condition if condition else {}
        self.is_start = is_start
        self.loop_state = loop_state if loop_state else {}
        self.memory = memory
        self.quality_check = quality_check
        self.rerun = rerun # Assigning the rerun parameter
        self.retain_full_context = retain_full_context
        # Handle guardrail/guardrails: guardrails (plural) is canonical, guardrail (singular) is deprecated
        if guardrail is not None and guardrails is None:
            from ..utils import warn_deprecated_param
            warn_deprecated_param(
                "guardrail",
                since="1.0.0", 
                removal="2.0.0",
                alternative="use 'guardrails' instead. Example: Task(guardrails=my_fn)",
                stacklevel=3
            )
        # guardrails takes precedence over guardrail
        self.guardrail = guardrails if guardrails is not None else guardrail
        from ..config.feature_configs import GuardrailConfig
        if isinstance(self.guardrail, GuardrailConfig):  # as Agent accepts it
            on_fail = getattr(self.guardrail.on_fail, "value", self.guardrail.on_fail)
            if on_fail != "retry" or self.guardrail.policy is not None or self.guardrail.policies:
                raise ValueError("GuardrailConfig supports only on_fail='retry', and no policy or "
                                 "policies; Agent refuses the same settings.")
            if max_retries is None:
                max_retries = self.guardrail.max_retries
            self.guardrail = self.guardrail.validator or self.guardrail.llm_validator
        self.max_retries = max_retries
        self.retry_count = retry_count
        self._guardrail_fn = None
        self.validation_feedback = None  # Store validation failure feedback for retry attempts
        self.agent_config = agent_config  # Per-task agent configuration {role, goal, backstory, llm}
        self.variables = variables if variables else {}  # Variables for substitution in description
        self.non_fatal_errors = []  # Accumulate non-fatal errors for visibility
        
        # Failure handling policy configuration
        self.fail_on_callback_error = fail_on_callback_error
        self.fail_on_memory_error = fail_on_memory_error

        # ============================================================
        # ROBUSTNESS PARAMS (graceful degradation & retry control)
        # ============================================================
        self.skip_on_failure = skip_on_failure
        self.retry_delay = retry_delay
        self.max_retry_delay = max_retry_delay

        # ============================================================
        # NEW PARAMS FROM WORKFLOWSTEP (Phase 4 Consolidation)
        # ============================================================
        # Handler function - custom function instead of agent
        self.handler = handler
        # Condition function - check if task should run
        self.should_run = should_run
        # Loop support - iterate over a list
        self.loop_over = loop_over
        self.loop_var = loop_var
        # Consolidated config objects (from Task)
        self.execution = execution
        # ============================================================
        # RESOLVE EXECUTION CONFIG FIELDS TO TASK PROPERTIES
        # Precedence: Direct params (if non-default) > Config object > Defaults
        # We check if direct param equals its default to determine if user set it
        # ============================================================
        if execution is not None:
            # Resolve async_exec -> async_execution
            # Only apply config if direct param was NOT explicitly set (is default False)
            if hasattr(execution, 'async_exec'):
                # async_execution default is False, so if it's False, use config value
                if not async_execution:  # direct param is False (default)
                    self.async_execution = execution.async_exec
            # Resolve quality_check
            # quality_check default is True, so if it's True, use config value
            if hasattr(execution, 'quality_check'):
                if quality_check:  # direct param is True (default)
                    self.quality_check = execution.quality_check
            # Resolve max_retries
            # An omitted budget inherits; explicit values override the config.
            config_retries = (execution.get('max_retries') if isinstance(execution, dict)
                              else getattr(execution, 'max_retries', None))
            if max_retries is None and config_retries is not None:
                self.max_retries = config_retries
            # Resolve rerun
            # rerun default is False, so if it's False, use config value
            if hasattr(execution, 'rerun'):
                if not rerun:  # direct param is False (default)
                    self.rerun = execution.rerun
            # Resolve on_error (config takes precedence for backward compat)
            if hasattr(execution, 'on_error'):
                self.on_error = execution.on_error
            else:
                self.on_error = on_error
        else:
            self.on_error = on_error
        # Workflow-engine routing surfaces (read by WorkflowManager executor).
        # Default to None so the executor's getattr() reads have real attributes.
        self.branch_condition = None
        self.next_steps = None
        # Handle routing parameter - use routing if provided, else fall back to condition
        if routing is not None:
            # TaskRoutingConfig consolidates branch/next_steps for markdown
            # workflows. Unpack it onto the attributes the executor reads
            # instead of clobbering self.condition (which must stay a dict/str).
            if hasattr(routing, 'branches') or hasattr(routing, 'next_steps'):
                self.branch_condition = getattr(routing, 'branches', None)
                self.next_steps = getattr(routing, 'next_steps', None)
            else:
                self.condition = routing
        self.routing = self.condition  # Alias for backward compat
        self.output_config = output_config
        # ============================================================
        # UNIFIED OUTPUT PARAMETER RESOLUTION
        # ============================================================
        # Resolve unified 'output' param (consolidates output_file, output_json, output_pydantic, output_config)
        # Priority: unified 'output' param > individual params (for backward compat)
        if output is not None:
            if isinstance(output, str):
                # String = file path
                self.output_file = output
            elif hasattr(output, 'model_fields') or hasattr(output, '__fields__'):
                # Pydantic model class (v2 or v1)
                if isinstance(output, type):
                    # It's a class, use for output_json
                    self.output_json = output
                else:
                    # It's an instance, use for output_pydantic
                    self.output_pydantic = type(output)
            elif hasattr(output, 'file') or hasattr(output, 'variable'):
                # TaskOutputConfig or similar config object
                if hasattr(output, 'file') and output.file:
                    self.output_file = output.file
                if hasattr(output, 'json_model') and output.json_model:
                    self.output_json = output.json_model
                if hasattr(output, 'pydantic_model') and output.pydantic_model:
                    self.output_pydantic = output.pydantic_model
                if hasattr(output, 'variable') and output.variable:
                    self.output_variable = output.variable
            elif isinstance(output, dict):
                # Dict config
                if 'file' in output:
                    self.output_file = output['file']
                if 'json_model' in output or 'json' in output:
                    self.output_json = output.get('json_model') or output.get('json')
                if 'pydantic_model' in output or 'pydantic' in output:
                    self.output_pydantic = output.get('pydantic_model') or output.get('pydantic')
                if 'variable' in output:
                    self.output_variable = output.get('variable')
        # Store the original output param for reference
        self.output = output
        # ============================================================
        # UNIFIED CONDITION SYNTAX (same as AgentFlow)
        # ============================================================
        self.when = when
        self.then_task = then_task
        self.else_task = else_task
        # Feature configs (from Task)
        self.autonomy = autonomy
        self.knowledge = knowledge
        self.web = web
        self.reflection = reflection
        self.planning = planning
        self.hooks = hooks
        self.caching = caching
        # These are stored but nothing reads them, so say so instead of losing them silently.
        unused = [
            key for key in (
                "autonomy", "knowledge", "web", "reflection", "planning", "hooks", "caching", "output_config")
            if getattr(self, key)
        ]
        if unused:
            import warnings
            agent_level = [key for key in unused if key != "output_config"]
            hints = []
            if agent_level:
                hints.append(f"Set {', '.join(agent_level)} on the task's Agent.")
            if "output_config" in unused:
                hints.append("Use output= instead of output_config=.")
            warnings.warn(
                f"Task '{name or str(description)[:50]}': {', '.join(unused)} has no effect on a Task. "
                + " ".join(hints),
                UserWarning, stacklevel=2,
            )
        # Output variable name - for storing output in workflow variables
        # Only set from param if explicitly provided (unified output may have set it)
        if output_variable is not None:
            self.output_variable = output_variable
        elif not hasattr(self, 'output_variable'):
            self.output_variable = None

        # Set logger level based on config verbose level
        verbose = self.config.get("verbose", 0)
        if verbose >= 5:
            logger.setLevel(10)  # DEBUG
        else:
            logger.setLevel(30)  # WARNING

        # Also set third-party loggers to WARNING
        import logging as _logging
        get_logger('chromadb').setLevel(_logging.WARNING)
        get_logger('openai').setLevel(_logging.WARNING)
        get_logger('httpx').setLevel(_logging.WARNING)
        get_logger('httpcore').setLevel(_logging.WARNING)

        if self.output_json and self.output_pydantic:
            raise ValueError("Only one output type can be defined")

        # Track previous tasks based on next_tasks relationships
        self.previous_tasks = []

        # If task_type="decision" and output_pydantic is not set
        if self.task_type == "decision" and not self.output_pydantic:
            from pydantic import BaseModel
            from typing import Literal

            # Gather condition keys for the "decision" field
            condition_keys = list(self.condition.keys())
            if not condition_keys:
                # Fall back to placeholders if nothing is specified
                condition_keys = ["next_task", "exit"]

            # Create a dynamic literal type from condition keys
            DecisionLiteral = Literal.__getitem__(tuple(condition_keys))

            class DecisionModel(BaseModel):
                response: str
                decision: DecisionLiteral

            self.output_pydantic = DecisionModel

        # If task_type="loop" and output_pydantic is not set
        if self.task_type == "loop" and not self.output_pydantic:
            from pydantic import BaseModel
            from typing import Literal

            # Gather condition keys for the "decision" field
            condition_keys = list(self.condition.keys())
            if not condition_keys:
                # Fall back to placeholders if nothing is specified
                condition_keys = ["next_item", "exit"]

            # Create a dynamic literal type
            LoopLiteral = Literal.__getitem__(tuple(condition_keys))

            class LoopModel(BaseModel):
                response: str
                decision: LoopLiteral
                loop_id: str  # Additional field for loop

            self.output_pydantic = LoopModel

        # Initialize guardrail
        self._setup_guardrail()

    @property
    def depends_on(self):
        """Alias for context - returns the list of dependent tasks."""
        return self.context
    
    @depends_on.setter
    def depends_on(self, value):
        """Alias for context - sets the list of dependent tasks."""
        self.context = value

    def _setup_guardrail(self):
        """Setup the guardrail function based on the provided guardrail parameter."""
        if self.guardrail is None:
            self._guardrail_fn = None
            return
            
        if callable(self.guardrail):
            # Validate function signature
            sig = inspect.signature(self.guardrail)
            positional_args = [
                param for param in sig.parameters.values()
                if param.default is inspect.Parameter.empty
            ]
            if len(positional_args) != 1:
                raise ValueError("Guardrail function must accept exactly one parameter (TaskOutput)")
            
            # Check return annotation if present
            return_annotation = sig.return_annotation
            if return_annotation != inspect.Signature.empty:
                from ..guardrails.guardrail_result import is_verdict_annotation
                if not is_verdict_annotation(return_annotation):
                    raise ValueError(
                        "If return type is annotated, it must be bool, GuardrailResult, GuardrailRetry or Tuple[bool, Any]"
                    )
            
            self._guardrail_fn = self.guardrail
        elif isinstance(self.guardrail, str):
            # Create LLM-based guardrail
            from ..guardrails import LLMGuardrail
            if not self.agent:
                raise ValueError("Agent is required for string-based guardrails")
            # The model, endpoint and key of the agent that wrote the output.
            if callable(getattr(type(self.agent), "_judge_model", None)):
                llm = self.agent._judge_model()
            else:
                llm = getattr(self.agent, "llm_instance", None) or getattr(self.agent, "llm", None)
            self._guardrail_fn = LLMGuardrail(description=self.guardrail, llm=llm)
        else:
            from ..guardrails.chain import chain_guardrail_objects, checks_output
            chain = chain_guardrail_objects(self.guardrail)
            # A task checks its output only: a guardrail without that check would never run.
            if chain is None or not checks_output(chain):
                raise ValueError(
                    "Guardrail must be a callable, a string description, or an object (or a list of "
                    "objects) with a validate_output method")
            self._guardrail_fn = chain

    def set_status(self, new_status: str) -> None:
        """Set task status with transition validation.
        
        Validates the transition is legal. If not, logs a warning but
        still applies the change for backward compatibility.
        
        Args:
            new_status: Target status (string or TaskStatus enum)
        """
        # Normalize to string for comparison
        new_str = str(new_status)
        old_str = str(self.status)
        if not _lifecycle_manager.can_transition(old_str, new_str):
            logger.warning(
                f"Task {self.id}: Invalid status transition '{old_str}' -> '{new_str}'. "
                f"Allowing for backward compatibility."
            )
        # Always set for backward compat
        if new_str in TaskStatus._value2member_map_:
            self.status = TaskStatus(new_str)
        else:
            self.status = new_str

    def __str__(self):
        return f"Task(name='{self.name if self.name else 'None'}', description='{self.description}', agent='{self.agent.name if self.agent else 'None'}', status='{self.status}')"

    @property
    def max_retries(self):
        return getattr(self, "_max_retries", self.__dict__.get("max_retries", 3))

    @max_retries.setter
    def max_retries(self, value):
        self._max_retries = 3 if value is None else value
        self._inherit_team_retries = value is None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the Task to a dictionary.
        
        Returns:
            Dictionary representation of the Task.
        """
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "action": self.action,
            "expected_output": self.expected_output,
            "status": self.status,
            "task_type": self.task_type,
            "tools": self.tools,
            "context": [str(c) if hasattr(c, '__str__') else c for c in self.context] if self.context else [],
            "next_tasks": self.next_tasks,
            "condition": self.condition,
            "routing": self.routing,
            "is_start": self.is_start,
            "max_retries": self.max_retries,
            "async_execution": self.async_execution,
            "output_file": self.output_file,
            "output_variable": self.output_variable,
            "retain_full_context": self.retain_full_context,
            "loop_over": self.loop_over,
            "loop_var": self.loop_var,
            "when": self.when,
            "then_task": self.then_task,
            "else_task": self.else_task,
            "agent_config": self.agent_config,
            "variables": self.variables,
        }

    def initialize_memory(self):
        """Synchronous memory initialization with thread-safe locking"""
        if not self.memory and self.config.get('memory_config'):
            # Thread-safe memory initialization using double-checked locking
            import threading
            if not hasattr(self, '_memory_init_lock'):
                self._memory_init_lock = threading.Lock()
            
            with self._memory_init_lock:
                # Double-check after acquiring lock
                if not self.memory:
                    try:
                        from ..memory.memory import Memory
                        logger.info(f"Task {self.id}: Initializing memory from config: {self.config['memory_config']}")
                        self.memory = Memory(config=self.config['memory_config'])
                        logger.info(f"Task {self.id}: Memory initialized successfully")

                        # Verify database was created (defensive config access)
                        storage_path = (
                            self.config.get('memory_config', {})
                            .get('storage', {})
                            .get('path')
                        )
                        if storage_path:
                            if os.path.exists(storage_path):
                                logger.info(f"Task {self.id}: Memory database exists after initialization")
                            else:
                                logger.error(f"Task {self.id}: Failed to create memory database!")
                    except Exception as e:
                        logger.error(f"Task {self.id}: Failed to initialize memory: {e}")
                        logger.exception(e)
                        return None
            return self.memory
        return None
        
    async def initialize_memory_async(self):
        """Async-safe memory initialization with asyncio coordination"""
        if not self.memory and self.config.get('memory_config'):
            import asyncio
            # Initialize async lock once in __init__ if needed
            if not hasattr(self, '_memory_init_lock_async'):
                self._memory_init_lock_async = asyncio.Lock()
            
            async with self._memory_init_lock_async:
                # Double-check after acquiring lock
                if not self.memory:
                    try:
                        # Use asyncio.to_thread to avoid blocking the event loop
                        def create_memory():
                            from ..memory.memory import Memory
                            return Memory(config=self.config['memory_config'])
                        
                        logger.info(f"Task {self.id}: Initializing memory from config: {self.config['memory_config']}")
                        self.memory = await asyncio.to_thread(create_memory)
                        logger.info(f"Task {self.id}: Memory initialized successfully")

                        # Verify database was created (defensive config access)
                        storage_path = (
                            self.config.get('memory_config', {})
                            .get('storage', {})
                            .get('path')
                        )
                        if storage_path:
                            if os.path.exists(storage_path):
                                logger.info(f"Task {self.id}: Memory database exists after initialization")
                            else:
                                logger.error(f"Task {self.id}: Failed to create memory database!")
                    except Exception as e:
                        logger.error(f"Task {self.id}: Failed to initialize memory: {e}")
                        logger.exception(e)
                        return None
            return self.memory
        return None
    
    def _verify_memory_ready(self) -> bool:
        """Verify that memory is properly initialized and ready for operations."""
        if not self.memory:
            return False
        
        # Check if memory has required adapters available
        try:
            # Check if memory adapter is available for basic operations
            has_adapter = hasattr(self.memory, 'memory_adapter') and self.memory.memory_adapter is not None
            # Also check for SQLite fallback
            has_sqlite = hasattr(self.memory, '_sqlite_adapter') and self.memory._sqlite_adapter is not None
            
            if not (has_adapter or has_sqlite):
                logger.warning(f"Task {self.id}: Memory initialized but no adapter available — check memory configuration")
            
            return has_adapter or has_sqlite
        except Exception as e:
            # Surface configuration errors instead of hiding them
            logger.error(f"Task {self.id}: Memory readiness check failed: {e}")
            return False

    def store_in_memory(self, content: str, agent_name: str = None, task_id: str = None):
        """Store content in memory with metadata"""
        if self.memory:
            try:
                logger.info(f"Task {self.id}: Storing content in memory...")
                self.memory.store_long_term(
                    text=content,
                    metadata={
                        "agent_name": agent_name or "Agent",
                        "task_id": task_id or self.id,
                        "timestamp": time.time()
                    }
                )
                logger.info(f"Task {self.id}: Content stored in memory")
            except Exception as e:
                error_msg = f"store_in_memory: {e}"
                self.non_fatal_errors.append(error_msg)
                logger.error(f"Task {self.id}: Failed to store content in memory: {e}")
                logger.exception(e)
                if self.fail_on_memory_error:
                    raise

    async def execute_callback(self, task_output: TaskOutput) -> None:
        """Execute callback and store quality metrics if enabled"""
        logger.info(f"Task {self.id}: execute_callback called")
        logger.info(f"Quality check enabled: {self.quality_check}")

        # Note: Guardrail validation has been moved to the execution path in agents.py
        # to ensure proper retry behavior. This callback now only handles memory/user callbacks.

        # Initialize memory if not already initialized
        if not self.memory:
            self.memory = await self.initialize_memory_async()

        logger.info(f"Memory object exists: {self.memory is not None}")
        # An answer that a guardrail emptied has nothing to store or to score.
        if task_output.raw and self.memory:
            logger.info(f"Memory config: {getattr(self.memory, 'cfg', None)}")
            # Store task output in memory
            try:
                logger.info(f"Task {self.id}: Storing task output in memory...")
                # store_in_memory -> Memory.store_long_term is synchronous
                # (embedding-API call + DB write). Offload to a thread so it
                # never blocks the event loop for tasks batched into the same
                # asyncio.gather(...) parallel fan-out.
                await asyncio.to_thread(
                    self.store_in_memory,
                    task_output.raw,
                    (self.agent.name if self.agent else None) or task_output.agent,
                    self.id
                )
                logger.info(f"Task {self.id}: Task output stored in memory")
            except Exception as e:
                logger.error(f"Task {self.id}: Failed to store task output in memory: {e}")
                logger.exception(e)
                # store_in_memory already appended to non_fatal_errors; respect policy
                if self.fail_on_memory_error:
                    raise

        logger.info(f"Task output: {task_output.raw[:100]}...")

        if task_output.raw and self.quality_check and self.memory and self._verify_memory_ready():
            try:
                logger.info(f"Task {self.id}: Starting memory operations")
                logger.info(f"Task {self.id}: Calculating quality metrics for output: {task_output.raw[:100]}...")

                # Get quality metrics from LLM
                # Determine which LLM model to use based on agent configuration
                llm_model = None
                if self.agent:
                    if getattr(self.agent, '_using_custom_llm', False) and hasattr(self.agent, 'llm_instance'):
                        # For custom LLM instances (like Ollama)
                        # Extract the model name from the LLM instance
                        if hasattr(self.agent.llm_instance, 'model'):
                            llm_model = self.agent.llm_instance.model
                        else:
                            llm_model = default_auxiliary_model()
                    elif hasattr(self.agent, 'llm') and self.agent.llm:
                        # For standard model strings
                        llm_model = self.agent.llm

                from ..memory.memory import Memory

                calculate_quality = self.memory.calculate_quality_metrics
                # The built-in evaluator makes a synchronous LLM request and
                # does not access a memory adapter. Keep custom evaluators and
                # adapter operations on the caller's thread.
                if (
                    type(self.memory) is Memory
                    and getattr(calculate_quality, "__func__", None) is Memory.calculate_quality_metrics
                ):
                    metrics = await asyncio.to_thread(
                        calculate_quality, task_output.raw, self.expected_output, llm=llm_model
                    )
                else:
                    metrics = calculate_quality(task_output.raw, self.expected_output, llm=llm_model)
                logger.info(f"Task {self.id}: Quality metrics calculated: {metrics}")

                quality_score = metrics.get("accuracy", 0.0)
                logger.info(f"Task {self.id}: Quality score: {quality_score}")

                # Store in both short and long-term memory with higher threshold
                logger.info(f"Task {self.id}: Finalizing task output in memory...")
                self.memory.finalize_task_output(
                    content=task_output.raw,
                    agent_name=self.agent.name if self.agent else "Agent",
                    quality_score=quality_score,
                    threshold=0.7,  # Only high quality outputs in long-term memory
                    metrics=metrics,
                    task_id=self.id
                )
                logger.info(f"Task {self.id}: Finalized task output in memory")

                # Store quality metrics separately
                logger.info(f"Task {self.id}: Storing quality metrics...")
                self.memory.store_quality(
                    text=task_output.raw,
                    quality_score=quality_score,
                    task_id=self.id,
                    metrics=metrics
                )

                # Build context for next tasks
                if self.next_tasks:
                    logger.info(f"Task {self.id}: Building context for next tasks...")
                    # Use cache-optimized context if available for better prompt caching
                    if hasattr(self.memory, 'build_cache_optimized_context'):
                        try:
                            cache_result = self.memory.build_cache_optimized_context(
                                task_descr=task_output.raw,
                                max_items=5,
                                include_cache_boundary=False  # Don't include boundary for task context
                            )
                            context = cache_result.get('stable_prefix', '')
                        except Exception as e:
                            # Fall back to standard context building
                            logger.debug(f"Cache-optimized context failed for task '{self.id}', falling back to standard: {e}")
                            context = self.memory.build_context_for_task(
                                task_descr=task_output.raw,
                                max_items=5
                            )
                    else:
                        context = self.memory.build_context_for_task(
                            task_descr=task_output.raw,
                            max_items=5
                        )
                    logger.info(f"Task {self.id}: Built context for next tasks: {len(context)} items")

                logger.info(f"Task {self.id}: Memory operations complete")
            except Exception as e:
                error_msg = f"memory operations: {e}"
                self.non_fatal_errors.append(error_msg)
                logger.error(f"Task {self.id}: Failed to process memory operations: {e}")
                logger.exception(e)  # Print full stack trace
                # Continue execution even if memory operations fail
        elif task_output.raw and self.quality_check and self.config.get('memory_config'):
            # Only log as error if quality_check was enabled AND memory was explicitly requested via config
            logger.warning(f"Task {self.id}: Memory requested for quality checks but not available, skipping memory operations")
            self.non_fatal_errors.append("memory requested for quality checks but not available")

        # Execute original callback with metadata support
        if self.callback:
            try:
                await self._execute_callback_with_metadata(task_output)
            except Exception as e:
                error_msg = f"callback: {e}"
                self.non_fatal_errors.append(error_msg)
                logger.error(f"Task {self.id}: Failed to execute callback: {e}")
                logger.exception(e)
                # Attach error to output for workflow orchestrator visibility
                task_output.callback_error = str(e)
                if self.fail_on_callback_error:
                    # Attach errors before re-raising
                    if self.non_fatal_errors:
                        task_output.non_fatal_errors = list(self.non_fatal_errors)
                    raise
        # Attach non_fatal_errors to output if not already attached
        # (TaskOutput.non_fatal_errors is a Pydantic field that defaults to None,
        #  so check the value, not field existence)
        if self.non_fatal_errors and getattr(task_output, 'non_fatal_errors', None) is None:
            task_output.non_fatal_errors = list(self.non_fatal_errors)

        task_prompt = f"""
You need to do the following task: {self.description}.
Expected Output: {self.expected_output}.
"""
        if self.context:
            context_results = []  # Use list to avoid duplicates
            for context_item in self.context:
                if isinstance(context_item, str):
                    context_results.append(f"Input Content:\n{context_item}")
                elif isinstance(context_item, list):
                    context_results.append(f"Input Content: {' '.join(str(x) for x in context_item)}")
                elif hasattr(context_item, 'result'):  # Task object
                    if context_item.result:
                        task_name = context_item.name if context_item.name else context_item.description
                        # Log detailed result for debugging
                        logger.debug(f"Previous task '{task_name}' result: {context_item.result.raw}")
                        # Include actual result content without verbose labels (essential for task chaining)
                        context_results.append(context_item.result.raw)
                    else:
                        # Task has no result yet, don't include verbose status message
                        pass

            # Join unique context results
            unique_contexts = list(dict.fromkeys(context_results))  # Remove duplicates
            task_prompt += f"""
Context:

{'  '.join(unique_contexts)}
"""

    def execute_callback_sync(self, task_output: TaskOutput) -> None:
        """
        Synchronous wrapper that properly awaits execute_callback instead of
        using fire-and-forget create_task() to prevent lost exceptions.
        """
        from ..utils.async_bridge import run_coroutine_from_any_context
        # Always use the async bridge for proper exception propagation
        run_coroutine_from_any_context(self.execute_callback(task_output))

    def _process_guardrail(self, task_output: TaskOutput):
        """Process the guardrail validation for a task output.
        
        Args:
            task_output: The task output to validate
            
        Returns:
            GuardrailResult: The result of the guardrail validation
        """
        from ..guardrails import GuardrailResult, GuardrailRetry

        if not self._guardrail_fn:
            return GuardrailResult(success=True, result=task_output)

        try:
            # Call the guardrail function, awaiting it if the caller supplied an
            # async def. Calling a coroutine function synchronously would only
            # build a coroutine object (never running its body), which then
            # crashes GuardrailResult.from_tuple and is misreported as a
            # validation failure. This mirrors how Task.callback already detects
            # and awaits coroutine callbacks.
            from ..llm._model_middleware import count_helpers
            with count_helpers(getattr(self.agent, "_count_helper_reply", None)):
                if asyncio.iscoroutinefunction(self._guardrail_fn):
                    result = self._run_async_guardrail(task_output)
                else:
                    result = self._guardrail_fn(task_output)

            # Check if result is already a GuardrailResult
            if isinstance(result, GuardrailResult):
                return result

            # Otherwise, convert the tuple result to a GuardrailResult
            return GuardrailResult.from_tuple(result)

        except GuardrailRetry as e:
            # Deliberate rejection carrying a message for the model: keep the
            # author's wording so the retry prompt reads as an instruction, not
            # as an internal error report.
            logger.warning(f"Task {self.id}: Guardrail asked for a retry: {e.feedback}")
            return GuardrailResult(success=False, result=None, error=e.feedback)

        except Exception as e:
            logger.error(f"Task {self.id}: Error in guardrail validation: {e}")
            # On error, return failure
            return GuardrailResult(
                success=False,
                result=None,
                error=f"Guardrail validation error: {str(e)}"
            )

    def _run_async_guardrail(self, task_output):
        """Run an async def guardrail from the synchronous guardrail path.

        The async orchestration path already offloads _process_guardrail to a
        worker thread (no running loop there), so asyncio.run is safe. If called
        while a loop is running in this thread, surface a clear error instead of
        the misattributed 'coroutine was never awaited' failure.
        """
        from ..utils.async_bridge import run_coroutine_from_any_context
        return run_coroutine_from_any_context(self._guardrail_fn(task_output))

    async def _execute_callback_with_metadata(self, task_output):
        """Execute callback with metadata support while maintaining backward compatibility.
        
        This method automatically detects the callback signature:
        - Single parameter callbacks receive only TaskOutput (backward compatible)
        - Two parameter callbacks receive TaskOutput and metadata dict (enhanced)
        
        Args:
            task_output: The TaskOutput object to pass to the callback
        """
        if not self.callback:
            return

        # Guard only the signature inspection: a TypeError raised inside the
        # callback itself must propagate, not trigger a second call.
        try:
            signature = inspect.signature(self.callback)
            param_count = len(signature.parameters)
        except (TypeError, ValueError) as e:
            logger.warning(f"Task {self.id}: Callback signature inspection failed, falling back to single parameter: {e}")
            param_count = 1

        if param_count >= 2:
            # Enhanced: two parameter callback with metadata
            metadata = {
                'task_id': self.id,
                'task_name': self.name,
                'agent_name': self.agent.name if self.agent else None,
                'task_type': self.task_type,
                'task_status': self.status,
                'task_description': self.description,
                'expected_output': self.expected_output,
                'input_file': getattr(self, 'input_file', None),
                'loop_state': self.loop_state,
                'retry_count': getattr(self, 'retry_count', 0),
                'async_execution': self.async_execution
            }
            try:
                signature.bind(task_output, metadata)
            except TypeError:
                # Optional keyword-only arguments and **kwargs do not accept
                # a second positional argument. Preserve the one-argument call.
                result = self.callback(task_output)
            else:
                result = self.callback(task_output, metadata)
        elif param_count == 1:
            # Backward compatible: single parameter callback
            result = self.callback(task_output)
        else:
            # No parameter callback - unusual but handle gracefully
            result = self.callback()
        if inspect.isawaitable(result):
            await result

    def evaluate_when(self, context: Dict[str, Any]) -> bool:
        """
        Evaluate the 'when' condition against the given context.
        
        Uses the shared evaluate_condition function from the conditions module
        for DRY compliance with AgentFlow condition evaluation.
        
        Args:
            context: Dictionary containing variables for evaluation.
                     May include workflow variables, previous outputs, etc.
            
        Returns:
            True if condition is met or no condition is set.
            False if condition is not met.
        """
        if self.when is None:
            return True
        
        from ..conditions.evaluator import evaluate_condition
        return evaluate_condition(
            self.when,
            context,
            previous_output=context.get('previous_output')
        )
    
    def get_next_task(self, context: Dict[str, Any]) -> Optional[str]:
        """
        Get the next task name based on the 'when' condition evaluation.
        
        This provides a simple routing mechanism for Task objects,
        similar to AgentFlow's when() function.
        
        Args:
            context: Dictionary containing variables for evaluation.
            
        Returns:
            then_task if condition is True, else_task if False.
            None if no routing is configured.
        """
        if self.when is None and self.then_task is None and self.else_task is None:
            return None
        
        if self.evaluate_when(context):
            return self.then_task
        else:
            return self.else_task
