"""
Router Agent that can use different LLM models based on task requirements.

This module extends the base Agent class to support multiple models and intelligent
model selection based on task characteristics.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from praisonaiagents._logging import get_logger
from typing import Dict, List, Optional, Any, Union
from .agent import Agent
from ..llm.model_providers import DEFAULT_MODEL
from ..llm.model_router import ModelRouter
from ..llm import LLM
from ..trace.protocol import get_default_emitter

logger = get_logger(__name__)

# Per-turn model routing override, keyed by id(router_agent), so concurrent
# turns (sync or async) on a shared RouterAgent never leak their selected model
# into each other or mutate the shared base agent state.
_TURN_MODEL_STATE: ContextVar[Optional[Dict[int, Dict[str, Any]]]] = ContextVar(
    "praisonai_router_turn_model_state", default=None
)

class RouterAgent(Agent):
    """
    An enhanced agent that can dynamically select and use different LLM models
    based on task requirements, optimizing for cost and performance.
    """
    
    def __init__(
        self,
        models: Optional[Union[List[str], Dict[str, Any]]] = None,
        model_router: Optional[ModelRouter] = None,
        routing_strategy: str = "auto",  # "auto", "manual", "cost-optimized", "performance-optimized"
        primary_model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize a RouterAgent.
        
        Args:
            models: List of model names or dict mapping model names to configurations
            model_router: Custom ModelRouter instance for model selection
            routing_strategy: Strategy for model selection
            primary_model: Primary model to use (overrides routing for simple tasks)
            fallback_model: Fallback model if selected model fails
            **kwargs: Additional arguments passed to parent Agent class
        """
        # Initialize backing fields for turn-scoped properties before super().__init__
        self._base_llm: Any = None
        self._base_using_custom_llm: bool = False
        self._base_unified_dispatcher: Any = None

        # Initialize model router
        self.model_router = model_router or ModelRouter()
        self.routing_strategy = routing_strategy

        # Process models configuration
        self.available_models = self._process_models_config(models)

        # Set primary model for parent class initialization
        if primary_model:
            kwargs['llm'] = primary_model
        elif self.available_models:
            # Use the most cost-effective model as default
            cheapest_model = min(
                self.available_models.keys(),
                key=lambda m: self.model_router.get_model_info(m).cost_per_1k_tokens
                if self.model_router.get_model_info(m) else float('inf')
            )
            kwargs['llm'] = cheapest_model

        if fallback_model:
            self.fallback_model = fallback_model
        elif models and self.available_models:
            self.fallback_model = kwargs.get('llm') or next(iter(self.available_models))
        else:
            self.fallback_model = os.getenv('OPENAI_MODEL_NAME', DEFAULT_MODEL)

        # Store the original llm parameter for later use
        self._llm_config = kwargs.get('llm')

        # Store api_key and base_url for lazy custom-LLM initialization
        self._base_url = kwargs.get('base_url')
        self._api_key = kwargs.get('api_key')

        # Initialize parent Agent class
        super().__init__(**kwargs)

        # Track usage statistics
        self.model_usage_stats = {
            model: {'calls': 0, 'tokens': 0, 'cost': 0.0}
            for model in self.available_models
        }
        if self.fallback_model:
            self.model_usage_stats.setdefault(
                self.fallback_model, {'calls': 0, 'tokens': 0, 'cost': 0.0}
            )

        # Lazily populated cache for models requiring the custom LLM backend
        self._llm_instances: Dict[str, LLM] = {}

    def _active_turn_state(self) -> Optional[Dict[str, Any]]:
        mapping = _TURN_MODEL_STATE.get()
        if mapping is None:
            return None
        return mapping.get(id(self))

    @property
    def llm(self):
        state = self._active_turn_state()
        if state is not None:
            return state["model"]
        return self._base_llm

    @llm.setter
    def llm(self, value):
        state = self._active_turn_state()
        if state is not None:
            state["model"] = value
        else:
            self._base_llm = value

    @property
    def _using_custom_llm(self):
        state = self._active_turn_state()
        if state is not None:
            return state["using_custom_llm"]
        return self._base_using_custom_llm

    @_using_custom_llm.setter
    def _using_custom_llm(self, value):
        state = self._active_turn_state()
        if state is not None:
            state["using_custom_llm"] = value
        else:
            self._base_using_custom_llm = value

    @property
    def llm_instance(self):
        state = self._active_turn_state()
        if state is not None and state["llm_instance"] is not None:
            return state["llm_instance"]
        return super().llm_instance

    @llm_instance.setter
    def llm_instance(self, value):
        state = self._active_turn_state()
        if state is not None:
            state["llm_instance"] = value
        else:
            Agent.llm_instance.fset(self, value)

    @property
    def _unified_dispatcher(self):
        state = self._active_turn_state()
        if state is not None:
            return state["dispatcher"]
        return self._base_unified_dispatcher

    @_unified_dispatcher.setter
    def _unified_dispatcher(self, value):
        state = self._active_turn_state()
        if state is not None:
            state["dispatcher"] = value
        else:
            self._base_unified_dispatcher = value
    
    def _process_models_config(self, models: Optional[Union[List[str], Dict[str, Any]]]) -> Dict[str, Any]:
        """Process the models configuration into a standardized format."""
        if not models:
            # Use default models from router
            return {m.name: {} for m in self.model_router.models}
        
        if isinstance(models, list):
            # Simple list of model names
            return {model: {} for model in models}
        
        # Already a dict with model configurations
        return models
    
    def _get_or_create_llm_instance(self, model_name: str) -> Optional[LLM]:
        """Lazily create and cache an LLM instance for a model needing the custom backend."""
        if model_name in self._llm_instances:
            return self._llm_instances[model_name]
        config = self.available_models.get(model_name) or {}
        llm_config = {
            'model': model_name,
            'base_url': config.get('base_url', self._base_url),
            'api_key': config.get('api_key', self._api_key),
            'verbose': self.verbose,
            'markdown': self.markdown,
            'stream': self.stream,
        }
        llm_config.update(config)
        instance = LLM(**llm_config)
        self._llm_instances[model_name] = instance
        return instance

    def _build_turn_model_state(self, model_name: str) -> Dict[str, Any]:
        """Build isolated per-turn model/backend state for ``model_name``."""
        config = self.available_models.get(model_name) or {}
        if model_name in self._llm_instances:
            return {
                "model": model_name,
                "using_custom_llm": True,
                "llm_instance": self._llm_instances[model_name],
                "dispatcher": None,
            }
        needs_custom = (
            (isinstance(model_name, str) and "/" in model_name)
            or bool(config)
            or self._base_using_custom_llm
        )
        if needs_custom:
            try:
                instance = self._get_or_create_llm_instance(model_name)
                return {
                    "model": model_name,
                    "using_custom_llm": True,
                    "llm_instance": instance,
                    "dispatcher": None,
                }
            except Exception as e:
                logger.warning(f"Failed to initialize custom LLM for model {model_name}: {e}")
        return {
            "model": model_name,
            "using_custom_llm": False,
            "llm_instance": None,
            "dispatcher": None,
        }

    @contextmanager
    def _turn_model(self, model_name: str):
        """Scope model selection to the current turn without mutating shared agent state."""
        prev = _TURN_MODEL_STATE.get()
        state = self._build_turn_model_state(model_name)
        updated = {**(prev or {}), id(self): state}
        token = _TURN_MODEL_STATE.set(updated)
        try:
            yield state
        finally:
            _TURN_MODEL_STATE.reset(token)

    def _select_model_for_task(
        self,
        task_description: str,
        tools: Optional[List[Any]] = None,
        context_size: Optional[int] = None
    ) -> str:
        """
        Select the most appropriate model for a given task.
        
        Args:
            task_description: Description of the task
            tools: Tools required for the task
            context_size: Estimated context size
            
        Returns:
            Selected model name
        """
        if self.routing_strategy == "manual":
            # Use the configured primary model
            llm_model = self._base_llm
            if hasattr(llm_model, 'model'):
                return llm_model.model
            elif isinstance(llm_model, str) and llm_model:
                return llm_model
            return self.fallback_model

        # Determine required capabilities
        required_capabilities = []
        if tools:
            required_capabilities.append("function-calling")

        # Determine budget consciousness based on strategy
        budget_conscious = self.routing_strategy in ["auto", "cost-optimized"]

        # Get tool names for analysis
        tool_names = []
        if tools:
            tool_names = [t.__name__ if hasattr(t, '__name__') else str(t) for t in tools]

        allowed_models = list(self.available_models.keys()) if self.available_models else None

        # Use router to select model within the configured models
        selected_model = self.model_router.select_model(
            task_description=task_description,
            required_capabilities=required_capabilities,
            tools_required=tool_names,
            context_size=context_size,
            budget_conscious=budget_conscious,
            allowed_models=allowed_models,
        )

        if self.available_models and selected_model not in self.available_models:
            logger.warning(f"Selected model {selected_model} not available, using fallback")
            return self.fallback_model

        return selected_model

    def _route(self, prompt: Any, tools: Optional[List[Any]] = None) -> str:
        """Resolve the routed model for a prompt before dispatching the turn."""
        from ..context.tokens import estimate_tokens_heuristic

        text = prompt if isinstance(prompt, str) else str(prompt)
        effective_tools = self.tools if tools is None else tools
        selected_model = self._select_model_for_task(
            task_description=text,
            tools=effective_tools,
            context_size=estimate_tokens_heuristic(text),
        )
        logger.info(f"RouterAgent '{self.name}' selected model: {selected_model} for task")
        return selected_model

    def _record_usage(self, model_name: str, before_cost: float, before_tokens: int) -> None:
        """Record per-model call/token/cost usage from the agent's own accounting."""
        after_cost, after_tokens = self._run_spend()
        delta_tokens = max(0, after_tokens - before_tokens)
        delta_cost = max(0.0, after_cost - before_cost)

        stats = self.model_usage_stats.setdefault(
            model_name, {'calls': 0, 'tokens': 0, 'cost': 0.0}
        )
        stats['calls'] += 1
        stats['tokens'] += delta_tokens
        if delta_cost > 0:
            stats['cost'] += delta_cost
        elif delta_tokens > 0 and self.model_router.get_model_info(model_name):
            stats['cost'] += self.model_router.estimate_cost(model_name, delta_tokens)

        try:
            trace_emitter = get_default_emitter()
            trace_emitter.output(
                content="RouterAgent routing decision completed",
                agent_name=self.name,
                metadata={
                    'selected_model': model_name,
                    'routing_strategy': self.routing_strategy,
                    'tokens_used': delta_tokens,
                    'estimated_cost': stats['cost'],
                    'total_calls': stats['calls'],
                },
            )
        except Exception as trace_error:
            logger.debug(f"Failed to emit trace event: {trace_error}")

    def chat(self, prompt: str, *args, **kwargs):
        """Route to the best configured model for this turn, then run Agent.chat()."""
        selected_model = self._route(prompt, kwargs.get("tools"))
        before_cost, before_tokens = self._run_spend()
        with self._turn_model(selected_model):
            result = super().chat(prompt, *args, **kwargs)
        self._record_usage(selected_model, before_cost, before_tokens)
        return result

    async def achat(self, prompt: str, *args, **kwargs):
        """Async variant of routed chat() with turn-scoped model isolation."""
        selected_model = self._route(prompt, kwargs.get("tools"))
        before_cost, before_tokens = self._run_spend()
        with self._turn_model(selected_model):
            result = await super().achat(prompt, *args, **kwargs)
        self._record_usage(selected_model, before_cost, before_tokens)
        return result

    def execute(
        self,
        task_description: str,
        context: Optional[str] = None,
        tools: Optional[List[Any]] = None,
        **kwargs
    ) -> str:
        """
        Execute a task with automatic model selection via chat().
        
        Args:
            task_description: Description of the task to execute
            context: Optional context for the task
            tools: Optional tools to use
            **kwargs: Additional arguments
            
        Returns:
            Task execution result
        """
        prompt = f"{context}\n\n{task_description}" if context else task_description
        return self.chat(prompt, tools=tools, **kwargs)
    
    def get_usage_report(self) -> Dict[str, Any]:
        """
        Get a report of model usage statistics.
        
        Returns:
            Dictionary containing usage statistics and cost estimates
        """
        total_cost = 0.0
        report = {
            'agent_name': self.name,
            'routing_strategy': self.routing_strategy,
            'model_usage': {}
        }
        
        for model, stats in self.model_usage_stats.items():
            model_info = self.model_router.get_model_info(model)
            if model_info and stats['tokens'] > 0:
                cost = self.model_router.estimate_cost(model, stats['tokens'])
                stats['cost'] = cost
                total_cost += cost
            
            report['model_usage'][model] = stats
        
        report['total_cost_estimate'] = total_cost
        report['total_calls'] = sum(s['calls'] for s in self.model_usage_stats.values())
        
        return report
    
    def _build_system_prompt(self, tools=None, **kwargs) -> str:
        """Build system prompt (inherited from parent but can be customized)."""
        base_prompt = super()._build_system_prompt(tools=tools, **kwargs)
        
        # Add multi-model context if needed
        if self.routing_strategy == "auto":
            base_prompt += "\n\nNote: You are part of a multi-model system. Focus on your specific task."
        
        return base_prompt