"""
Router Agent that can use different LLM models based on task requirements.

This module extends the base Agent class to support multiple models and intelligent
model selection based on task characteristics.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from praisonaiagents._logging import get_logger
from typing import Dict, List, Optional, Any, Union
from .agent import Agent
from .turn_lock import serial_aturn, serial_turn
from ..llm.model_providers import DEFAULT_MODEL, resolve_provider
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
        self._default_pool = not models
        self._primary_model = primary_model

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

        # Wire configured fallback_model into Agent's fallback_models chain
        if self.fallback_model and self.fallback_model not in self.fallback_models:
            self.fallback_models.append(self.fallback_model)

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
            if value != state["model"]:
                if isinstance(value, str) and self._needs_custom_llm(value):
                    state["model"] = value
                    state["using_custom_llm"] = True
                    state["llm_instance"] = self._get_or_create_llm_instance(value)
                    state["dispatcher"] = None
                else:
                    state["model"] = value
                    state["using_custom_llm"] = False
                    state["llm_instance"] = None
                    state["dispatcher"] = None
            else:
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
    
    def _model_provider(self, model_name: Any) -> Optional[str]:
        """Resolve the canonical provider id for ``model_name``."""
        if not isinstance(model_name, str) or not model_name:
            return None
        provider = resolve_provider(model_name)
        if provider:
            return provider.lower()
        info = self.model_router.get_model_info(model_name)
        if info and info.provider:
            return info.provider.lower()
        return None

    def _is_same_provider(self, primary: Any, model_name: Any) -> bool:
        """Return True if ``model_name`` targets the same provider as ``primary``."""
        if primary == model_name:
            return True
        p_primary = self._model_provider(primary)
        p_model = self._model_provider(model_name)
        if p_primary is None and p_model is None:
            return True
        return p_primary is not None and p_primary == p_model

    def _needs_custom_llm(self, model_name: Any) -> bool:
        """Return True when ``model_name`` must dispatch through the custom LLM backend."""
        if not isinstance(model_name, str):
            return True
        if model_name in self._llm_instances:
            return True
        config = self.available_models.get(model_name) or {}
        if "/" in model_name or bool(config):
            return True
        provider = self._model_provider(model_name)
        if provider is not None and provider != "openai":
            return True
        return bool(self._base_using_custom_llm and self._is_same_provider(self._base_llm, model_name))

    def _get_or_create_llm_instance(self, model_name: str) -> LLM:
        """Lazily create and cache an LLM instance for a model needing the custom backend."""
        if model_name in self._llm_instances:
            return self._llm_instances[model_name]
        config = self.available_models.get(model_name) or {}
        base_params = dict(getattr(self, '_llm_init_params', None) or {})
        primary = base_params.get('model') or self._base_llm
        primary_endpoint = base_params.get("base_url") or self._base_url
        inherits_provider_settings = (
            self._is_same_provider(primary, model_name)
            and config.get("base_url", primary_endpoint) == primary_endpoint
        )
        if not inherits_provider_settings:
            for key in ('base_url', 'api_key', 'auth'):
                base_params.pop(key, None)

        llm_config: Dict[str, Any] = {
            'verbose': self.verbose,
            'markdown': self.markdown,
            'stream': self.stream,
        }
        llm_config.update(base_params)
        # An explicit router endpoint is shared across its configured models.
        # Inherited authentication stays with its provider and endpoint.
        uses_shared_endpoint = (
            self._base_url is not None and config.get("base_url", self._base_url) == self._base_url
        )
        if inherits_provider_settings or uses_shared_endpoint:
            if self._base_url is not None and 'base_url' not in llm_config:
                llm_config['base_url'] = self._base_url
            if self._api_key is not None and 'api_key' not in llm_config:
                llm_config['api_key'] = self._api_key
        llm_config.update(config)
        llm_config['model'] = model_name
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
                "effective_model": model_name,
            }
        if model_name == self._base_llm and self._base_using_custom_llm and not config:
            return {
                "model": model_name,
                "using_custom_llm": True,
                "llm_instance": super().llm_instance,
                "dispatcher": None,
                "effective_model": model_name,
            }
        if self._needs_custom_llm(model_name):
            instance = self._get_or_create_llm_instance(model_name)
            return {
                "model": model_name,
                "using_custom_llm": True,
                "llm_instance": instance,
                "dispatcher": None,
                "effective_model": model_name,
            }
        return {
            "model": model_name,
            "using_custom_llm": False,
            "llm_instance": None,
            "dispatcher": None,
            "effective_model": model_name,
        }

    def _get_next_fallback_model(self, fallback_index):
        """Return the indexed fallback, excluding the original model for the turn."""
        state = self._active_turn_state()
        original_model = state["original_model"] if state is not None else self.llm
        candidates = [m for m in (getattr(self, 'fallback_models', None) or []) if m != original_model]
        if fallback_index >= len(candidates):
            return None
        return candidates[fallback_index]

    def _fallback_llm_for(self, model):
        """Build or reuse a routed LLM instance for a fallback model."""
        if not isinstance(model, str):
            return model
        return self._get_or_create_llm_instance(model)

    def _build_fallback_dispatcher(self, model):
        """Build a throwaway fallback dispatcher honoring non-OpenAI provider backends."""
        from ..llm import create_llm_dispatcher
        if isinstance(model, str) and self._needs_custom_llm(model):
            return create_llm_dispatcher(llm_instance=self._get_or_create_llm_instance(model))
        return super()._build_fallback_dispatcher(model)

    def _emit_model_fallback(self, from_model, to_model, *args, **kwargs):
        state = self._active_turn_state()
        if state is not None and isinstance(to_model, str):
            state["effective_model"] = to_model
        return super()._emit_model_fallback(from_model, to_model, *args, **kwargs)

    async def _aemit_model_fallback(self, from_model, to_model, *args, **kwargs):
        state = self._active_turn_state()
        if state is not None and isinstance(to_model, str):
            state["effective_model"] = to_model
        return await super()._aemit_model_fallback(from_model, to_model, *args, **kwargs)

    @contextmanager
    def _turn_model(self, model_name: str):
        """Scope model selection to the current turn without mutating shared agent state."""
        prev = _TURN_MODEL_STATE.get()
        state = self._build_turn_model_state(model_name)
        state.update(original_model=model_name, usage_by_model={})
        updated = {**(prev or {}), id(self): state}
        token = _TURN_MODEL_STATE.set(updated)
        try:
            yield state
        finally:
            _TURN_MODEL_STATE.reset(token)
            self._record_usage(state)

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

        selection = {
            "required_capabilities": required_capabilities,
            "tools_required": tool_names,
            "context_size": context_size,
            "budget_conscious": budget_conscious,
        }
        select_model = self.model_router.select_model
        if getattr(select_model, "__func__", None) is ModelRouter.select_model:
            # Limit the built-in policy to declared profiles. Injected selectors
            # own their policy and keep the established select_model signature.
            configured_models = list(self.available_models)
            if len(configured_models) == 1 and self.model_router.cost_threshold is None:
                model = configured_models[0]
                if self.model_router.get_model_info(model) is None:
                    # A single explicit model needs no profile to rank it.
                    return model
            selected_model = self.model_router._select_model(
                task_description, allowed_models=configured_models, **selection
            )
            primary = (self._primary_model or "").removeprefix("openai/")
            if self._default_pool and selected_model != primary:
                selected_model = self.model_router._automatic_choice(selected_model)
        else:
            selected_model = select_model(task_description=task_description, **selection)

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

    def _record_model_llm_usage(self, prompt_tokens, completion_tokens, cost_usd, *, model=None):
        state = self._active_turn_state()
        if state is not None:
            model_name = model or self.llm
            usage = state["usage_by_model"].setdefault(
                model_name, {"calls": 0, "tokens": 0, "cost": 0.0, "unpriced_tokens": 0}
            )
            tokens = prompt_tokens + completion_tokens
            usage["calls"] += 1
            usage["tokens"] += tokens
            usage["cost"] += cost_usd
            if not cost_usd:
                usage["unpriced_tokens"] += tokens
        super()._record_model_llm_usage(prompt_tokens, completion_tokens, cost_usd, model=model)

    def _record_usage(self, turn_state: Dict[str, Any]) -> None:
        """Publish the usage that each model recorded in this turn."""
        usage_by_model = turn_state["usage_by_model"]
        if not usage_by_model:
            return

        for name, usage in usage_by_model.items():
            if usage["unpriced_tokens"]:
                try:
                    if self.model_router.get_model_info(name):
                        usage["cost"] += self.model_router.estimate_cost(name, usage["unpriced_tokens"])
                except Exception:
                    logger.debug("Could not estimate routed usage cost for model %s", name)

        model_name = turn_state.get("effective_model") or turn_state["original_model"]
        with self._cost_lock:
            for name, usage in usage_by_model.items():
                stats = self.model_usage_stats.setdefault(name, {"calls": 0, "tokens": 0, "cost": 0.0})
                stats["calls"] += usage["calls"]
                stats["tokens"] += usage["tokens"]
                stats["cost"] += usage["cost"]
            model_stats = self.model_usage_stats.get(model_name, {})
            calls, total_cost = model_stats.get("calls", 0), model_stats.get("cost", 0.0)
        tokens = sum(usage["tokens"] for usage in usage_by_model.values())

        try:
            trace_emitter = get_default_emitter()
            trace_emitter.output(
                content="RouterAgent routing decision completed",
                agent_name=self.name,
                metadata={
                    'selected_model': model_name,
                    'routing_strategy': self.routing_strategy,
                    'tokens_used': tokens,
                    'estimated_cost': total_cost,
                    'total_calls': calls,
                },
            )
        except Exception as trace_error:
            logger.debug(f"Failed to emit trace event: {trace_error}")

    @serial_turn
    def chat(self, prompt: str, *args, **kwargs):
        """Route to the best configured model for this turn, then run Agent.chat()."""
        selected_model = self._route(prompt, args[1] if len(args) > 1 else kwargs.get("tools"))
        with self._turn_model(selected_model):
            return super().chat(prompt, *args, **kwargs)

    @serial_aturn
    async def achat(self, prompt: str, *args, **kwargs):
        """Async variant of routed chat() with turn-scoped model isolation."""
        selected_model = self._route(prompt, args[1] if len(args) > 1 else kwargs.get("tools"))
        with self._turn_model(selected_model):
            return await super().achat(prompt, *args, **kwargs)

    def _start_stream_turn(self, prompt: str, **kwargs):
        """Route the streamed turn inside its own context across generator yields."""
        base_stream = super()._start_stream_turn

        def routed_stream():
            tools = kwargs.get("tools")
            if isinstance(tools, list) and not tools:
                tools = None  # Keep Agent streaming's default-tool fallback.
            selected_model = self._route(prompt, tools)
            with self._turn_model(selected_model):
                return (yield from base_stream(prompt, **kwargs))

        context = copy_context()
        stream = routed_stream()
        sent = None
        try:
            while True:
                sent = yield context.run(stream.send, sent)
        except StopIteration as stop:
            return stop.value
        finally:
            context.run(stream.close)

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
        with self._cost_lock:
            model_usage = {model: dict(stats) for model, stats in self.model_usage_stats.items()}
        return {
            'agent_name': self.name,
            'routing_strategy': self.routing_strategy,
            'model_usage': model_usage,
            'total_cost_estimate': sum(stats['cost'] for stats in model_usage.values()),
            'total_calls': sum(stats['calls'] for stats in model_usage.values()),
        }
    
    def _build_system_prompt(self, tools=None, **kwargs) -> str:
        """Build system prompt (inherited from parent but can be customized)."""
        base_prompt = super()._build_system_prompt(tools=tools, **kwargs)
        
        # Add multi-model context if needed
        if self.routing_strategy == "auto":
            base_prompt += "\n\nNote: You are part of a multi-model system. Focus on your specific task."
        
        return base_prompt