"""The model of one turn: ``chat(config={"model": ...})`` and the routed turns of RouterAgent.

The choice lives in a context variable, not on the agent, so turns that overlap on a
shared agent keep their own model and the agent's own model never changes.
"""

import functools
import inspect
from contextlib import contextmanager
from contextvars import ContextVar

from praisonaiagents._logging import get_logger
from ..llm.model_providers import resolve_provider
from ..utils.turn_limit import yield_bound

logger = get_logger(__name__)

# id(agent) -> the model state of its running turn
_TURN_MODEL_STATE = ContextVar("praisonai_turn_model_state", default=None)


def _turn_value(key):
    """An attribute that a turn with a model of its own reads and writes for itself only."""
    stored = "_base_" + key.lstrip("_")
    field = {"llm": "model", "_unified_dispatcher": "dispatcher"}.get(key, key.lstrip("_"))

    def read(self):
        state = self._active_turn_state()
        return getattr(self, stored) if state is None else state[field]

    def write(self, value):
        state = self._active_turn_state()
        if state is None:
            setattr(self, stored, value)
        else:
            state[field] = value

    return property(read, write)


def _read_config(agent, config, temperature):
    """``(model or None, temperature)`` of a ``config``; the ``temperature`` argument wins."""
    if not isinstance(config, dict):
        raise TypeError(f"config must be a dictionary such as {{'model': 'gpt-6-luna'}}, not {type(config).__name__}")
    unknown = sorted(str(key) for key in set(config) - {"model", "provider", "temperature"})
    if unknown:
        logger.warning("Agent %s: config supports model, provider and temperature; ignored: %s",
                       agent.name, ", ".join(unknown))
    model, provider = config.get("model"), config.get("provider")
    for key, value in (("model", model), ("provider", provider)):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"config[{key!r}] must be a name, not {type(value).__name__}")
    if provider:
        # The agent's own model leaves its provider's prefix behind.
        model = model or (agent.llm if "/" not in agent.llm else agent.llm.split("/", 1)[1])
        if not model.startswith(f"{provider}/"):
            model = f"{provider}/{model}"
    return model or None, config.get("temperature") if temperature is None else temperature


def _take_config(method, agent, args, kwargs):
    """``(model or None, arguments)`` of a chat()/achat() call that has a ``config``."""
    call = inspect.signature(method).bind(agent, *args, **kwargs).arguments
    model, call["temperature"] = _read_config(agent, call.pop("config"), call.get("temperature"))
    return model, call


def names_model(config):
    """Whether a ``config`` chooses the model of the turn."""
    return isinstance(config, dict) and bool(config.get("model") or config.get("provider"))


def _has_config(agent, args, kwargs):
    # config is the 11th argument. A managed backend gets it unchanged.
    return (kwargs.get("config") or (len(args) > 10 and args[10])) and getattr(agent, "backend", None) is None


def configured_turn(method):
    """Apply ``config`` to one chat()."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if not _has_config(self, args, kwargs):
            return method(self, *args, **kwargs)
        model, call = _take_config(method, self, args, kwargs)
        if model is None:
            return method(**call)
        with self._turn_model(model):
            return method(**call)

    return wrapper


def configured_aturn(method):
    """Apply ``config`` to one achat()."""
    @functools.wraps(method)
    async def wrapper(self, *args, **kwargs):
        if not _has_config(self, args, kwargs):
            return await method(self, *args, **kwargs)
        model, call = _take_config(method, self, args, kwargs)
        if model is None:
            return await method(**call)
        with self._turn_model(model):
            return await method(**call)

    return wrapper


def configured_stream_turn(method):
    """Apply ``config`` to one streamed turn."""
    @functools.wraps(method)
    def wrapper(self, prompt, **kwargs):
        config, model = kwargs.pop("config", None), None
        if config:
            model, temperature = _read_config(self, config, kwargs.get("temperature"))
            if temperature is not None:
                kwargs["temperature"] = temperature
        if model is None:
            return (yield from method(self, prompt, **kwargs))
        state = self._new_turn_model(model)
        state["configured"] = True
        try:
            return (yield from yield_bound(
                functools.partial(self._bind_turn_model, state), method(self, prompt, **kwargs)))
        finally:
            self._end_turn_model(state)

    return wrapper


class TurnModelMixin:
    """Gives ``Agent`` a model per turn, and keeps its own model as ``_base_llm``."""

    llm = _turn_value("llm")
    _using_custom_llm = _turn_value("_using_custom_llm")
    _unified_dispatcher = _turn_value("_unified_dispatcher")

    def _active_turn_state(self):
        turns = _TURN_MODEL_STATE.get()
        state = turns.get(id(self)) if turns else None
        # A background job may outlive the turn whose context it copied.
        return state if state is not None and state["agent"] is self else None

    def _new_turn_model(self, model):
        _ = self.context_manager  # built once and kept, so with the agent's own model
        return {**self._build_turn_model_state(model), "agent": self}

    @contextmanager
    def _bind_turn_model(self, state):
        """Use ``state`` in this context; ``None`` is the agent's own model."""
        token = _TURN_MODEL_STATE.set({**(_TURN_MODEL_STATE.get() or {}), id(self): state})
        try:
            yield state
        finally:
            _TURN_MODEL_STATE.reset(token)

    def _end_turn_model(self, state):
        state["agent"] = None
        used, own = state["llm_instance"], self._llm_instance
        if used is None or used is own:
            return
        # last_stop_reason reads the agent, then its own LLM, which did not run this turn.
        if getattr(self, "_last_stop_reason", "completed") == "completed":
            self._last_stop_reason = getattr(used, "_last_stop_reason", None) or "completed"
        if hasattr(own, "_last_stop_reason"):
            own._last_stop_reason = "completed"

    @contextmanager
    def _turn_model(self, model):
        """Scope ``model`` to the current turn without changing the agent."""
        state = self._new_turn_model(model)
        try:
            with self._bind_turn_model(state):
                yield state
        finally:
            self._end_turn_model(state)

    def _build_turn_model_state(self, model):
        """The backend of a turn with ``model``, chosen as ``Agent(llm=model)`` does."""
        with self._bind_turn_model(None):
            custom = self._using_custom_llm
            own_llm = self.llm_instance if custom else None
            primary = getattr(own_llm, "model", None) or self.llm
            own_prefix = primary.split("/", 1)[0] if "/" in primary else ""
            own_provider = {"gemini": "google"}.get(own_prefix.lower(), own_prefix.lower())
            server = getattr(own_llm, "base_url", None)
            # A model of the same provider keeps the agent's address and key: name both alike.
            if own_prefix and "/" not in model and resolve_provider(model) in (None, own_provider):
                model = f"{own_prefix}/{model}"
            elif not own_prefix and model.startswith("openai/") and (
                    resolve_provider(primary) == "openai" or (resolve_provider(primary) is None and (server or not custom))):
                model = model.split("/", 1)[1]
            state = {"model": model, "using_custom_llm": custom, "llm_instance": own_llm, "dispatcher": None}
            if model != primary and (custom or "/" in model):
                params = {**(self._llm_init_params or self._llm_option_kwargs), "model": primary}
                params.update({key: value for key in ("base_url", "api_key") if (value := getattr(own_llm, key, None))})
                if not server and None not in (theirs := {resolve_provider(primary), resolve_provider(model)}) \
                        and len(theirs) > 1 and "/" not in primary + model:
                    for key in ("api_key", "auth"):  # two plain names of two providers
                        params.pop(key, None)
                llm = self._fallback_llm_for(model, params)
                llm._agent_history_append = self._append_to_chat_history
                state.update(using_custom_llm=True, llm_instance=llm)
            return state
