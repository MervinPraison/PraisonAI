"""Tests for Issue #9100: shared scheduler factory methods on _BaseAgentScheduler."""

from praisonai.scheduler._base_scheduler import _BaseAgentScheduler
from praisonai.scheduler.agent_scheduler import AgentScheduler, BlueprintAgent, RecipeExecutorAgent
from praisonai.scheduler.async_agent_scheduler import (
    AsyncAgentScheduler,
    AsyncBlueprintAgent,
    AsyncRecipeExecutorAgent,
)


def test_factory_methods_live_on_base_scheduler_not_duplicated():
    for method in ("from_yaml", "start_from_yaml_config", "from_recipe", "from_blueprint"):
        assert method in _BaseAgentScheduler.__dict__, f"{method} missing from _BaseAgentScheduler"
        assert method not in AgentScheduler.__dict__, f"{method} duplicated on AgentScheduler"
        assert method not in AsyncAgentScheduler.__dict__, f"{method} duplicated on AsyncAgentScheduler"


def test_subclass_hooks_select_sync_and_async_wrappers():
    assert AgentScheduler._recipe_executor_cls() is RecipeExecutorAgent
    assert AgentScheduler._blueprint_agent_cls() is BlueprintAgent
    assert AsyncAgentScheduler._recipe_executor_cls() is AsyncRecipeExecutorAgent
    assert AsyncAgentScheduler._blueprint_agent_cls() is AsyncBlueprintAgent
