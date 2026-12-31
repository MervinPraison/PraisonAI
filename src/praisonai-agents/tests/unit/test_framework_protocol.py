"""Core SDK framework adapter protocol exports."""

from praisonaiagents.frameworks.protocols import FrameworkAdapterProtocol
from praisonaiagents.frameworks.base import BaseFrameworkAdapter


def test_protocol_is_runtime_checkable():
    class _MinimalAdapter:
        name = "x"
        install_hint = "pip install x"
        requires_tools_extra = False
        is_router = False

        def is_available(self):
            return True

        def resolve(self, *, config=None):
            return self

        def setup(self, *, framework_tag: str):
            pass

        def run(self, config, llm_config, topic, *, tools_dict=None, agent_callback=None, task_callback=None, cli_config=None):
            return "ok"

        async def arun(self, config, llm_config, topic, *, tools_dict=None, agent_callback=None, task_callback=None, cli_config=None):
            return "ok"

        def cleanup(self):
            pass

        def resolve_alias(self):
            return self.name

    assert isinstance(_MinimalAdapter(), FrameworkAdapterProtocol)


def test_base_framework_adapter_format_template():
    adapter = BaseFrameworkAdapter()
    assert adapter._format_template("Hello {topic}", topic="world") == "Hello world"


def test_model_choice_order(monkeypatch):
    """An agent's own llm, then the run's shared model, then MODEL_NAME, then the default."""
    resolve = BaseFrameworkAdapter()._resolve_llm
    shared = [{"model": "run-model", "base_url": "http://localhost:1/v1", "api_key": "k"}]

    monkeypatch.setenv("MODEL_NAME", "env-model")
    assert resolve("own-model", shared) == "own-model"
    assert resolve({"model": "own-model"}, shared) == "own-model"
    assert resolve(None, shared) == "run-model"
    assert resolve({"base_url": "http://other"}, shared) == "run-model"
    assert resolve(None, [{"model": None}]) == "env-model"
    assert resolve(None, []) == "env-model"

    monkeypatch.delenv("MODEL_NAME")
    assert resolve(None, None) == BaseFrameworkAdapter.DEFAULT_MODEL
