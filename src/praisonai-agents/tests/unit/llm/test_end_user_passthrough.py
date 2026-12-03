"""End-user attribution reaches the provider request through ``Agent(llm={...})`` (#6775).

Platform embedders attribute a request to an end customer with provider-native
fields (``user``, ``metadata``, ``extra_headers``) set in the ``llm=`` dict. No
dedicated Agent parameter exists; these tests lock in that the existing path
forwards the fields unchanged, and that memory scoping does not leak upstream.
"""

import pytest

from praisonaiagents.config.agent_init import resolve_agent_llm_init_params

ATTRIBUTION = {
    "user": "cust-1",
    "metadata": {"tenant": "acme"},
    "extra_headers": {"X-End-User": "cust-1"},
}


@pytest.fixture(autouse=True)
def isolate_project(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def _options():
    return {"metrics": False, "max_iter": 20}


def test_llm_dict_keeps_attribution_fields():
    _, params = resolve_agent_llm_init_params(
        {"model": "gpt-4o-mini", **ATTRIBUTION}, None, None, None, _options(),
        lambda: "gpt-4o-mini",
    )
    for key, value in ATTRIBUTION.items():
        assert params[key] == value


def test_llm_dict_with_base_url_keeps_attribution_fields():
    _, params = resolve_agent_llm_init_params(
        {"model": "gpt-4o-mini", **ATTRIBUTION}, "http://localhost:9/v1", None, None,
        _options(), lambda: "gpt-4o-mini",
    )
    for key, value in ATTRIBUTION.items():
        assert params[key] == value


def test_completion_params_forward_attribution_fields():
    pytest.importorskip("litellm")
    from praisonaiagents.llm.llm import LLM

    params = LLM(model="gpt-4o-mini", **ATTRIBUTION)._build_completion_params(messages=[])
    for key, value in ATTRIBUTION.items():
        assert params[key] == value


def test_agent_llm_dict_reaches_completion_params():
    pytest.importorskip("litellm")
    from praisonaiagents import Agent

    agent = Agent(name="attributed", llm={"model": "gpt-4o-mini", **ATTRIBUTION})
    params = agent._ensure_llm_instance()._build_completion_params(messages=[])
    for key, value in ATTRIBUTION.items():
        assert params[key] == value


def test_memory_user_id_not_sent_to_provider():
    pytest.importorskip("litellm")
    from praisonaiagents import Agent, MemoryConfig

    agent = Agent(
        name="scoped",
        llm={"model": "gpt-4o-mini"},
        memory=MemoryConfig(user_id="cust-1"),
    )
    params = agent._ensure_llm_instance()._build_completion_params(messages=[])
    assert "user" not in params
    assert "cust-1" not in repr(params)
