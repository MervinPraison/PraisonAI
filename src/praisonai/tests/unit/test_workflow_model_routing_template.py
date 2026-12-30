"""The model-routing template must use real models and a real router."""
import yaml

from praisonai.cli.features.workflow import WorkflowHandler


def test_model_routing_template_builds_a_router_agent(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake")
    from praisonaiagents.agent import RouterAgent
    from praisonaiagents.workflows import YAMLWorkflowParser

    text = WorkflowHandler.TEMPLATES["model-routing"]
    parser = YAMLWorkflowParser()
    parser.parse_string(text)
    agents = parser._agents

    assert isinstance(agents["researcher"], RouterAgent)
    assert agents["researcher"].routing_strategy == "cost-optimized"
    assert list(agents["researcher"].available_models) == ["gpt-6-luna", "gpt-6.2-sol"]
    assert agents["classifier"].llm == "gpt-6-luna"
    assert agents["writer"].llm == "gpt-6.2-sol"


def test_model_routing_template_has_no_setting_that_nothing_reads():
    config = yaml.safe_load(WorkflowHandler.TEMPLATES["model-routing"])
    assert set(config) == {"name", "description", "agents", "steps"}
