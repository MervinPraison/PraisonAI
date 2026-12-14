"""TemplateConfig affects the provider request on each chat path."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from openai.resources.chat.completions import AsyncCompletions, Completions
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import MemoryConfig, OutputConfig, TemplateConfig
from praisonaiagents.session import DefaultSessionStore


@pytest.fixture
def provider(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    requests = []

    def complete(*args, messages, stream=False, **kwargs):
        requests.append(deepcopy(messages))
        common = dict(id="test", created=123, model="gpt-4")
        if stream:
            return iter([ChatCompletionChunk(
                **common, object="chat.completion.chunk",
                choices=[dict(index=0, delta=dict(content="OK"), finish_reason="stop")],
            )])
        return ChatCompletion(
            **common, object="chat.completion",
            choices=[dict(index=0, message=dict(role="assistant", content="OK"), finish_reason="stop")],
        )

    async def acomplete(*args, **kwargs):
        return complete(*args, **kwargs)

    monkeypatch.setattr(Completions, "create", complete)
    monkeypatch.setattr(AsyncCompletions, "create", acomplete)
    return requests


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("multimodal", [False, True])
async def test_templates_reach_model_and_keep_raw_history(provider, method, multimodal):
    agent = Agent(
        instructions="DEFAULT PERSONA", model="gpt-4",
        output=OutputConfig(template="LEGACY FORMAT"),
        templates=TemplateConfig(
            system="CUSTOM PERSONA", prompt="Explain {input} using {literal}",
            response="USE BULLETS",
        ),
    )
    question = "this {example}"
    attachment = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    kwargs = {"attachments": [attachment]} if multimodal else {}
    if method == "achat":
        result = await agent.achat(question, stream=False, **kwargs)
    elif method == "iter_stream":
        result = "".join(agent.iter_stream(question, **kwargs))
    else:
        result = agent.chat(question, stream=False, **kwargs)

    assert result == "OK"
    messages, = provider
    system = next(m["content"] for m in messages if m["role"] == "system")
    assert "CUSTOM PERSONA" in system
    assert "DEFAULT PERSONA" not in system
    assert "## Security:" in system
    content = next(m["content"] for m in messages if m["role"] == "user")
    if multimodal:
        assert attachment in content
        content = next(part["text"] for part in content if part["type"] == "text")
    assert content.startswith("Explain this {example} using {literal}")
    assert content.count("USE BULLETS") == 1
    assert "LEGACY FORMAT" not in content
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [question]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("custom_provider", [False, True])
async def test_retrieved_context_reaches_provider_and_stays_out_of_saved_history(
    provider, monkeypatch, tmp_path, method, custom_provider,
):
    session_id = "returns"
    session_dir = str(tmp_path / "sessions")
    agent = Agent(
        instructions="Answer questions about returns.", model="gpt-4", output="silent",
        memory=MemoryConfig(session_id=session_id, user_id="test-user"),
        templates=TemplateConfig(prompt="Explain simply: {input}", response="Use bullets."),
    )
    agent._session_store = DefaultSessionStore(session_dir=session_dir)
    monkeypatch.setattr(agent, "knowledge", object())
    monkeypatch.setattr(agent, "_knowledge_processed", True)
    policy = "Returns are allowed within 30 days."
    monkeypatch.setattr(agent, "_get_knowledge_context", lambda *args, **kwargs: (policy, []))

    if custom_provider:
        def complete(kwargs):
            provider.append([
                *kwargs["chat_history"], {"role": "user", "content": kwargs["prompt"]}
            ])
            return "OK"

        async def acomplete(kwargs):
            return complete(kwargs)

        def stream(**kwargs):
            yield complete(kwargs)

        monkeypatch.setattr(agent, "_using_custom_llm", True)
        monkeypatch.setattr(agent, "_custom_llm_get_response", complete)
        monkeypatch.setattr(agent, "_custom_llm_get_response_async", acomplete)
        monkeypatch.setattr(agent, "llm_instance", SimpleNamespace(get_response_stream=stream))

    question = "Can I return my order?"
    if method == "achat":
        result = await agent.achat(question, stream=False)
    elif method == "iter_stream":
        result = "".join(agent.iter_stream(question))
    else:
        result = agent.chat(question, stream=False)

    assert result == "OK"
    messages, = provider
    model_prompt, = [m["content"] for m in messages if m["role"] == "user"]
    assert model_prompt.startswith(f"Explain simply: {question}")
    assert policy in model_prompt
    assert model_prompt.endswith("Use bullets.")

    saved = DefaultSessionStore(session_dir=session_dir).get_chat_history(session_id)
    for history in (saved, agent.chat_history):
        assert [m["content"] for m in history if m["role"] == "user"] == [question]


def test_response_fallback_and_disabled_system_prompt(provider):
    agent = Agent(
        instructions="DEFAULT PERSONA", model="gpt-4",
        output=OutputConfig(template="LEGACY FORMAT"),
        templates=TemplateConfig(
            system="CUSTOM PERSONA", prompt="Explain simply", use_system_prompt=False,
        ),
    )

    assert "".join(agent.iter_stream("my question")) == "OK"
    messages, = provider
    assert all(m["role"] != "system" for m in messages)
    content = next(m["content"] for m in messages if m["role"] == "user")
    assert content.startswith("Explain simply\n\nmy question")
    assert "LEGACY FORMAT" in content


def test_sync_custom_provider_retry_keeps_formatted_request(monkeypatch, provider):
    agent = Agent(
        instructions="DEFAULT PERSONA", model="gpt-4", output="silent",
        templates=TemplateConfig(prompt="Explain: {input}", response="USE BULLETS"),
    )
    agent._using_custom_llm = True
    agent.max_guardrail_retries = 1
    monkeypatch.setattr(agent, "_custom_llm_get_response", lambda kwargs: "Incomplete")

    def retry(messages, *args, **kwargs):
        return Completions.create(messages=messages)

    monkeypatch.setattr(agent, "_chat_completion", retry)
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda attempt: 0)
    monkeypatch.setattr(
        agent, "_validate_with_guardrail",
        lambda text: (text == "OK", text, "Try again"),
    )

    assert agent.chat("my question", stream=False) == "OK"
    messages, = provider
    user_content = [m["content"] for m in messages if m["role"] == "user"]
    assert user_content[0].startswith("Explain: my question")
    assert "USE BULLETS" in user_content[0]
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == ["my question"]


def test_yaml_workflow_templates_reach_model(provider):
    from praisonaiagents.workflows import YAMLWorkflowParser

    workflow = YAMLWorkflowParser().parse_string("""
name: Template workflow
agents:
  explainer:
    llm: gpt-4
    instructions: The default persona
    system_template: A concise explainer
    prompt_template: "Explain this: {input}"
    response_template: Use a numbered list
steps:
  - agent: explainer
    action: Explain rainbows
""")

    workflow.run(input="rainbows")
    messages, = provider
    assert any("A concise explainer" in m["content"] for m in messages if m["role"] == "system")
    user_content = [m["content"] for m in messages if m["role"] == "user"]
    assert any("Explain this:" in text and "Explain rainbows" in text for text in user_content)
    assert any("Use a numbered list" in text for text in user_content)
