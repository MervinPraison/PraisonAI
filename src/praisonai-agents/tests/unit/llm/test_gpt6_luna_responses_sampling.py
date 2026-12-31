"""GPT-6 Luna on the Responses routes: a temperature counts as on Chat Completions."""

import logging

import pytest

from praisonaiagents.llm import model_capabilities
from praisonaiagents.llm.llm import LLM
from praisonaiagents.llm.openai_client import OpenAIClient

QUESTION = [{"role": "user", "content": "hello"}]
LUNA = ["openai/gpt-6-luna", "openai/gpt-6-luna-2026-09-22"]


def _litellm_settings(model, **options):
    return LLM(model=model, **options)._build_responses_params(QUESTION)


def _litellm_call(model, **options):
    return LLM(model=model)._build_responses_params(QUESTION, **options)


def _openai_client(model, **options):
    client = OpenAIClient.__new__(OpenAIClient)
    return client._build_responses_input(QUESTION, model.split("/")[-1], **options)


BUILDERS = [_litellm_settings, _litellm_call, _openai_client]


@pytest.mark.parametrize("model", LUNA)
@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("temperature", [0.3, 0.0])
def test_a_temperature_turns_reasoning_off_and_is_sent(model, build, temperature):
    sent = build(model, temperature=temperature)
    assert sent["reasoning"] == {"effort": "none"}
    assert sent["temperature"] == temperature


@pytest.mark.parametrize("build", BUILDERS)
def test_top_p_follows_the_same_rule(build):
    sent = build(LUNA[0], top_p=0.5)
    assert (sent["reasoning"], sent["top_p"]) == ({"effort": "none"}, 0.5)


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("options", [{}, {"temperature": 1.0}, {"presence_penalty": 0.5}])
def test_without_a_chosen_temperature_reasoning_stays_on(build, options):
    assert not {"reasoning", "temperature", "presence_penalty"} & set(build(LUNA[0], **options))


@pytest.mark.parametrize("build", BUILDERS)
def test_effort_off_keeps_the_temperature(build):
    sent = build(LUNA[0], temperature=0.3, reasoning_effort="off")
    assert (sent["reasoning"], sent["temperature"]) == ({"effort": "none"}, 0.3)


@pytest.mark.parametrize("build", BUILDERS)
def test_a_chosen_effort_wins_and_says_so_once(build, caplog):
    model_capabilities._warn_luna_sampling.cache_clear()
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            sent = build(LUNA[0], temperature=0.3, reasoning_effort="high")
            assert sent["reasoning"] == {"effort": "high"}
            assert "temperature" not in sent
    assert caplog.text.count("only with reasoning effort 'none'") == 1


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("model", ["openai/gpt-6.2-sol", "openai/gpt-6.1-terra", "openai/o3"])
def test_other_reasoning_models_keep_their_rule(build, model):
    assert not {"reasoning", "temperature"} & set(build(model, temperature=0.3))


@pytest.mark.parametrize("build", BUILDERS)
def test_ordinary_models_keep_the_temperature(build):
    sent = build("openai/gpt-4o-mini", temperature=0.3)
    assert sent["temperature"] == 0.3
    assert "reasoning" not in sent


def test_openai_client_responses_forwards_top_p_and_omits_unsupported_stop():
    ordinary = _openai_client("openai/gpt-4o-mini", temperature=0.3, top_p=0.5, stop=["END"])
    assert ordinary["temperature"] == 0.3
    assert ordinary["top_p"] == 0.5
    assert "stop" not in ordinary

    reasoning = _openai_client("openai/o3", top_p=0.5)
    assert "top_p" not in reasoning


def test_reasoning_dict_without_effort_warns_accurately(caplog):
    model_capabilities._warn_luna_sampling.cache_clear()
    with caplog.at_level(logging.WARNING):
        sent = _litellm_call(LUNA[0], temperature=0.3, reasoning={"summary": "auto"})
    assert sent["reasoning"] == {"summary": "auto"}
    assert "temperature" not in sent
    assert "only with reasoning effort 'none'" in caplog.text
    assert "another effort is set" not in caplog.text


def test_turning_reasoning_off_emits_debug_log(caplog):
    with caplog.at_level(logging.DEBUG, logger="praisonaiagents.llm.model_capabilities"):
        sent = _litellm_call(LUNA[0], temperature=0.3)
    assert sent["reasoning"] == {"effort": "none"}
    assert "reasoning effort" in caplog.text.lower()
    assert "none" in caplog.text.lower()

