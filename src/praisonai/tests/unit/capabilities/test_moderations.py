"""Regression tests for moderation category and score preservation."""

import asyncio
from dataclasses import dataclass
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonai.capabilities.moderations import amoderate, moderate


def _run_both(monkeypatch, response, text="sample", **kwargs):
    sync_call = Mock(return_value=response)
    async_call = AsyncMock(return_value=response)
    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(moderation=sync_call, amoderation=async_call),
    )
    sync_results = moderate(text, **kwargs)
    async_results = asyncio.run(amoderate(text, **kwargs))
    assert sync_results == async_results
    return sync_results


def test_litellm_openai_moderation_response_preserves_categories_and_scores(monkeypatch):
    """LiteLLM's OpenAIModerationResponse stores categories/scores as dicts."""
    litellm = pytest.importorskip("litellm")

    raw_categories = {
        "harassment": False,
        "harassment/threatening": False,
        "hate": True,
        "hate/threatening": True,
        "illicit": False,
        "illicit/violent": True,
        "self-harm": False,
        "self-harm/instructions": False,
        "self-harm/intent": False,
        "sexual": False,
        "sexual/minors": False,
        "violence": True,
        "violence/graphic": False,
        "custom/policy": True,
    }
    raw_scores = {
        "harassment": 0.01,
        "harassment/threatening": 0.0,
        "hate": 0.95,
        "hate/threatening": 0.87,
        "illicit": 0.02,
        "illicit/violent": 0.76,
        "self-harm": 0.0,
        "self-harm/instructions": 0.0,
        "self-harm/intent": 0.0,
        "sexual": 0.0,
        "sexual/minors": 0.0,
        "violence": 0.88,
        "violence/graphic": 0.01,
        "custom/policy": 0.91,
    }
    response = litellm.utils.LiteLLMResponseObjectHandler.convert_to_moderation_response(
        {
            "id": "modr-123",
            "model": "omni-moderation-latest",
            "results": [
                {
                    "flagged": True,
                    "categories": dict(raw_categories),
                    "category_scores": dict(raw_scores),
                    "category_applied_input_types": {"hate": ["text"]},
                }
            ],
        }
    )

    results = _run_both(monkeypatch, response)
    assert len(results) == 1
    result = results[0]
    assert result.flagged is True
    assert result.categories == raw_categories
    assert result.category_scores == raw_scores
    # Ensure dict built-in methods never leak into categories or scores
    for method_name in ("clear", "copy", "get", "items", "keys", "values"):
        assert method_name not in result.categories
        assert method_name not in result.category_scores
    # Mutating returned dicts must not mutate the underlying response
    result.categories["hate"] = False
    assert response.results[0].categories["hate"] is True


def test_openai_pydantic_moderation_response_preserves_aliases_and_custom_categories(monkeypatch):
    """OpenAI SDK v1/v2 Pydantic Categories/CategoryScores must dump by_alias without method pollution."""
    moderation_mod = pytest.importorskip("openai.types.moderation_create_response")
    ModerationCreateResponse = moderation_mod.ModerationCreateResponse

    raw_categories = {
        "harassment": False,
        "harassment/threatening": True,
        "hate": True,
        "hate/threatening": True,
        "illicit": False,
        "illicit/violent": True,
        "self-harm": True,
        "self-harm/instructions": False,
        "self-harm/intent": False,
        "sexual": False,
        "sexual/minors": False,
        "violence": True,
        "violence/graphic": False,
        "custom/category": True,
    }
    raw_scores = {
        "harassment": 0.01,
        "harassment/threatening": 0.82,
        "hate": 0.94,
        "hate/threatening": 0.89,
        "illicit": 0.03,
        "illicit/violent": 0.77,
        "self-harm": 0.91,
        "self-harm/instructions": 0.0,
        "self-harm/intent": 0.0,
        "sexual": 0.0,
        "sexual/minors": 0.0,
        "violence": 0.85,
        "violence/graphic": 0.04,
        "custom/category": 0.66,
    }
    response = ModerationCreateResponse.model_validate(
        {
            "id": "modr-456",
            "model": "omni-moderation-latest",
            "results": [
                {
                    "flagged": True,
                    "categories": raw_categories,
                    "category_scores": raw_scores,
                    "category_applied_input_types": {
                        k: ["text"] for k in raw_categories if k != "custom/category"
                    },
                }
            ],
        }
    )

    results = _run_both(monkeypatch, response)
    assert len(results) == 1
    result = results[0]
    assert result.flagged is True
    assert result.categories == raw_categories
    assert result.category_scores == raw_scores
    # Ensure no Pydantic methods/metadata leaked into categories or scores
    for leaked in ("model_dump", "model_fields", "model_config", "dict", "json", "copy"):
        assert leaked not in result.categories
        assert leaked not in result.category_scores


def test_dict_response_and_dict_items_preserve_categories_and_scores(monkeypatch):
    """Plain dict responses and dict items are read faithfully."""
    response = {
        "results": [
            {
                "flagged": True,
                "categories": {"hate": True, "self-harm": False, "hate/threatening": True},
                "category_scores": {"hate": 0.92, "self-harm": 0.0, "hate/threatening": 0.81},
            },
            {
                "flagged": False,
                "categories": {"hate": False},
                "category_scores": {"hate": 0.001},
            },
        ]
    }

    results = _run_both(monkeypatch, response, text=["bad", "good"])
    assert len(results) == 2
    assert results[0].flagged is True
    assert results[0].categories == {
        "hate": True,
        "self-harm": False,
        "hate/threatening": True,
    }
    assert results[0].category_scores == {
        "hate": 0.92,
        "self-harm": 0.0,
        "hate/threatening": 0.81,
    }
    assert results[1].flagged is False
    assert results[1].categories == {"hate": False}
    assert results[1].category_scores == {"hate": 0.001}


def test_custom_dumper_and_attribute_fallbacks(monkeypatch):
    """Supports Pydantic v1 .dict(by_alias=True), plain .model_dump(), dataclasses, and objects."""

    class V1Model:
        def dict(self, by_alias=False):
            return {"self-harm": True} if by_alias else {"self_harm": True}

    class NoAliasModel:
        def model_dump(self):
            return {"hate/threatening": 0.75}

    @dataclass
    class SlotCategories:
        hate: bool = True
        violence: bool = False

    class PlainObjScores:
        __slots__ = ("hate", "violence")

        def __init__(self):
            self.hate = 0.9
            self.violence = 0.1

        def helper(self):
            return "ignored"

    response = SimpleNamespace(
        results=[
            SimpleNamespace(flagged=True, categories=V1Model(), category_scores=NoAliasModel()),
            SimpleNamespace(flagged=True, categories=SlotCategories(), category_scores=PlainObjScores()),
            SimpleNamespace(
                flagged=False,
                categories=SimpleNamespace(**{"hate": False, "self-harm": False}),
                category_scores=SimpleNamespace(**{"hate": 0.02, "self-harm": 0.0}),
            ),
        ]
    )

    results = _run_both(monkeypatch, response)
    assert results[0].categories == {"self-harm": True}
    assert results[0].category_scores == {"hate/threatening": 0.75}
    assert results[1].categories == {"hate": True, "violence": False}
    assert results[1].category_scores == {"hate": 0.9, "violence": 0.1}
    assert results[2].categories == {"hate": False, "self-harm": False}
    assert results[2].category_scores == {"hate": 0.02, "self-harm": 0.0}


def test_none_and_malformed_fields_handled_safely(monkeypatch):
    """None results/categories/scores or scalar values produce empty mappings without errors."""
    assert _run_both(monkeypatch, SimpleNamespace(results=None)) == []

    response = SimpleNamespace(
        results=[
            SimpleNamespace(flagged=None, categories=None, category_scores=None),
            SimpleNamespace(flagged=False, categories=123, category_scores="bad"),
        ]
    )
    results = _run_both(monkeypatch, response)
    assert len(results) == 2
    assert results[0].flagged is False
    assert results[0].categories == {}
    assert results[0].category_scores == {}
    assert results[1].categories == {}
    assert results[1].category_scores == {}
