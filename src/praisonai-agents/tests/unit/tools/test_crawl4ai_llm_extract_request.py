"""What crawl4ai's LLM extraction strategy receives for each provider."""

import asyncio
import sys
from types import ModuleType, SimpleNamespace

import pytest

from praisonaiagents.tools import crawl4ai_tools


@pytest.fixture
def strategy_calls(monkeypatch):
    calls = []
    crawl4ai = ModuleType("crawl4ai")
    crawl4ai.CrawlerRunConfig = lambda **kw: SimpleNamespace(**kw)
    crawl4ai.CacheMode = SimpleNamespace(BYPASS="bypass", ENABLED="enabled")
    crawl4ai.LLMConfig = lambda **kw: SimpleNamespace(**kw)
    strategy = ModuleType("crawl4ai.extraction_strategy")
    strategy.LLMExtractionStrategy = lambda **kw: calls.append(kw)
    monkeypatch.setitem(sys.modules, "crawl4ai", crawl4ai)
    monkeypatch.setitem(sys.modules, "crawl4ai.extraction_strategy", strategy)
    monkeypatch.setattr(crawl4ai_tools, "_is_safe_crawl_url", lambda url: True)

    async def arun(**kwargs):
        return SimpleNamespace(success=True, url=kwargs["url"], extracted_content="[]", redirected_url=None)

    async def get_crawler(self):
        return SimpleNamespace(arun=arun)

    monkeypatch.setattr(crawl4ai_tools.Crawl4AITools, "_get_crawler", get_crawler)
    return calls


def _extract(**kwargs):
    tools = crawl4ai_tools.Crawl4AITools()
    return asyncio.run(tools.extract_llm("https://example.com", "get names", api_token="k", **kwargs))


def test_default_provider_runs_luna_without_reasoning(strategy_calls):
    assert _extract()["success"] is True
    [sent] = strategy_calls
    assert sent["llm_config"].provider == "openai/gpt-6-luna"
    assert sent["extra_args"] == {
        "reasoning_effort": "none", "allowed_openai_params": ["reasoning_effort"],
        "drop_params": True,
    }


@pytest.mark.parametrize("provider", ["openai/gpt-4o-mini", "ollama/llama3.3"])
def test_other_providers_get_no_extra_arguments(strategy_calls, provider):
    assert _extract(provider=provider)["success"] is True
    [sent] = strategy_calls
    assert sent["llm_config"].provider == provider
    assert "extra_args" not in sent
