"""A key passed to TavilyTools / ExaTools / YouTools works without the env var."""

import sys
import types

import pytest

from praisonaiagents.tools import exa_tools, tavily_tools, youdotcom_tools


def _fake_package(monkeypatch, module, package, **attrs):
    """Make ``package`` importable and report it as installed."""
    fake = types.ModuleType(package)
    for name, value in attrs.items():
        setattr(fake, name, value)
    monkeypatch.setitem(sys.modules, package, fake)
    real_find_spec = module.util.find_spec
    monkeypatch.setattr(module.util, "find_spec",
                        lambda name, *a: object() if name == package else real_find_spec(name, *a))


class _Client:
    def __init__(self, *args, **kwargs):
        self.key = kwargs.get("api_key") or kwargs.get("api_key_auth") or (args[0] if args else None)


def test_tavily_uses_the_given_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    _fake_package(monkeypatch, tavily_tools, "tavily", TavilyClient=_Client, AsyncTavilyClient=_Client)
    tools = tavily_tools.TavilyTools(api_key="tvly-given")
    client, error = tools._get_client()
    assert error is None and client.key == "tvly-given"
    client, error = tools._get_async_client()
    assert error is None and client.key == "tvly-given"


def test_tavily_without_any_key_still_says_so(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    _fake_package(monkeypatch, tavily_tools, "tavily", TavilyClient=_Client, AsyncTavilyClient=_Client)
    client, error = tavily_tools.TavilyTools()._get_client()
    assert client is None and "TAVILY_API_KEY" in error


def test_exa_uses_the_given_key(monkeypatch):
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    _fake_package(monkeypatch, exa_tools, "exa_py", Exa=_Client)
    assert exa_tools.ExaTools(api_key="exa-given")._get_client().key == "exa-given"


def test_exa_without_any_key_still_says_so(monkeypatch):
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    _fake_package(monkeypatch, exa_tools, "exa_py", Exa=_Client)
    with pytest.raises(ImportError, match="EXA_API_KEY"):
        exa_tools.ExaTools()._get_client()


def test_youdotcom_uses_the_given_key(monkeypatch):
    monkeypatch.delenv("YDC_API_KEY", raising=False)
    _fake_package(monkeypatch, youdotcom_tools, "youdotcom", You=_Client)
    client, error = youdotcom_tools.YouTools(api_key="ydc-given")._get_client()
    assert error is None and client.key == "ydc-given"


def test_youdotcom_without_any_key_still_says_so(monkeypatch):
    monkeypatch.delenv("YDC_API_KEY", raising=False)
    _fake_package(monkeypatch, youdotcom_tools, "youdotcom", You=_Client)
    client, error = youdotcom_tools.YouTools()._get_client()
    assert client is None and "YDC_API_KEY" in error
