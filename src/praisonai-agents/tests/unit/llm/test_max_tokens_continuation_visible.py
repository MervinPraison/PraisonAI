"""max_tokens is per call; auto-continuation (documented default) must say so.

Repro: model={"model": ..., "max_tokens": 20} made 4 calls (1 + 3
continuations) and ~80 output tokens with no sign that max_tokens is not a
ceiling. The default stays (it is documented), but the first continuation now
warns and names the switch that makes max_tokens a hard ceiling.
"""
import warnings
from unittest.mock import patch

import pytest

from praisonaiagents.llm._continuation import OutputContinuation


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)


def _resp(content):
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": "length"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 20, "total_tokens": 21}}


def _run(**kw):
    from praisonaiagents.llm.llm import LLM
    llm = LLM(model="groq/llama-3.1-8b-instant", max_tokens=20)
    calls = []

    def fake(**params):
        calls.append(params)
        return _resp(f"part{len(calls)} ")

    with patch.object(type(llm), "_supports_responses_api", return_value=False), \
            patch.object(llm, "_completion_with_retry", side_effect=fake):
        out = llm.get_response("write", stream=False, verbose=False, **kw)
    return out, calls


def test_default_continues_and_warns_once_per_location():
    with pytest.warns(UserWarning, match=r"output_continuation=False"):
        out, calls = _run()
    assert len(calls) == 4  # documented default: up to 3 continuations
    assert all(c.get("max_tokens") == 20 for c in calls)


def test_opt_out_makes_max_tokens_a_ceiling():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out, calls = _run(output_continuation=False)
    assert len(calls) == 1


def test_take_warning_names_cap():
    c = OutputContinuation(True)
    with pytest.warns(UserWarning, match=r"up to 3"):
        c.take([], "partial", True)
