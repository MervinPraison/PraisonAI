"""The output-continuation warning describes the per-call token cap."""
import warnings
from unittest.mock import patch

import pytest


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


def test_default_continues_and_warns_once():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        out, calls = _run()
    notices = [str(w.message) for w in caught if "output_continuation=False" in str(w.message)]
    assert len(notices) == 1
    assert "max_tokens limits each call" in notices[0]
    assert "up to 3" in notices[0]
    assert out == "part1 part2 part3 part4 "  # as the model wrote it, spaces included
    assert len(calls) == 4  # documented default: up to 3 continuations
    assert all(c.get("max_tokens") == 20 for c in calls)


def test_opt_out_makes_max_tokens_a_ceiling():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        out, calls = _run(output_continuation=False)
    assert [c["max_tokens"] for c in calls] == [20]
    assert out == "part1 "
