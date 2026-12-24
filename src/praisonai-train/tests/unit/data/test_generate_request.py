"""The request body sent to the teacher model."""
import json

import pytest

from praisonai_train.data.generate import build_chat_request


def _body(**cfg):
    cfg = {"endpoint": "http://x/v1", "api_key": "k", **cfg}
    return json.loads(build_chat_request(cfg, []).data)


@pytest.mark.parametrize("name", ["gpt-6-luna", "openai/gpt-6-luna"])
def test_luna_does_not_spend_the_limit_on_reasoning(name):
    body = _body(deployment=name)
    assert body["reasoning_effort"] == "none"
    assert body["max_completion_tokens"] == 2048


@pytest.mark.parametrize("cfg", [
    {"deployment": "gpt-4o"}, {"deployment": "gpt-6.1-terra"}, {"deployment": "llama-3.1-70b"},
    {"deployment": "gpt-6-luna", "azure": True},
])
def test_other_targets_keep_their_request(cfg):
    assert set(_body(**cfg)) <= {"messages", "max_completion_tokens", "response_format", "model"}


def test_a_configured_effort_is_kept():
    assert _body(deployment="gpt-6-luna", reasoning_effort="high")["reasoning_effort"] == "high"
