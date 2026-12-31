"""Starting a media agent must not remove the callbacks a user registered in LiteLLM."""
import pytest

import praisonaiagents

litellm = pytest.importorskip("litellm")


def record_cost(*args):
    """A user's own callback."""


@pytest.mark.parametrize("agent_class, first_use", [
    ("AudioAgent", "litellm"),
    ("EmbeddingAgent", "litellm"),
    ("ImageAgent", "litellm"),
    ("OCRAgent", "litellm"),
    ("VideoAgent", "video_module"),
    ("VisionAgent", "litellm"),
])
def test_callbacks_survive_the_first_use(monkeypatch, agent_class, first_use):
    monkeypatch.setattr(litellm, "success_callback", ["langfuse", record_cost])
    monkeypatch.setattr(litellm, "failure_callback", ["langfuse"])
    monkeypatch.setattr(litellm, "callbacks", ["langfuse"])
    monkeypatch.setattr(litellm, "telemetry", getattr(litellm, "telemetry", True), raising=False)

    agent = getattr(praisonaiagents, agent_class)(verbose=False)
    getattr(agent, first_use)

    assert litellm.success_callback == ["langfuse", record_cost]
    assert litellm.failure_callback == ["langfuse"]
    assert litellm.callbacks == ["langfuse"]
