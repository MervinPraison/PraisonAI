"""
Tests for failover profile isolation in LLM.

Covers the fix for issue #3613 Gap 2: ``LLM._switch_to_profile`` mutated
shared instance state (``self.api_key`` / ``self.base_url`` / ``self.model``)
without a lock, so concurrent requests on one shared ``LLM`` instance could
cross-talk credentials and model after a failover rotation.

The fix threads the active profile through per-call kwargs instead of
mutating shared attributes, so an in-flight request on another coroutine can
never observe another request's failover credentials.
"""

import asyncio
from unittest.mock import Mock, patch

import pytest

from praisonaiagents.llm.failover import AuthProfile, FailoverManager
from praisonaiagents.llm.llm import LLM


def _make_llm_with_profiles():
    """Build an LLM with a failover manager holding two profiles."""
    manager = FailoverManager()
    manager.add_profile(
        AuthProfile(name="primary", provider="openai", api_key="sk-primary", priority=0)
    )
    manager.add_profile(
        AuthProfile(
            name="backup",
            provider="openai",
            api_key="sk-backup",
            base_url="https://backup.example.com/v1",
            model="backup-model",
            priority=1,
        )
    )
    return LLM(model="gpt-4o-mini", failover_manager=manager), manager


class TestProfileSwitchDoesNotMutateSharedState:
    """The core regression: _switch_to_profile must not leak into self.*"""

    def test_initial_profile_applied_to_instance(self):
        """Init still applies the first available profile to the instance."""
        llm, _ = _make_llm_with_profiles()
        assert llm._current_profile is not None
        assert llm._current_profile.name == "primary"
        # Instance attributes reflect the initial profile (backward compat).
        assert llm.api_key == "sk-primary"

    def test_rotate_after_failure_keeps_instance_state_intact(self):
        """After failover rotation, self.* must keep the initial values."""
        llm, manager = _make_llm_with_profiles()
        original_api_key = llm.api_key
        original_base_url = llm.base_url
        original_model = llm.model

        primary = manager.get_profile("primary")
        backup = manager.get_profile("backup")
        manager.mark_failure(primary, "401 Unauthorized")
        next_profile = manager.get_next_profile()
        assert next_profile is not None and next_profile.name == "backup"

        # The fix: _switch_to_profile is gone; rotation is per-call kwargs.
        # The old behaviour mutated llm.api_key/base_url/model here.
        if hasattr(llm, "_switch_to_profile"):
            llm._switch_to_profile(next_profile)

        assert llm.api_key == original_api_key, "api_key leaked to shared instance"
        assert llm.base_url == original_base_url, "base_url leaked to shared instance"
        assert llm.model == original_model, "model leaked to shared instance"


class TestFailoverRetryUsesProfileCredentials:
    """End-to-end: the retry loop sends the rotated profile's credentials."""

    def test_retry_call_uses_backup_credentials(self):
        """A 401 on the primary profile retries with the backup's creds."""
        llm, _ = _make_llm_with_profiles()
        llm._max_retries = 2
        llm._retry_delay = 0.01

        # First call raises an auth error; second call succeeds.
        mock_func = Mock(
            side_effect=[
                Exception("AuthenticationError: 401 Unauthorized"),
                "ok",
            ]
        )

        with patch("time.sleep"):
            result = llm._call_with_retry(mock_func, model="gpt-4o-mini", api_key="sk-primary")

        assert result == "ok"
        # The retried call must carry the backup profile's credentials.
        assert mock_func.call_count == 2
        second_call_kwargs = mock_func.call_args_list[1].kwargs
        assert second_call_kwargs["api_key"] == "sk-backup"
        assert second_call_kwargs["base_url"] == "https://backup.example.com/v1"
        assert second_call_kwargs["model"] == "backup-model"

    def test_retry_call_backup_credentials_do_not_leak_to_instance(self):
        """Even after a rotated retry, self.* stays on the initial profile."""
        llm, _ = _make_llm_with_profiles()
        llm._max_retries = 2
        llm._retry_delay = 0.01

        mock_func = Mock(
            side_effect=[
                Exception("AuthenticationError: 401 Unauthorized"),
                "ok",
            ]
        )

        with patch("time.sleep"):
            llm._call_with_retry(mock_func, model="gpt-4o-mini", api_key="sk-primary")

        assert llm.api_key == "sk-primary"
        assert llm.base_url is None
        assert llm.model == "gpt-4o-mini"


class TestFailoverBookkeepingIsPerCall:
    """Concurrent calls must not corrupt each other's failover bookkeeping.

    A rotation in one call must not move the shared ``_current_profile`` that a
    second in-flight call reads for its own ``mark_failure``/``mark_success``.
    """

    def test_rotation_does_not_mutate_shared_current_profile(self):
        """A failure-driven rotation leaves ``self._current_profile`` intact."""
        llm, _ = _make_llm_with_profiles()
        llm._max_retries = 2
        llm._retry_delay = 0.01
        initial_profile = llm._current_profile

        mock_func = Mock(
            side_effect=[
                Exception("AuthenticationError: 401 Unauthorized"),
                "ok",
            ]
        )

        with patch("time.sleep"):
            llm._call_with_retry(mock_func, model="gpt-4o-mini", api_key="sk-primary")

        # The shared pointer still references the initial profile: rotation was
        # a per-call local, so a concurrent call would not observe the switch.
        assert llm._current_profile is initial_profile
        assert llm._current_profile.name == "primary"

    def test_success_marks_the_call_local_profile_after_rotation(self):
        """mark_success targets the rotated profile that served the call."""
        llm, manager = _make_llm_with_profiles()
        llm._max_retries = 2
        llm._retry_delay = 0.01
        # Spy without replacing behaviour: the real health tracking must still
        # run so get_next_profile() rotates to the backup.
        manager.mark_success = Mock(wraps=manager.mark_success)
        manager.mark_failure = Mock(wraps=manager.mark_failure)

        mock_func = Mock(
            side_effect=[
                Exception("AuthenticationError: 401 Unauthorized"),
                "ok",
            ]
        )

        with patch("time.sleep"):
            llm._call_with_retry(mock_func, model="gpt-4o-mini", api_key="sk-primary")

        # Failure marked the primary; success marked the rotated backup, not
        # whatever the shared pointer happened to be.
        assert manager.mark_failure.call_args_list[0].args[0].name == "primary"
        assert manager.mark_success.call_args.args[0].name == "backup"


class TestTokenTrackingFollowsServingModel:
    """Token usage is attributed to the model that actually served the call."""

    def test_tracking_uses_response_model_not_shared_profile(self):
        """A rotated call tracks the serving model from the response."""
        llm, _ = _make_llm_with_profiles()
        response = Mock(model="backup-model")
        assert llm._response_model_for_tracking(response) == "backup-model"

    def test_tracking_falls_back_to_self_model(self):
        """Responses without a model fall back to the instance model."""
        llm, _ = _make_llm_with_profiles()
        response = Mock(spec=[])  # no ``model`` attribute
        assert llm._response_model_for_tracking(response) == llm.model


@pytest.mark.parametrize("primary_url", ["https://primary.example.com/v1", None])
@pytest.mark.parametrize("mode", ["chat", "achat", "stream", "astream", "events"])
def test_the_responses_route_follows_a_rotated_profile(monkeypatch, mode, primary_url):
    """litellm.responses() routes on api_base, so key and address change together."""
    import litellm

    class Refused(Exception):
        status_code = 429

    def answer(**params):
        sent.append((params["api_key"], params.get("api_base")))
        if params["api_key"] == "sk-primary":
            raise Refused("rate limit exceeded")
        response = {"id": "r", "output": [{"type": "message", "content": [{"type": "output_text", "text": "hello"}]}]}
        events = [{"type": "response.output_text.delta", "delta": "hello"},
                  {"type": "response.completed", "response": response}]
        return events if params.get("stream") else response

    async def aanswer(**params):
        result = answer(**params)

        async def events():
            for event in result:
                yield event

        return events() if params.get("stream") else result

    monkeypatch.setattr(litellm, "responses", answer)
    monkeypatch.setattr(litellm, "aresponses", aanswer)
    sent, manager = [], FailoverManager()
    for priority, (name, url) in enumerate({"primary": primary_url, "backup": "https://backup.example.com/v1"}.items()):
        manager.add_profile(AuthProfile(name=name, provider="openai", api_key=f"sk-{name}", base_url=url, priority=priority))
    llm = LLM(model="openai/gpt-4o-mini", failover_manager=manager)
    llm._retry_delay = 0.01
    options = dict(verbose=False, stream=mode in ("stream", "astream"))
    if mode == "events":
        reply = "".join(llm.get_response_stream("hi", verbose=False))
    elif mode in ("achat", "astream"):
        reply = asyncio.run(llm.get_response_async("hi", **options))
    else:
        reply = llm.get_response("hi", **options)
    assert reply == "hello"
    assert sent == [("sk-primary", primary_url), ("sk-backup", "https://backup.example.com/v1")]


@pytest.mark.parametrize("stored", [False, True], ids=["plain", "server_side_conversation"])
@pytest.mark.parametrize("mode", ["stream", "astream", "events"])
def test_a_refused_stream_is_repeated_on_the_profile_that_refused_it(monkeypatch, mode, stored):
    """The backup answers without streaming; the primary, still rate limited, is not asked again."""
    import litellm

    class Refused(Exception):
        def __init__(self, status, message):
            super().__init__(message)
            self.status_code = status

    def answer(**params):
        sent.append((params["api_key"], params["model"], params.get("api_base"), bool(params.get("stream"))))
        if params["api_key"] == "sk-primary":
            raise Refused(429, "rate limit exceeded")
        if params.get("stream"):
            raise Refused(400, "Your organization must be verified to stream this model.")
        return {"id": "r", "status": "completed",
                "output": [{"type": "message", "content": [{"type": "output_text", "text": "hello"}]}]}

    async def aanswer(**params):
        return answer(**params)

    monkeypatch.setattr(litellm, "responses", answer)
    monkeypatch.setattr(litellm, "aresponses", aanswer)
    sent, succeeded, manager = [], [], FailoverManager()
    url = "https://backup.example.com/v1"
    manager.add_profile(AuthProfile(name="primary", provider="openai", api_key="sk-primary", priority=0))
    manager.add_profile(AuthProfile(name="backup", provider="openai", api_key="sk-backup", base_url=url,
                                    model="openai/gpt-4.1-mini", priority=1))
    monkeypatch.setattr(manager, "mark_success", lambda profile: succeeded.append(profile.name))
    llm = LLM(model="openai/gpt-4o-mini", failover_manager=manager, server_side_conversation=stored)
    llm._retry_delay = 0.01
    if mode == "events":
        reply = "".join(llm.get_response_stream("hi", verbose=False))
    elif mode == "astream":
        reply = asyncio.run(llm.get_response_async("hi", verbose=False, stream=True))
    else:
        reply = llm.get_response("hi", verbose=False, stream=True)
    assert reply == "hello"
    primary_model = sent[0][1]
    assert sent == [("sk-primary", primary_model, None, True),
                    ("sk-backup", "openai/gpt-4.1-mini", url, True),
                    ("sk-backup", "openai/gpt-4.1-mini", url, False)]
    assert succeeded == ["backup"]
