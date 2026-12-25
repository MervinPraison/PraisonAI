"""
Unit tests for VideoAgent class.

Tests all 5 operations (generate, status, content, list, remix) with mocked LiteLLM responses.
"""
import pytest
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


# ─────────────────────────────────────────────────────────────────────────────
# Mock VideoObject for testing
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MockVideoObject:
    """Mock video object matching LiteLLM's VideoObject structure."""
    id: str = "video_test123"
    object: str = "video"
    status: str = "queued"
    created_at: int = 1705500000
    completed_at: Optional[int] = None
    expires_at: Optional[int] = None
    error: Optional[Dict] = None
    progress: int = 0
    remixed_from_video_id: Optional[str] = None
    seconds: str = "8"
    size: str = "1280x720"
    model: str = "sora-2"
    usage: Dict[str, Any] = field(default_factory=lambda: {"duration_seconds": 8.0})


# ─────────────────────────────────────────────────────────────────────────────
# VideoAgent Import and Class Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestVideoAgentImport:
    """Test that VideoAgent can be imported correctly."""
    
    def test_import_from_praisonaiagents(self):
        """Test import from main package."""
        from praisonaiagents import VideoAgent, VideoConfig
        assert VideoAgent is not None
        assert VideoConfig is not None
    
    def test_import_from_agent_module(self):
        """Test import from agent submodule."""
        from praisonaiagents.agent import VideoAgent, VideoConfig
        assert VideoAgent is not None
        assert VideoConfig is not None
    
    def test_import_direct(self):
        """Test direct import from video_agent module."""
        from praisonaiagents.agent.video_agent import VideoAgent, VideoConfig
        assert VideoAgent is not None
        assert VideoConfig is not None


class TestVideoAgentInit:
    """Test VideoAgent initialization."""
    
    def test_default_initialization(self):
        """Test default initialization."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent()
        assert agent.name == "VideoAgent"
        assert agent.llm == "vertex_ai/veo-3.1-fast-generate-001"
        assert agent.verbose == True
    
    def test_with_llm_parameter(self):
        """Test initialization with llm parameter."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="gemini/veo-3.1-generate-preview")
        assert agent.llm == "gemini/veo-3.1-generate-preview"
    
    def test_with_model_alias(self):
        """Test initialization with model= alias for llm=."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(model="azure/sora-2")
        assert agent.llm == "azure/sora-2"
    
    def test_passing_both_llm_and_model_is_refused(self):
        """llm= and model= are one parameter; passing both is ambiguous."""
        import pytest
        from praisonaiagents import VideoAgent

        with pytest.raises(TypeError, match="both llm= and model="):
            VideoAgent(llm="openai/sora-2-pro", model="openai/sora-2")
    
    def test_with_name_and_instructions(self):
        """Test initialization with custom name and instructions."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(
            name="MyVideoAgent",
            instructions="Generate creative videos",
            llm="openai/sora-2"
        )
        assert agent.name == "MyVideoAgent"
        assert agent.instructions == "Generate creative videos"


class TestVideoConfig:
    """Test VideoConfig dataclass."""
    
    def test_default_values(self):
        """Test default VideoConfig values."""
        from praisonaiagents import VideoConfig
        
        config = VideoConfig()
        assert config.seconds == "8"
        assert config.size is None
        assert config.input_reference is None
        assert config.timeout == 600
        assert config.poll_interval == 10
        assert config.max_wait_time == 600
    
    def test_custom_values(self):
        """Test VideoConfig with custom values."""
        from praisonaiagents import VideoConfig
        
        config = VideoConfig(
            seconds="16",
            size="720x1280",
            timeout=900,
            poll_interval=5
        )
        assert config.seconds == "16"
        assert config.size == "720x1280"
        assert config.timeout == 900
        assert config.poll_interval == 5
    
    def test_to_dict(self):
        """Test VideoConfig.to_dict() method."""
        from praisonaiagents import VideoConfig
        
        config = VideoConfig(seconds="8", size="1280x720")
        d = config.to_dict()
        
        assert d["seconds"] == "8"
        assert d["size"] == "1280x720"
        assert "timeout" in d


class TestVideoConfigPrecedenceLadder:
    """Test Precedence Ladder for video configuration."""
    
    def test_bool_true_uses_defaults(self):
        """Test video=True uses default config."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(video=True)
        assert agent._video_config.seconds == "8"
    
    def test_bool_false_uses_defaults(self):
        """Test video=False still provides config."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(video=False)
        assert agent._video_config is not None
    
    def test_dict_configuration(self):
        """Test video=dict configuration."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(video={"seconds": "16", "size": "720x1280"})
        assert agent._video_config.seconds == "16"
        assert agent._video_config.size == "720x1280"
    
    def test_config_instance(self):
        """Test video=VideoConfig() instance."""
        from praisonaiagents import VideoAgent, VideoConfig
        
        config = VideoConfig(seconds="10", size="1920x1080")
        agent = VideoAgent(video=config)
        assert agent._video_config.seconds == "10"
        assert agent._video_config.size == "1920x1080"


# ─────────────────────────────────────────────────────────────────────────────
# Mock-based Operation Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestVideoAgentOperations:
    """Test VideoAgent operations with mocked LiteLLM."""
    
    @pytest.fixture
    def mock_video_module(self):
        """Create mock video module."""
        mock_response = MockVideoObject()
        return {
            "video_generation": Mock(return_value=mock_response),
            "avideo_generation": Mock(return_value=mock_response),
            "video_status": Mock(return_value=MockVideoObject(status="completed")),
            "avideo_status": Mock(return_value=MockVideoObject(status="completed")),
            "video_content": Mock(return_value=b"fake_video_bytes"),
            "avideo_content": Mock(return_value=b"fake_video_bytes"),
            "video_list": Mock(return_value=[mock_response]),
            "avideo_list": Mock(return_value=[mock_response]),
            "video_remix": Mock(return_value=mock_response),
            "avideo_remix": Mock(return_value=mock_response),
        }
    
    @pytest.fixture
    def agent_with_mocks(self, mock_video_module):
        """Create VideoAgent with mocked video module."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="openai/sora-2", verbose=False)
        agent._litellm_video = mock_video_module
        return agent
    
    def test_generate_basic(self, agent_with_mocks, mock_video_module):
        """Test basic video generation."""
        result = agent_with_mocks.generate("A cat playing with yarn")
        
        assert result.id == "video_test123"
        assert result.status == "queued"
        mock_video_module["video_generation"].assert_called_once()
    
    def test_generate_with_params(self, agent_with_mocks, mock_video_module):
        """Test video generation with parameters."""
        result = agent_with_mocks.generate(
            prompt="A sunset over the ocean",
            seconds="16",
            size="720x1280"
        )
        
        call_kwargs = mock_video_module["video_generation"].call_args.kwargs
        assert call_kwargs["prompt"] == "A sunset over the ocean"
        assert call_kwargs["seconds"] == "16"
        assert call_kwargs["size"] == "720x1280"
    
    def test_status(self, agent_with_mocks, mock_video_module):
        """Test status check."""
        result = agent_with_mocks.status("video_test123")
        
        assert result.status == "completed"
        mock_video_module["video_status"].assert_called_once_with(video_id="video_test123")
    
    def test_content(self, agent_with_mocks, mock_video_module):
        """Test content download."""
        result = agent_with_mocks.content("video_test123")
        
        assert result == b"fake_video_bytes"
        mock_video_module["video_content"].assert_called_once_with(video_id="video_test123")
    
    def test_list(self, agent_with_mocks, mock_video_module):
        """Test list videos."""
        result = agent_with_mocks.list()
        
        assert len(result) == 1
        assert result[0].id == "video_test123"
        mock_video_module["video_list"].assert_called_once()
    
    def test_remix(self, agent_with_mocks, mock_video_module):
        """Test video remix."""
        result = agent_with_mocks.remix("video_test123", "Make it more dramatic")
        
        assert result.id == "video_test123"
        mock_video_module["video_remix"].assert_called_once_with(
            video_id="video_test123",
            prompt="Make it more dramatic"
        )


class TestVideoAgentConvenienceMethods:
    """Test convenience methods (start, run, wait_for_completion)."""
    
    @pytest.fixture
    def agent_with_immediate_completion(self):
        """Create agent that immediately returns completed status."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="openai/sora-2", verbose=False)
        
        # Mock video module
        initial_video = MockVideoObject(status="processing")
        completed_video = MockVideoObject(status="completed")
        
        agent._litellm_video = {
            "video_generation": Mock(return_value=initial_video),
            "avideo_generation": Mock(return_value=initial_video),
            "video_status": Mock(return_value=completed_video),
            "avideo_status": Mock(return_value=completed_video),
            "video_content": Mock(return_value=b"video_bytes_here"),
            "avideo_content": Mock(return_value=b"video_bytes_here"),
            "video_list": Mock(return_value=[]),
            "avideo_list": Mock(return_value=[]),
            "video_remix": Mock(return_value=initial_video),
            "avideo_remix": Mock(return_value=initial_video),
        }
        return agent
    
    def test_run_returns_immediately(self, agent_with_immediate_completion):
        """Test run() returns immediately without waiting."""
        result = agent_with_immediate_completion.run("A test prompt")
        
        assert result.status == "processing"  # Initial status
    
    def test_start_without_wait(self, agent_with_immediate_completion):
        """Test start(wait=False) returns immediately."""
        result = agent_with_immediate_completion.start("A test prompt", wait=False)
        
        assert result.status == "processing"
    
    def test_start_with_wait(self, agent_with_immediate_completion):
        """Test start(wait=True) waits for completion."""
        result = agent_with_immediate_completion.start("A test prompt", wait=True)
        
        assert result.status == "completed"


class TestVideoAgentProviders:
    """Test provider-specific configurations."""
    
    def test_openai_provider(self):
        """Test OpenAI Sora-2 configuration."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="openai/sora-2")
        assert "sora" in agent.llm
    
    def test_azure_provider(self):
        """Test Azure configuration."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="azure/sora-2")
        assert "azure" in agent.llm
    
    def test_gemini_provider(self):
        """Test Gemini Veo configuration."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="gemini/veo-3.1-generate-preview")
        assert "veo" in agent.llm
    
    def test_vertex_ai_provider(self):
        """Test Vertex AI configuration."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="vertex_ai/veo-3.1-generate-001")
        assert "vertex_ai" in agent.llm
    
    def test_runwayml_provider(self):
        """Test RunwayML configuration."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="runwayml/gen4_turbo")
        assert "runwayml" in agent.llm

    def test_openrouter_provider(self):
        """Test OpenRouter configuration keeps the openrouter/ prefix."""
        from praisonaiagents import VideoAgent

        agent = VideoAgent(llm="openrouter/google/veo-3.1")
        assert agent.llm == "openrouter/google/veo-3.1"


class TestVideoAgentOpenRouterHeaders:
    """OpenRouter attribution headers are added only for openrouter/ models."""

    def test_openrouter_default_headers(self, monkeypatch):
        from praisonaiagents import VideoAgent

        monkeypatch.delenv("OPENROUTER_REFERER", raising=False)
        monkeypatch.delenv("OPENROUTER_APP_TITLE", raising=False)
        agent = VideoAgent(llm="openrouter/google/veo-3.1", verbose=False)
        params = agent._get_model_params()
        assert params["extra_headers"]["HTTP-Referer"] == "https://praison.ai"
        assert params["extra_headers"]["X-Title"] == "PraisonAI"

    def test_openrouter_headers_env_override(self, monkeypatch):
        from praisonaiagents import VideoAgent

        monkeypatch.setenv("OPENROUTER_REFERER", "https://example.com")
        monkeypatch.setenv("OPENROUTER_APP_TITLE", "MyApp")
        agent = VideoAgent(llm="openrouter/kling/kling-3.0-std", verbose=False)
        params = agent._get_model_params()
        assert params["extra_headers"]["HTTP-Referer"] == "https://example.com"
        assert params["extra_headers"]["X-Title"] == "MyApp"

    def test_non_openrouter_has_no_headers(self):
        from praisonaiagents import VideoAgent

        agent = VideoAgent(llm="openai/sora-2", verbose=False)
        params = agent._get_model_params()
        assert "extra_headers" not in params

    def test_openrouter_generate_forwards_headers_and_body_fields(self, monkeypatch):
        """Contract test: generate() forwards the openrouter/ model, attribution
        headers, and provider body fields straight into LiteLLM's video route."""
        from praisonaiagents import VideoAgent

        monkeypatch.delenv("OPENROUTER_REFERER", raising=False)
        monkeypatch.delenv("OPENROUTER_APP_TITLE", raising=False)

        captured = {}

        def fake_video_generation(**kwargs):
            captured.update(kwargs)
            return MockVideoObject()

        agent = VideoAgent(llm="openrouter/google/veo-3.1", verbose=False)
        agent._litellm_video = {"video_generation": fake_video_generation}

        agent.generate(
            "A serene mountain landscape",
            duration=6,
            resolution="720p",
            generate_audio=False,
        )

        assert captured["model"] == "openrouter/google/veo-3.1"
        assert captured["prompt"] == "A serene mountain landscape"
        assert captured["extra_headers"]["HTTP-Referer"] == "https://praison.ai"
        assert captured["extra_headers"]["X-Title"] == "PraisonAI"
        assert captured["duration"] == 6
        assert captured["resolution"] == "720p"
        assert captured["generate_audio"] is False

    def test_openrouter_litellm_routes_provider(self):
        """LiteLLM strips the openrouter/ prefix and routes to the openrouter provider."""
        litellm = pytest.importorskip("litellm")
        model, provider, _, _ = litellm.get_llm_provider(model="openrouter/google/veo-3.1")
        assert provider == "openrouter"
        assert model == "google/veo-3.1"


class TestVideoAgentConnection:
    """The agent's key and endpoint reach every call about its video."""

    CONNECTION = {"api_key": "agent-key", "api_base": "https://videos.example/v1"}

    def _agent(self, llm="azure/sora-2", **options):
        pytest.importorskip("litellm")
        from unittest.mock import AsyncMock
        from praisonaiagents import VideoAgent

        agent = VideoAgent(llm=llm, verbose=False, **options)
        done = MockVideoObject(status="completed")
        results = {"generation": done, "status": done, "content": b"mp4", "list": [], "remix": done}
        agent._litellm_video = {
            **{f"video_{name}": Mock(return_value=value) for name, value in results.items()},
            **{f"avideo_{name}": AsyncMock(return_value=value) for name, value in results.items()},
        }
        return agent

    @staticmethod
    def _video_id(provider):
        from litellm.types.videos.utils import encode_video_id_with_provider
        return encode_video_id_with_provider("video_1", provider, "some-model")

    @pytest.mark.parametrize("options", [
        {"api_key": "agent-key", "base_url": "https://videos.example/v1"},
        {"video": {"api_key": "agent-key", "api_base": "https://videos.example/v1"}},
    ])
    async def test_sync_and_async_calls_use_the_agent_connection(self, options, tmp_path):
        agent = self._agent(**options)
        output = str(tmp_path / "video.mp4")
        agent.start("a cat", output=output)
        agent.list()
        agent.remix("video_1", "darker")
        await agent.astart("a cat", output=output)
        await agent.alist()
        await agent.aremix("video_1", "darker")

        for name, call in agent._litellm_video.items():
            sent = call.call_args.kwargs
            assert {key: sent.get(key) for key in self.CONNECTION} == self.CONNECTION, name
            if not name.endswith("generation"):
                assert sent["custom_llm_provider"] == "azure", name

    def test_key_is_not_sent_to_another_provider(self):
        agent = self._agent(api_key="agent-key")
        agent.status(self._video_id("runwayml"))
        agent.list(custom_llm_provider="openai")
        for name in ("video_status", "video_list"):
            assert "api_key" not in agent._litellm_video[name].call_args.kwargs

        agent.status(self._video_id("azure"))
        assert agent._litellm_video["video_status"].call_args.kwargs["api_key"] == "agent-key"

    def test_a_model_without_a_known_provider_still_works(self):
        agent = self._agent(llm="my-own-video-model", api_key="agent-key")
        agent.status("video_1", custom_llm_provider="openai")
        assert agent._litellm_video["video_status"].call_args.kwargs == {
            "video_id": "video_1", "custom_llm_provider": "openai"}

    def test_a_connection_named_in_the_call_wins(self):
        agent = self._agent(api_key="agent-key")
        agent.content("video_1", api_key="call-key")
        assert agent._litellm_video["video_content"].call_args.kwargs["api_key"] == "call-key"


class TestVideoAgentUnsupportedBackend:
    """Regression tests for issue #5342.

    Providers such as xAI Grok Imagine are listed in LiteLLM's chat/cost
    catalogue but have no video-generation backend. generate()/agenerate()
    must turn LiteLLM's opaque 'not supported' provider error into a clear,
    actionable ValueError naming models that do have a video route.
    """

    def _raising_module(self):
        def raise_unsupported(**kwargs):
            raise RuntimeError(
                "XaiException - video generation is not supported for xai"
            )
        return {"video_generation": raise_unsupported}

    def test_generate_unsupported_backend_raises_valueerror(self):
        from praisonaiagents import VideoAgent

        agent = VideoAgent(llm="xai/grok-imagine-video-1.5", verbose=False)
        agent._litellm_video = self._raising_module()

        with pytest.raises(ValueError, match="no LiteLLM video-generation backend"):
            agent.generate("short test clip")

    def test_error_message_lists_supported_models(self):
        from praisonaiagents import VideoAgent

        agent = VideoAgent(llm="xai/grok-imagine-video-1.5", verbose=False)
        agent._litellm_video = self._raising_module()

        with pytest.raises(ValueError) as exc_info:
            agent.generate("short test clip")
        message = str(exc_info.value)
        assert "xai/grok-imagine-video-1.5" in message
        assert "vertex_ai/veo-3.1-fast-generate-001" in message

    def test_missing_google_package_names_the_install(self):
        """LiteLLM only says "No module named 'google'" for the Vertex AI default."""
        from praisonaiagents import VideoAgent
        from praisonaiagents.errors import PraisonAIError

        def raise_missing(**kwargs):
            raise RuntimeError("APIConnectionError: No module named 'google'")

        agent = VideoAgent(verbose=False)
        agent._litellm_video = {"video_generation": raise_missing}

        with pytest.raises(ImportError, match="pip install google-auth") as raised:
            agent.generate("short test clip")
        assert isinstance(raised.value, PraisonAIError)

    def test_other_google_package_is_not_called_a_sign_in_problem(self):
        from praisonaiagents.agent.video_agent import google_setup_error

        assert google_setup_error(RuntimeError("No module named 'googleapiclient'")) is None

    def test_unrelated_error_is_not_masked(self):
        """A normal provider error (e.g. auth) must propagate unchanged."""
        from praisonaiagents import VideoAgent

        def raise_auth(**kwargs):
            raise RuntimeError("AuthenticationError: API_KEY_INVALID")

        agent = VideoAgent(llm="gemini/veo-3.1-lite-generate-preview", verbose=False)
        agent._litellm_video = {"video_generation": raise_auth}

        with pytest.raises(RuntimeError, match="API_KEY_INVALID"):
            agent.generate("test")

    def test_working_backend_bad_request_is_not_masked(self):
        """A working backend rejecting a bad request must propagate unchanged.

        Greptile P1: an error like "video size is not supported" from a real
        video backend must NOT be turned into a "no video-generation backend"
        ValueError — the caller should fix the request, not switch models.
        """
        from praisonaiagents import VideoAgent

        def raise_bad_size(**kwargs):
            raise RuntimeError("BadRequestError: video size is not supported")

        agent = VideoAgent(llm="openai/sora-2", verbose=False)
        agent._litellm_video = {"video_generation": raise_bad_size}

        with pytest.raises(RuntimeError, match="video size is not supported"):
            agent.generate("test")

    @pytest.mark.asyncio
    async def test_agenerate_unsupported_backend_raises_valueerror(self):
        from praisonaiagents import VideoAgent

        async def raise_unsupported(**kwargs):
            raise RuntimeError(
                "XaiException - video generation is not supported for xai"
            )

        agent = VideoAgent(llm="xai/grok-imagine-video-1.5", verbose=False)
        agent._litellm_video = {"avideo_generation": raise_unsupported}

        with pytest.raises(ValueError, match="no LiteLLM video-generation backend"):
            await agent.agenerate("short test clip")


# ─────────────────────────────────────────────────────────────────────────────
# Async Tests
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestVideoAgentAsync:
    """Test async operations."""
    
    @pytest.fixture
    def async_agent(self):
        """Create agent with async mocks."""
        from praisonaiagents import VideoAgent
        
        agent = VideoAgent(llm="openai/sora-2", verbose=False)
        
        mock_response = MockVideoObject()
        completed_response = MockVideoObject(status="completed")
        
        async def async_generate(*args, **kwargs):
            return mock_response
        
        async def async_status(*args, **kwargs):
            return completed_response
        
        async def async_content(*args, **kwargs):
            return b"async_video_bytes"
        
        async def async_list(*args, **kwargs):
            return [mock_response]
        
        async def async_remix(*args, **kwargs):
            return mock_response
        
        agent._litellm_video = {
            "video_generation": Mock(return_value=mock_response),
            "avideo_generation": async_generate,
            "video_status": Mock(return_value=completed_response),
            "avideo_status": async_status,
            "video_content": Mock(return_value=b"video_bytes"),
            "avideo_content": async_content,
            "video_list": Mock(return_value=[]),
            "avideo_list": async_list,
            "video_remix": Mock(return_value=mock_response),
            "avideo_remix": async_remix,
        }
        return agent
    
    async def test_agenerate(self, async_agent):
        """Test async generation."""
        result = await async_agent.agenerate("Async test prompt")
        assert result.id == "video_test123"
    
    async def test_astatus(self, async_agent):
        """Test async status."""
        result = await async_agent.astatus("video_test123")
        assert result.status == "completed"
    
    async def test_acontent(self, async_agent):
        """Test async content download."""
        result = await async_agent.acontent("video_test123")
        assert result == b"async_video_bytes"
    
    async def test_alist(self, async_agent):
        """Test async list."""
        result = await async_agent.alist()
        assert len(result) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
