"""
Tests for VisionAgent - TDD approach.

Tests written BEFORE implementation to define expected behavior.
"""

from unittest.mock import Mock

import pytest


class TestVisionAgentInit:
    """Test VisionAgent initialization."""
    
    def test_import_vision_agent(self):
        """VisionAgent should be importable from praisonaiagents."""
        from praisonaiagents import VisionAgent
        assert VisionAgent is not None
    
    def test_import_vision_config(self):
        """VisionConfig should be importable."""
        from praisonaiagents import VisionConfig
        assert VisionConfig is not None
    
    def test_default_initialization(self):
        """VisionAgent should initialize with defaults."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent()
        assert agent.name == "VisionAgent"
        assert agent.llm is not None
    
    def test_custom_name(self):
        """VisionAgent should accept custom name."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(name="MyVision")
        assert agent.name == "MyVision"
    
    def test_custom_model(self):
        """VisionAgent should accept custom model."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(llm="gpt-4o")
        assert "gpt-4o" in agent.llm
    
    def test_model_alias(self):
        """VisionAgent should accept model= as alias for llm=."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(model="gpt-4o-mini")
        assert "gpt-4o-mini" in agent.llm


class TestVisionConfig:
    """Test VisionConfig dataclass."""
    
    def test_default_config(self):
        """VisionConfig should have sensible defaults."""
        from praisonaiagents.agent.vision_agent import VisionConfig
        config = VisionConfig()
        assert config.detail == "auto"
        assert config.max_tokens == 4096
        assert config.timeout == 60
    
    def test_custom_config(self):
        """VisionConfig should accept custom values."""
        from praisonaiagents.agent.vision_agent import VisionConfig
        config = VisionConfig(detail="high", max_tokens=8192)
        assert config.detail == "high"
        assert config.max_tokens == 8192
    
    def test_config_to_dict(self):
        """VisionConfig should convert to dict."""
        from praisonaiagents.agent.vision_agent import VisionConfig
        config = VisionConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert "detail" in d


class TestVisionAgentAnalyze:
    """Test VisionAgent.analyze() method."""
    
    def test_analyze_with_url(self):
        """analyze() should work with image URL."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(verbose=False)
        
        # Mock the litellm property after initialization
        mock_litellm = Mock()
        mock_litellm.completion.return_value = Mock(
            choices=[Mock(message=Mock(content="A cat sitting on a couch"))]
        )
        agent._litellm = mock_litellm
        
        result = agent.analyze("https://example.com/cat.jpg")
        
        assert result is not None
        assert isinstance(result, str)
        assert result == "A cat sitting on a couch"
    
    def test_analyze_with_prompt(self):
        """analyze() should accept custom prompt."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(verbose=False)
        
        mock_litellm = Mock()
        mock_litellm.completion.return_value = Mock(
            choices=[Mock(message=Mock(content="3 cats"))]
        )
        agent._litellm = mock_litellm
        
        result = agent.analyze(
            "https://example.com/cats.jpg",
            prompt="How many cats are in this image?"
        )
        
        assert result is not None
        assert result == "3 cats"


class TestVisionAgentDescribe:
    """Test VisionAgent.describe() method."""
    
    def test_describe_image(self):
        """describe() should return detailed description."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(verbose=False)
        
        mock_litellm = Mock()
        mock_litellm.completion.return_value = Mock(
            choices=[Mock(message=Mock(content="A detailed description..."))]
        )
        agent._litellm = mock_litellm
        
        result = agent.describe("https://example.com/image.jpg")
        
        assert result is not None
        assert isinstance(result, str)


class TestVisionAgentCompare:
    """Test VisionAgent.compare() method."""
    
    def test_compare_two_images(self):
        """compare() should compare multiple images."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(verbose=False)
        
        mock_litellm = Mock()
        mock_litellm.completion.return_value = Mock(
            choices=[Mock(message=Mock(content="The images differ in..."))]
        )
        agent._litellm = mock_litellm
        
        result = agent.compare([
            "https://example.com/image1.jpg",
            "https://example.com/image2.jpg"
        ])
        
        assert result is not None


class TestVisionAgentExtractText:
    """Test VisionAgent.extract_text() method."""
    
    def test_extract_text_from_image(self):
        """extract_text() should extract text from image."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(verbose=False)
        
        mock_litellm = Mock()
        mock_litellm.completion.return_value = Mock(
            choices=[Mock(message=Mock(content="Hello World"))]
        )
        agent._litellm = mock_litellm
        
        result = agent.extract_text("https://example.com/text.jpg")
        
        assert result is not None
        assert isinstance(result, str)


class TestVisionAgentAsync:
    """Test async methods of VisionAgent."""
    
    def test_aanalyze_exists(self):
        """aanalyze() should exist as async method."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(verbose=False)
        
        # Should have async method
        assert hasattr(agent, 'aanalyze')
        assert callable(agent.aanalyze)


class TestVisionAgentLazyLoading:
    """Test lazy loading behavior."""
    
    def test_litellm_not_imported_at_init(self):
        """litellm should not be imported until needed."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent()
        
        # _litellm should be None until first use
        assert agent._litellm is None
    
    def test_console_lazy_loaded(self):
        """Rich console should be lazy loaded."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent()
        
        # _console should be None until first use
        assert agent._console is None


class TestVisionAgentConfigResolution:
    """Test configuration resolution (Precedence Ladder)."""
    
    def test_bool_config(self):
        """vision=True should use defaults."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(vision=True)
        assert agent._vision_config is not None
    
    def test_dict_config(self):
        """vision=dict should create VisionConfig."""
        from praisonaiagents import VisionAgent
        agent = VisionAgent(vision={"detail": "high"})
        assert agent._vision_config.detail == "high"
    
    def test_config_instance(self):
        """vision=VisionConfig should use directly."""
        from praisonaiagents.agent.vision_agent import VisionConfig
        from praisonaiagents import VisionAgent
        
        config = VisionConfig(detail="low", max_tokens=2048)
        agent = VisionAgent(vision=config)
        assert agent._vision_config.detail == "low"
        assert agent._vision_config.max_tokens == 2048


class TestVisionAgentRequest:
    """The request that reaches litellm, for the default and for other models."""

    @staticmethod
    def _send(agent, method="analyze", **kwargs):
        import asyncio
        from types import SimpleNamespace
        sent = {}
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

        async def acompletion(**params):
            sent.update(params)
            return reply

        def completion(**params):
            sent.update(params)
            return reply

        agent._litellm = SimpleNamespace(completion=completion, acompletion=acompletion)
        image = "https://example.com/a.jpg"
        result = getattr(agent, method)([image, image] if "compare" in method else image, **kwargs)
        if asyncio.iscoroutine(result):
            result = asyncio.run(result)
        assert result == "ok"
        sent.pop("messages")
        return sent

    @pytest.mark.parametrize("method", ["analyze", "compare", "aanalyze", "acompare"])
    def test_default_model_request_fits_gpt_6_luna(self, method, monkeypatch):
        from praisonaiagents.agent.vision_agent import VisionAgent
        monkeypatch.delenv("PRAISONAI_VISION_MODEL", raising=False)
        assert self._send(VisionAgent(verbose=False), method) == {
            "model": "openai/gpt-6-luna",
            "max_completion_tokens": 4096,
            "reasoning_effort": "none",
            "allowed_openai_params": ["reasoning_effort"],
            # LiteLLM 1.101.0 without its online model list refuses a temperature.
            "drop_params": True,
        }

    def test_requested_reasoning_effort_is_kept(self):
        from praisonaiagents.agent.vision_agent import VisionAgent
        sent = self._send(VisionAgent(verbose=False), model="openai/gpt-6-luna", reasoning_effort="high")
        assert sent["reasoning_effort"] == "high"
        assert sent["max_completion_tokens"] == 4096

    @pytest.mark.parametrize("model", ["gpt-4o", "azure/gpt-4o-mini", "gemini/gemini-3.8-flash", "openai/local-vlm"])
    def test_other_models_get_the_same_request_as_before(self, model):
        from praisonaiagents.agent.vision_agent import VisionAgent
        agent = VisionAgent(llm=model, base_url="http://localhost:9/v1", api_key="k", verbose=False)
        assert self._send(agent, temperature=0.2) == {
            "model": model, "api_key": "k", "api_base": "http://localhost:9/v1",
            "max_tokens": 4096, "temperature": 0.2,
        }
