"""
Unit tests for PraisonAI Capabilities Module.

Tests the LiteLLM endpoint parity capabilities.
"""

import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch, MagicMock

import pytest


class TestAudioCapabilities:
    """Tests for audio transcription and speech capabilities."""
    
    def test_transcription_result_dataclass(self):
        """Test TranscriptionResult dataclass."""
        from praisonai.capabilities.audio import TranscriptionResult
        
        result = TranscriptionResult(
            text="Hello world",
            duration=5.0,
            language="en",
            model="whisper-1"
        )
        
        assert result.text == "Hello world"
        assert result.duration == 5.0
        assert result.language == "en"
        assert result.model == "whisper-1"
    
    def test_speech_result_dataclass(self):
        """Test SpeechResult dataclass."""
        from praisonai.capabilities.audio import SpeechResult
        
        result = SpeechResult(
            audio=b"audio_bytes",
            content_type="audio/mp3",
            model="tts-1"
        )
        
        assert result.audio == b"audio_bytes"
        assert result.content_type == "audio/mp3"
        assert result.model == "tts-1"
    
    @patch('litellm.transcription')
    def test_transcribe_function(self, mock_transcription):
        """Test transcribe function calls litellm correctly."""
        from praisonai.capabilities.audio import transcribe
        
        mock_response = Mock()
        mock_response.text = "Transcribed text"
        mock_response.duration = 10.0
        mock_transcription.return_value = mock_response
        
        with patch('builtins.open', MagicMock()):
            result = transcribe("test.mp3", model="whisper-1")
        
        assert result.text == "Transcribed text"
        mock_transcription.assert_called_once()
    
    @pytest.mark.parametrize("use_async", [False, True])
    @pytest.mark.parametrize("model, sent", [
        ("gpt-transcribe", {"languages": ["en"]}),
        ("openai/gpt-transcribe", {"languages": ["en"]}),
        ("whisper-1", {"language": "en", "temperature": 0.0}),
        ("deepgram/nova-2", {"language": "en", "temperature": 0.0}),
    ])
    def test_transcribe_sends_the_language_field_of_the_model(self, use_async, model, sent):
        import asyncio
        from praisonai.capabilities.audio import atranscribe, transcribe

        with patch('litellm.transcription', return_value=Mock(text="hi")) as sync_call, \
                patch('litellm.atranscription', new=AsyncMock(return_value=Mock(text="hi"))) as async_call:
            if use_async:
                asyncio.run(atranscribe(b"audio", model=model, language="en"))
            else:
                transcribe(b"audio", model=model, language="en")

        kwargs = (async_call if use_async else sync_call).call_args.kwargs
        assert {k: kwargs[k] for k in ("language", "languages", "temperature") if k in kwargs} == sent

    @patch('litellm.speech')
    def test_speech_function(self, mock_speech):
        """Test speech function calls litellm correctly."""
        from praisonai.capabilities.audio import speech
        
        mock_response = Mock()
        mock_response.content = b"audio_content"
        mock_speech.return_value = mock_response
        
        result = speech("Hello world", model="tts-1", voice="alloy")
        
        assert result.audio == b"audio_content"
        mock_speech.assert_called_once()


class TestImagesCapabilities:
    """Tests for image generation and editing capabilities."""
    
    def test_image_result_dataclass(self):
        """Test ImageResult dataclass."""
        from praisonai.capabilities.images import ImageResult
        
        result = ImageResult(
            url="https://example.com/image.png",
            model="dall-e-3"
        )
        
        assert result.url == "https://example.com/image.png"
        assert result.model == "dall-e-3"
    
    @patch('litellm.image_generation')
    def test_image_generate_function(self, mock_image_generation):
        """Test image_generate function."""
        from praisonai.capabilities.images import image_generate
        
        mock_item = Mock()
        mock_item.url = "https://example.com/image.png"
        mock_item.b64_json = None
        mock_item.revised_prompt = "A beautiful sunset"
        
        mock_response = Mock()
        mock_response.data = [mock_item]
        mock_image_generation.return_value = mock_response
        
        results = image_generate("A sunset", model="dall-e-3")
        
        assert len(results) == 1
        assert results[0].url == "https://example.com/image.png"

    @patch('litellm.image_generation')
    def test_image_generate_drops_response_format_for_gpt_image(self, mock_image_generation):
        """response_format must NOT be forwarded to gpt-image-* (they reject it).

        Regression for #5339: LiteLLM's drop_params does not strip
        response_format for these models, so the wrapper must omit it itself.
        drop_params is still scoped for any other unsupported params.
        """
        from praisonai.capabilities.images import image_generate

        mock_response = Mock()
        mock_response.data = []
        mock_image_generation.return_value = mock_response

        image_generate("green pixel", model="gpt-image-2.5-flare")

        captured = mock_image_generation.call_args.kwargs
        assert 'response_format' not in captured
        assert captured.get('drop_params') is True
        # Prefixed with openai/ when LiteLLM's model map does not list it.
        assert captured['model'] in ("gpt-image-2.5-flare", "openai/gpt-image-2.5-flare")
        assert captured['prompt'] == "green pixel"

    @patch('litellm.image_generation')
    def test_image_generate_drops_response_format_for_dalle3(self, mock_image_generation):
        """response_format must NOT be forwarded to the current dall-e-3 route.

        Regression for #5339: OpenAI's dall-e-3 images endpoint returns HTTP 400
        'Unknown parameter: response_format'.
        """
        from praisonai.capabilities.images import image_generate

        mock_response = Mock()
        mock_response.data = []
        mock_image_generation.return_value = mock_response

        image_generate("green pixel", model="dall-e-3")

        captured = mock_image_generation.call_args.kwargs
        assert 'response_format' not in captured

    @patch('litellm.image_generation')
    def test_image_generate_keeps_response_format_for_dalle2(self, mock_image_generation):
        """dall-e-2 still accepts response_format, so it must be preserved."""
        from praisonai.capabilities.images import image_generate

        mock_response = Mock()
        mock_response.data = []
        mock_image_generation.return_value = mock_response

        image_generate("green pixel", model="dall-e-2", response_format="b64_json")

        captured = mock_image_generation.call_args.kwargs
        assert captured.get('response_format') == "b64_json"

    @patch('litellm.image_generation')
    def test_image_generate_respects_explicit_drop_params(self, mock_image_generation):
        """An explicit drop_params override must be preserved."""
        from praisonai.capabilities.images import image_generate

        mock_response = Mock()
        mock_response.data = []
        mock_image_generation.return_value = mock_response

        image_generate("green pixel", model="dall-e-3", drop_params=False)

        captured = mock_image_generation.call_args.kwargs
        assert captured.get('drop_params') is False

    @patch('litellm.image_generation')
    def test_image_generate_default_model_is_not_retired(self, mock_image_generation):
        """dall-e-2/3 were retired 2026-05-12; the default must be a GPT image model (#6259)."""
        from praisonai.capabilities.images import image_generate

        mock_image_generation.return_value = Mock(data=[])
        image_generate("x")

        captured = mock_image_generation.call_args.kwargs
        # Prefixed with openai/ when LiteLLM's model map does not list it.
        assert captured['model'] in ("gpt-image-2.5-flare", "openai/gpt-image-2.5-flare")
        assert 'quality' not in captured  # "standard" is not a valid gpt-image quality

    @patch('litellm.image_generation')
    def test_image_generate_forwards_quality_and_images_26_params(self, mock_image_generation):
        """quality must reach gpt-image models, not only dall-e-3 (#6259)."""
        from praisonai.capabilities.images import image_generate

        mock_image_generation.return_value = Mock(data=[])
        params = {"frame_count": 4, "frame_duration_ms": 100, "complexity": "low",
                  "output_format": "gif"}
        image_generate("x", model="gpt-image-2.6-flare", quality="low", **params)

        captured = mock_image_generation.call_args.kwargs
        assert captured['quality'] == "low"
        assert params.items() <= captured.items()

    def test_image_generate_images_26_params_reach_the_wire(self):
        """Real LiteLLM, fake HTTP: params must be in the request body, not just in
        the kwargs handed to litellm (drop_params=True could strip them silently)."""
        import json
        httpx = pytest.importorskip("httpx")
        openai = pytest.importorskip("openai")
        pytest.importorskip("litellm")
        from praisonai.capabilities.images import image_generate

        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "AA=="}]})

        client = openai.OpenAI(api_key="sk-test",
                               http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        params = {"quality": "low", "frame_count": 4, "frame_duration_ms": 100, "complexity": "low"}
        results = image_generate("x", model="gpt-image-2.6-flare", api_key="sk-test",
                                 client=client, **params)

        assert results[0].b64_json == "AA=="
        assert params.items() <= bodies[0].items()
        assert "response_format" not in bodies[0]

    def test_aimage_generate_bare_new_model_reaches_the_wire(self):
        """aimage_generation resolves the provider from the model name alone, so a
        bare name missing from LiteLLM's model map must still reach OpenAI."""
        import asyncio
        import json
        httpx = pytest.importorskip("httpx")
        openai = pytest.importorskip("openai")
        pytest.importorskip("litellm")
        from praisonai.capabilities.images import aimage_generate

        bodies = []

        def handler(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "AA=="}]})

        client = openai.AsyncOpenAI(api_key="sk-test",
                                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        results = asyncio.run(aimage_generate("x", model="gpt-image-2.6-flare",
                                              api_key="sk-test", client=client))

        assert results[0].b64_json == "AA=="
        assert results[0].model == "gpt-image-2.6-flare"
        assert bodies[0]["model"] == "gpt-image-2.6-flare"

    @patch('litellm.aimage_generation')
    def test_aimage_generate_forwards_quality(self, mock_aimage_generation):
        import asyncio
        from praisonai.capabilities.images import aimage_generate

        async def fake(**kw):
            return Mock(data=[])
        mock_aimage_generation.side_effect = fake
        asyncio.run(aimage_generate("x", model="gpt-image-2.5-flare", quality="low"))
        assert mock_aimage_generation.call_args.kwargs['quality'] == "low"

    @patch('litellm.image_edit')
    def test_image_edit_rejects_markup(self, mock_image_edit):
        """markup is never uploaded as a file by LiteLLM, so fail loudly (#6259)."""
        from praisonai.capabilities.images import image_edit

        with pytest.raises(ValueError, match="markup"):
            image_edit(b"img", "make it blue", model="gpt-image-2.5-flare", markup=b"m")
        mock_image_edit.assert_not_called()

    @patch('litellm.image_edit')
    def test_image_edit_drops_response_format_for_gpt_image(self, mock_image_edit):
        """image_edit must also drop response_format for gpt-image-* and scope drop_params."""
        from praisonai.capabilities.images import image_edit

        mock_response = Mock()
        mock_response.data = []
        mock_image_edit.return_value = mock_response

        image_edit(b"imgbytes", "make it blue", model="gpt-image-2.5-flare")

        captured = mock_image_edit.call_args.kwargs
        assert 'response_format' not in captured
        assert captured.get('drop_params') is True


class TestFilesCapabilities:
    """Tests for file management capabilities."""
    
    def test_file_result_dataclass(self):
        """Test FileResult dataclass."""
        from praisonai.capabilities.files import FileResult
        
        result = FileResult(
            id="file-abc123",
            filename="data.jsonl",
            purpose="batch"
        )
        
        assert result.id == "file-abc123"
        assert result.filename == "data.jsonl"
        assert result.purpose == "batch"
    
    @patch('litellm.create_file')
    def test_file_create_function(self, mock_create_file):
        """Test file_create function."""
        from praisonai.capabilities.files import file_create
        
        mock_response = Mock()
        mock_response.id = "file-abc123"
        mock_response.object = "file"
        mock_response.bytes = 1024
        mock_response.filename = "test.jsonl"
        mock_response.purpose = "batch"
        mock_response.status = "processed"
        mock_response.created_at = 1234567890
        mock_create_file.return_value = mock_response
        
        with patch('builtins.open', MagicMock()):
            result = file_create("test.jsonl", purpose="batch")
        
        assert result.id == "file-abc123"


class TestEmbeddingsCapabilities:
    """Tests for embedding capabilities."""
    
    def test_embedding_result_dataclass(self):
        """Test EmbeddingResult dataclass."""
        from praisonai.capabilities.embeddings import EmbeddingResult
        
        result = EmbeddingResult(
            embeddings=[[0.1, 0.2, 0.3]],
            model="text-embedding-3-small"
        )
        
        assert len(result.embeddings) == 1
        assert len(result.embeddings[0]) == 3
    
    @patch('litellm.embedding')
    def test_embed_function(self, mock_embedding):
        """Test embed function."""
        from praisonai.capabilities.embeddings import embed
        
        mock_item = Mock()
        mock_item.embedding = [0.1, 0.2, 0.3]
        
        mock_usage = Mock()
        mock_usage.prompt_tokens = 10
        mock_usage.total_tokens = 10
        
        mock_response = Mock()
        mock_response.data = [mock_item]
        mock_response.usage = mock_usage
        mock_embedding.return_value = mock_response
        
        result = embed("Hello world")
        
        assert len(result.embeddings) == 1
        assert result.embeddings[0] == [0.1, 0.2, 0.3]


class TestRerankCapabilities:
    """Tests for rerank capabilities."""
    
    def test_rerank_result_dataclass(self):
        """Test RerankResult dataclass."""
        from praisonai.capabilities.rerank import RerankResult
        
        result = RerankResult(
            results=[{"index": 0, "relevance_score": 0.95}],
            model="cohere/rerank-english-v3.0"
        )
        
        assert len(result.results) == 1
        assert result.results[0]["relevance_score"] == 0.95
    
    @patch('litellm.rerank')
    def test_rerank_function(self, mock_rerank):
        """Test rerank function."""
        from praisonai.capabilities.rerank import rerank
        
        mock_item = Mock()
        mock_item.index = 0
        mock_item.relevance_score = 0.95
        
        mock_response = Mock()
        mock_response.results = [mock_item]
        mock_rerank.return_value = mock_response
        
        result = rerank("What is AI?", ["AI is...", "ML is..."])
        
        assert len(result.results) == 1

    @pytest.mark.parametrize("return_documents", [True, False])
    @pytest.mark.parametrize("asynchronous", [False, True])
    def test_rerank_keeps_index_score_and_document(self, monkeypatch, asynchronous, return_documents):
        """LiteLLM's response holds dicts, not objects."""
        import asyncio
        import litellm
        from litellm.types.rerank import RerankResponse
        from praisonai.capabilities.rerank import arerank, rerank

        best = {"index": 2, "relevance_score": 0.9, "document": {"text": "c"}}
        response = RerankResponse(results=[best, {"index": 0, "relevance_score": 0.1}])

        async def answer(**kwargs):
            return response

        monkeypatch.setattr(litellm, "rerank", lambda **kwargs: response)
        monkeypatch.setattr(litellm, "arerank", answer)
        options = {"query": "q", "documents": ["a", "b", "c"], "return_documents": return_documents}
        result = asyncio.run(arerank(**options)) if asynchronous else rerank(**options)

        if not return_documents:
            best = {"index": 2, "relevance_score": 0.9}
        assert result.results == [best, {"index": 0, "relevance_score": 0.1}]

    def test_rerank_without_results(self, monkeypatch):
        import litellm
        from litellm.types.rerank import RerankResponse
        from praisonai.capabilities.rerank import rerank

        monkeypatch.setattr(litellm, "rerank", lambda **kwargs: RerankResponse(results=None))
        assert rerank("q", ["a"]).results == []


class TestModerationsCapabilities:
    """Tests for moderation capabilities."""
    
    def test_moderation_result_dataclass(self):
        """Test ModerationResult dataclass."""
        from praisonai.capabilities.moderations import ModerationResult
        
        result = ModerationResult(
            flagged=False,
            categories={"hate": False},
            category_scores={"hate": 0.01}
        )
        
        assert result.flagged is False
        assert result.categories["hate"] is False
    
    @patch('litellm.moderation')
    def test_moderate_function(self, mock_moderation):
        """Test moderate function."""
        from praisonai.capabilities.moderations import moderate
        
        mock_item = Mock()
        mock_item.flagged = False
        mock_item.categories = Mock()
        mock_item.category_scores = Mock()
        
        mock_response = Mock()
        mock_response.results = [mock_item]
        mock_moderation.return_value = mock_response
        
        results = moderate("Hello world")
        
        assert len(results) == 1
        assert results[0].flagged is False


class TestOCRCapabilities:
    """Tests for OCR capabilities."""
    
    def test_ocr_result_dataclass(self):
        """Test OCRResult dataclass."""
        from praisonai.capabilities.ocr import OCRResult
        
        result = OCRResult(
            text="Extracted text",
            model="mistral/mistral-ocr-latest"
        )
        
        assert result.text == "Extracted text"
        assert result.model == "mistral/mistral-ocr-latest"


class TestBatchesCapabilities:
    """Tests for batch processing capabilities."""
    
    def test_batch_result_dataclass(self):
        """Test BatchResult dataclass."""
        from praisonai.capabilities.batches import BatchResult
        
        result = BatchResult(
            id="batch-abc123",
            status="in_progress",
            endpoint="/v1/chat/completions"
        )
        
        assert result.id == "batch-abc123"
        assert result.status == "in_progress"


class TestVectorStoresCapabilities:
    """Tests for vector store capabilities."""
    
    def test_vector_store_result_dataclass(self):
        """Test VectorStoreResult dataclass."""
        from praisonai.capabilities.vector_stores import VectorStoreResult
        
        result = VectorStoreResult(
            id="vs-abc123",
            name="my-store",
            status="completed"
        )
        
        assert result.id == "vs-abc123"
        assert result.name == "my-store"


class TestAssistantsCapabilities:
    """Tests for assistants capabilities."""
    
    def test_assistant_result_dataclass(self):
        """Test AssistantResult dataclass."""
        from praisonai.capabilities.assistants import AssistantResult
        
        result = AssistantResult(
            id="asst-abc123",
            name="Math Tutor",
            model="gpt-4o-mini"
        )
        
        assert result.id == "asst-abc123"
        assert result.name == "Math Tutor"


class TestFineTuningCapabilities:
    """Tests for fine-tuning capabilities."""
    
    def test_fine_tuning_result_dataclass(self):
        """Test FineTuningResult dataclass."""
        from praisonai.capabilities.fine_tuning import FineTuningResult
        
        result = FineTuningResult(
            id="ftjob-abc123",
            status="running",
            model="gpt-4o-mini"
        )
        
        assert result.id == "ftjob-abc123"
        assert result.status == "running"


class TestPassthroughCapabilities:
    """Tests for passthrough capabilities."""
    
    def test_passthrough_result_dataclass(self):
        """Test PassthroughResult dataclass."""
        from praisonai.capabilities.passthrough import PassthroughResult
        
        result = PassthroughResult(
            data={"key": "value"},
            status_code=200
        )
        
        assert result.data == {"key": "value"}
        assert result.status_code == 200


class TestResponsesCapabilities:
    """Tests for responses capabilities."""
    
    def test_response_result_dataclass(self):
        """Test ResponseResult dataclass."""
        from praisonai.capabilities.responses import ResponseResult
        
        result = ResponseResult(
            id="resp-abc123",
            status="completed",
            model="gpt-4o-mini"
        )
        
        assert result.id == "resp-abc123"
        assert result.status == "completed"


class TestContainersCapabilities:
    """Tests for container capabilities."""
    
    def test_container_result_dataclass(self):
        """Test ContainerResult dataclass."""
        from praisonai.capabilities.containers import ContainerResult
        
        result = ContainerResult(
            id="container-abc123",
            status="created",
            image="python:3.11"
        )
        
        assert result.id == "container-abc123"
        assert result.image == "python:3.11"


class TestSearchCapabilities:
    """Tests for search capabilities."""
    
    def test_search_result_dataclass(self):
        """Test SearchResult dataclass."""
        from praisonai.capabilities.search import SearchResult
        
        result = SearchResult(
            results=[{"title": "Test", "url": "https://example.com"}],
            query="test query"
        )
        
        assert len(result.results) == 1
        assert result.query == "test query"


class TestA2ACapabilities:
    """Tests for A2A capabilities."""
    
    def test_a2a_result_dataclass(self):
        """Test A2AResult dataclass."""
        from praisonai.capabilities.a2a import A2AResult
        
        result = A2AResult(
            id="a2a-abc123",
            status="sent",
            target_agent="data-analyst"
        )
        
        assert result.id == "a2a-abc123"
        assert result.target_agent == "data-analyst"


class TestVideoDefaultModelParity:
    """Regression tests: video-generation default model must stay canonical.

    Guards against cross-surface default drift (issue #5172): the wrapper
    ``video_generate`` / ``avideo_generate`` defaults must match the canonical
    ``VideoAgent.DEFAULT_MODEL`` (``vertex_ai/veo-3.1-fast-generate-001``).
    """

    def test_canonical_default_is_a_model_still_served(self):
        """VideoAgent.DEFAULT_MODEL is the single source of truth."""
        from praisonaiagents.agent.video_agent import VideoAgent
        assert VideoAgent.DEFAULT_MODEL == "vertex_ai/veo-3.1-fast-generate-001"

    def test_video_generate_default_matches_canonical(self):
        """Sync wrapper default matches VideoAgent.DEFAULT_MODEL."""
        from praisonaiagents.agent.video_agent import VideoAgent
        from unittest.mock import patch
        from praisonai.capabilities.videos import video_generate
        with patch("litellm.video_generation") as generate:
            result = video_generate("a cat")
        assert generate.call_args.kwargs["model"] == VideoAgent.DEFAULT_MODEL
        assert result.model == VideoAgent.DEFAULT_MODEL

    def test_avideo_generate_default_matches_canonical(self):
        """Async wrapper default matches VideoAgent.DEFAULT_MODEL."""
        from praisonaiagents.agent.video_agent import VideoAgent
        import asyncio
        from unittest.mock import AsyncMock, patch
        from praisonai.capabilities.videos import avideo_generate
        with patch("litellm.avideo_generation", new_callable=AsyncMock) as generate:
            result = asyncio.run(avideo_generate("a cat"))
        assert generate.call_args.kwargs["model"] == VideoAgent.DEFAULT_MODEL
        assert generate.call_args.kwargs["seconds"] == "4"
        assert result.model == VideoAgent.DEFAULT_MODEL

    @pytest.mark.parametrize("options, duration", [
        ([], 4),
        (["-m", "vertex_ai/veo-3.1-fast-generate-001"], None),
    ])
    def test_videos_command_default_matches_canonical(self, options, duration):
        """``praisonai videos`` sends VideoAgent.DEFAULT_MODEL when no model is named."""
        from unittest.mock import MagicMock, patch
        from praisonaiagents.agent.video_agent import VideoAgent
        from praisonai_code.cli.features import capabilities
        generate = MagicMock()
        with patch.object(capabilities, "_cap", return_value=generate):
            assert capabilities.CapabilitiesHandler.handle_videos(None, ["a cat", *options]) == 0
        assert generate.call_args.kwargs["model"] == VideoAgent.DEFAULT_MODEL
        assert generate.call_args.kwargs["duration"] == duration

    @pytest.mark.parametrize("options, seconds", [
        ([], "4"),
        (["-m", "azure/sora-2"], None),
    ])
    def test_videos_command_output_saves_the_finished_video(self, options, seconds, tmp_path, capsys):
        """``--output`` was read and never used: the video was billed and lost."""
        from types import SimpleNamespace
        from unittest.mock import patch
        from praisonai_code.cli.features.capabilities import CapabilitiesHandler
        output = tmp_path / "cat.mp4"
        job = SimpleNamespace(id="video_1", status="queued")
        done = SimpleNamespace(id="video_1", status="completed")
        with patch("litellm.videos.video_generation", return_value=job) as generate, \
             patch("litellm.videos.video_status", return_value=done), \
             patch("litellm.videos.video_content", return_value=b"mp4"):
            assert CapabilitiesHandler.handle_videos(None, ["a cat", *options, "-o", str(output)]) == 0
        assert output.read_bytes() == b"mp4"
        assert generate.call_args.kwargs.get("seconds") == seconds
        assert "video_1" in capsys.readouterr().out

    def test_videos_command_checks_the_output_before_the_video_is_billed(self, tmp_path):
        from unittest.mock import patch
        from praisonai_code.cli.features.capabilities import CapabilitiesHandler
        with patch("litellm.videos.video_generation") as generate:
            assert CapabilitiesHandler.handle_videos(None, ["a cat", "-o", str(tmp_path / "no" / "cat.mp4")]) == 1
            protected = tmp_path / "cat.mp4"
            protected.write_bytes(b"old")
            with patch("os.access", side_effect=lambda path, mode: str(path) != str(protected)):
                assert CapabilitiesHandler.handle_videos(None, ["a cat", "-o", str(protected)]) == 1
        generate.assert_not_called()

    @pytest.mark.parametrize("error, code", [
        (TimeoutError("not ready"), 1),
        (KeyboardInterrupt(), 130),
    ])
    def test_videos_command_can_fetch_a_slow_video_later(self, error, code, tmp_path, capsys):
        """The video was billed when the wait ended, and no command could fetch it."""
        import shlex
        from types import SimpleNamespace
        from unittest.mock import patch
        from praisonaiagents import VideoAgent
        from praisonai_code.cli.features.capabilities import CapabilitiesHandler
        output = tmp_path / "my cat.mp4"
        job = SimpleNamespace(id="video_1", status="queued")
        done = SimpleNamespace(id="video_1", status="completed")
        with patch("litellm.videos.video_generation", return_value=job) as generate, \
             patch.object(VideoAgent, "wait_for_completion", side_effect=error):
            assert CapabilitiesHandler.handle_videos(None, ["a cat", "-m", "azure/sora-2", "-o", str(output)]) == code
        generate.assert_called_once()
        command = capsys.readouterr().out.strip().splitlines()[-1]
        assert shlex.split(command) == [
            "praisonai", "videos", "--id", "video_1", "--model", "azure/sora-2", f"--output={output}"]

        with patch("litellm.videos.video_generation") as generate, \
             patch("litellm.videos.video_status", return_value=done) as status, \
             patch("litellm.videos.video_content", return_value=b"mp4"):
            assert CapabilitiesHandler.handle_videos(None, shlex.split(command)[2:]) == 0
        generate.assert_not_called()
        assert status.call_args.kwargs["video_id"] == "video_1"
        assert output.read_bytes() == b"mp4"

    @pytest.mark.parametrize("argv", [[], ["a cat", "--id", "video_1", "-o", "x.mp4"], ["a cat", "--id", "", "-o", "x.mp4"], ["--id", "video_1"]])
    def test_videos_command_refuses_unclear_options(self, argv):
        from unittest.mock import patch
        from praisonai_code.cli.features.capabilities import CapabilitiesHandler
        with patch("litellm.videos.video_generation") as generate, \
             patch("litellm.videos.video_status") as status:
            assert CapabilitiesHandler.handle_videos(None, argv) == 1
        generate.assert_not_called()
        status.assert_not_called()

    def test_videos_command_without_output_says_how_to_save_that_video(self, capsys):
        from types import SimpleNamespace
        from unittest.mock import patch
        from praisonai_code.cli.features.capabilities import CapabilitiesHandler
        job = SimpleNamespace(id="video_1", status="queued", url=None)
        with patch("litellm.video_generation", return_value=job):
            assert CapabilitiesHandler.handle_videos(None, ["a cat", "-m", "azure/sora-2"]) == 0
        assert "praisonai videos --id video_1 --model azure/sora-2 --output=video.mp4" in capsys.readouterr().out

    def test_videos_command_reports_a_failed_video(self, tmp_path, capsys):
        from types import SimpleNamespace
        from unittest.mock import patch
        from praisonai_code.cli.features.capabilities import CapabilitiesHandler
        output = tmp_path / "cat.mp4"
        failed = SimpleNamespace(id="video_1", status="failed", error="blocked by the provider")
        with patch("litellm.videos.video_generation", return_value=failed), \
             patch("litellm.videos.video_status", return_value=failed):
            assert CapabilitiesHandler.handle_videos(None, ["a cat", "-o", str(output)]) == 1
        assert "blocked by the provider" in capsys.readouterr().out
        assert not output.exists()

    @pytest.mark.parametrize("options, seconds", [
        ({}, "4"),
        ({"duration": 6}, "6"),
        ({"seconds": "8"}, "8"),
        ({"model": "azure/sora-2"}, None),
        ({"model": "vertex_ai/veo-3.1-fast-generate-001"}, None),
    ])
    def test_default_model_keeps_four_seconds(self, options, seconds):
        """Veo bills 8 seconds when no length is sent; Sora 2 made 4."""
        from unittest.mock import patch
        from praisonai.capabilities.videos import video_generate
        with patch("litellm.video_generation") as generate:
            video_generate("a cat", **options)
        assert generate.call_args.kwargs.get("seconds") == seconds

    def test_missing_google_package_names_the_install(self):
        """The Vertex AI default needs google-auth; say so instead of "No module"."""
        from unittest.mock import patch
        from praisonai.capabilities.videos import video_generate
        with patch("litellm.video_generation", side_effect=RuntimeError("No module named 'google'")):
            with pytest.raises(ImportError, match="pip install google-auth"):
                video_generate("a cat")


class TestCapabilitiesModuleImports:
    """Tests for capabilities module lazy loading."""
    
    def test_lazy_import_transcribe(self):
        """Test lazy import of transcribe."""
        from praisonai.capabilities import transcribe
        assert callable(transcribe)
    
    def test_lazy_import_speech(self):
        """Test lazy import of speech."""
        from praisonai.capabilities import speech
        assert callable(speech)
    
    def test_lazy_import_image_generate(self):
        """Test lazy import of image_generate."""
        from praisonai.capabilities import image_generate
        assert callable(image_generate)
    
    def test_lazy_import_embed(self):
        """Test lazy import of embed."""
        from praisonai.capabilities import embed
        assert callable(embed)
    
    def test_lazy_import_rerank(self):
        """Test lazy import of rerank."""
        from praisonai.capabilities.rerank import rerank
        assert callable(rerank)
    
    def test_lazy_import_moderate(self):
        """Test lazy import of moderate."""
        from praisonai.capabilities import moderate
        assert callable(moderate)
    
    def test_lazy_import_ocr(self):
        """Test lazy import of ocr."""
        from praisonai.capabilities.ocr import ocr
        assert callable(ocr)


class TestCLICapabilitiesHandler:
    """Tests for CLI capabilities handler."""
    
    @pytest.mark.parametrize("command, model", [
        (["videos", "a cat", "--model", "azure/sora-2"], "azure/sora-2"),
        (["videos", "a cat", "--model=azure/sora-2"], "azure/sora-2"),
        (["videos", "a cat", "-m", "azure/sora-2"], "azure/sora-2"),
        (["videos", "a cat", "--model", "first", "-m", "second"], "second"),
        (["completions", "hi", "--model", "azure/my-model"], "azure/my-model"),
        (["moderate", "--model", "azure/my-moderation", "--", "some text"], "azure/my-moderation"),
        (["images", "generate", "a cat", "--model", "azure/my-image"], "azure/my-image"),
        (["images", "edit", "in.png", "make it red", "--model", "azure/my-image"], "azure/my-image"),
    ])
    def test_named_model_reaches_the_command(self, monkeypatch, command, model):
        """The main parser also has --model and must not keep the value to itself."""
        from unittest.mock import MagicMock
        from praisonai.cli.legacy.dispatch import argparse_builder
        from praisonai_code.cli.features import capabilities
        from praisonai_code.cli.legacy.praison_ai import PraisonAI

        call = MagicMock()
        monkeypatch.setattr(capabilities, "_cap", lambda *_: call)
        monkeypatch.setattr("sys.argv", ["praisonai", *command])
        # Under pytest the parser is given no arguments: let it read sys.argv.
        build = argparse_builder.build_argument_parser
        monkeypatch.setattr(argparse_builder, "build_argument_parser", lambda _: build(False))
        with pytest.raises(SystemExit):
            PraisonAI().parse_args()
        assert call.call_args.kwargs["model"] == model
        assert not any("--model" in str(value) for value in call.call_args.kwargs.values())

    def test_handler_exists(self):
        """Test CapabilitiesHandler can be imported."""
        from praisonai.cli.features import CapabilitiesHandler
        assert hasattr(CapabilitiesHandler, 'handle_audio')
        assert hasattr(CapabilitiesHandler, 'handle_images')
        assert hasattr(CapabilitiesHandler, 'handle_files')
        assert hasattr(CapabilitiesHandler, 'handle_embed')
        assert hasattr(CapabilitiesHandler, 'handle_rerank')
        assert hasattr(CapabilitiesHandler, 'handle_moderate')
        assert hasattr(CapabilitiesHandler, 'handle_ocr')
        assert hasattr(CapabilitiesHandler, 'handle_batches')
        assert hasattr(CapabilitiesHandler, 'handle_vector_stores')
        assert hasattr(CapabilitiesHandler, 'handle_assistants')
        assert hasattr(CapabilitiesHandler, 'handle_fine_tuning')
    
    def test_new_handlers_exist(self):
        """Test new capability handlers exist."""
        from praisonai.cli.features import CapabilitiesHandler
        assert hasattr(CapabilitiesHandler, 'handle_completions')
        assert hasattr(CapabilitiesHandler, 'handle_messages')
        assert hasattr(CapabilitiesHandler, 'handle_guardrails')
        assert hasattr(CapabilitiesHandler, 'handle_rag')
        assert hasattr(CapabilitiesHandler, 'handle_realtime')
        assert hasattr(CapabilitiesHandler, 'handle_videos')
        assert hasattr(CapabilitiesHandler, 'handle_a2a')
        assert hasattr(CapabilitiesHandler, 'handle_containers')
        assert hasattr(CapabilitiesHandler, 'handle_passthrough')
        assert hasattr(CapabilitiesHandler, 'handle_responses')
        assert hasattr(CapabilitiesHandler, 'handle_search')


class TestNewCapabilities:
    """Tests for new capability modules."""
    
    def test_completion_result_dataclass(self):
        """Test CompletionResult dataclass."""
        from praisonai.capabilities.completions import CompletionResult
        
        result = CompletionResult(
            id="chatcmpl-abc123",
            content="Hello world",
            model="gpt-4o-mini"
        )
        
        assert result.id == "chatcmpl-abc123"
        assert result.content == "Hello world"
    
    def test_message_result_dataclass(self):
        """Test MessageResult dataclass."""
        from praisonai.capabilities.messages import MessageResult
        
        result = MessageResult(
            id="msg-abc123",
            content=[{"type": "text", "text": "Hello"}],
            model="claude-3-5-sonnet-20241022"
        )
        
        assert result.id == "msg-abc123"
        assert len(result.content) == 1
    
    @pytest.mark.offline
    @pytest.mark.asyncio
    async def test_messages_create_routes_sonnet_55(self, monkeypatch):
        import json
        import httpx
        import litellm
        from praisonai.capabilities.messages import amessages_create, messages_create

        # Force the same route selection as a model map missing this model.
        monkeypatch.setattr(litellm, "anthropic_models", [])
        requests = []

        def reply(request):
            body = json.loads(request.content)
            requests.append((str(request.url), body))
            return httpx.Response(200, request=request, json={
                "id": "msg_fixture", "model": body["model"], "type": "message",
                "role": "assistant", "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 9, "output_tokens": 3},
            })

        async def async_reply(client, request, **kwargs):
            return reply(request)

        monkeypatch.setattr(httpx.Client, "send", lambda client, request, **kwargs: reply(request))
        monkeypatch.setattr(httpx.AsyncClient, "send", async_reply)
        options = {
            "messages": [{"role": "user", "content": "Hello"}],
            "api_base": "https://fixture.invalid",
            "api_key": "fixture-key",
        }
        assert messages_create(**options).content == [{"type": "text", "text": "hello"}]
        assert (await amessages_create(**options)).content == [{"type": "text", "text": "hello"}]

        assert len(requests) == 2
        for url, body in requests:
            assert url == "https://fixture.invalid/v1/messages"
            assert body["model"] == "claude-sonnet-5-5"
            assert not {"temperature", "top_p", "top_k"}.intersection(body)

    def test_messages_create_preserves_sampling_for_another_model(self):
        from unittest.mock import MagicMock, patch
        from praisonai.capabilities.messages import messages_create

        litellm = MagicMock()
        with patch.dict("sys.modules", {"litellm": litellm}):
            messages_create(
                [{"role": "user", "content": "Hello"}],
                model="claude-sonnet-4-6",
                temperature=0.3,
                top_p=0.8,
            )

        request = litellm.completion.call_args.kwargs
        assert request["model"] == "claude-sonnet-4-6"
        assert request["temperature"] == 0.3
        assert request["top_p"] == 0.8

    @pytest.mark.parametrize("sampling", [{"temperature": 0.5}, {"top_p": 0.8}, {"top_k": 5}])
    def test_messages_create_rejects_unsupported_sonnet_55_sampling(self, sampling):
        from unittest.mock import MagicMock, patch
        from praisonai.capabilities.messages import messages_create
        from praisonaiagents.errors import ValidationError

        litellm = MagicMock()
        with patch.dict("sys.modules", {"litellm": litellm}):
            with pytest.raises(ValidationError, match="does not support sampling"):
                messages_create([{"role": "user", "content": "Hello"}], **sampling)

        litellm.completion.assert_not_called()

    def test_guardrail_result_dataclass(self):
        """Test GuardrailResult dataclass."""
        from praisonai.capabilities.guardrails import GuardrailResult
        
        result = GuardrailResult(
            passed=True,
            original_content="Test content"
        )
        
        assert result.passed is True
    
    def test_rag_result_dataclass(self):
        """Test RAGResult dataclass."""
        from praisonai.capabilities.rag import RAGResult
        
        result = RAGResult(
            answer="The answer is 42",
            sources=[{"text": "Source 1"}]
        )
        
        assert result.answer == "The answer is 42"
    
    def test_realtime_session_dataclass(self):
        """Test RealtimeSession dataclass."""
        from praisonai.capabilities.realtime import RealtimeSession
        
        session = RealtimeSession(
            id="realtime-abc123",
            status="created",
            model="gpt-4o-realtime-preview"
        )
        
        assert session.id == "realtime-abc123"

    def test_realtime_connect_defaults_to_gpt_realtime(self):
        """Default model must be the GA (non-deprecated) gpt-realtime-2.1 id."""
        from praisonai.capabilities.realtime import realtime_connect

        session = realtime_connect(api_base="wss://api.openai.com")

        assert session.model == "gpt-realtime-2.1"
        assert "model=gpt-realtime-2.1" in session.url

    def test_arealtime_connect_defaults_to_gpt_realtime(self):
        """Async default model must match the sync GA gpt-realtime-2.1 id."""
        import asyncio

        from praisonai.capabilities.realtime import arealtime_connect

        session = asyncio.run(arealtime_connect(api_base="wss://api.openai.com"))

        assert session.model == "gpt-realtime-2.1"
        assert "model=gpt-realtime-2.1" in session.url

    def test_mcp_result_dataclass(self):
        """Test MCPResult dataclass."""
        from praisonai.capabilities.mcp import MCPResult
        
        result = MCPResult(
            tools=[{"name": "read_file"}],
            server_name="npx"
        )
        
        assert len(result.tools) == 1
    
    def test_vector_store_file_result_dataclass(self):
        """Test VectorStoreFileResult dataclass."""
        from praisonai.capabilities.vector_store_files import VectorStoreFileResult
        
        result = VectorStoreFileResult(
            id="vsfile-abc123",
            vector_store_id="vs-xyz789"
        )
        
        assert result.id == "vsfile-abc123"
    
    def test_container_file_result_dataclass(self):
        """Test ContainerFileResult dataclass."""
        from praisonai.capabilities.container_files import ContainerFileResult
        
        result = ContainerFileResult(
            path="/app/output.txt",
            container_id="container-abc123"
        )
        
        assert result.path == "/app/output.txt"


class TestCapabilityImports:
    """Test all new capability imports work."""
    
    def test_import_completions(self):
        """Test completions module imports."""
        from praisonai.capabilities import chat_completion, achat_completion
        assert callable(chat_completion)
        assert callable(achat_completion)
    
    def test_import_messages(self):
        """Test messages module imports."""
        from praisonai.capabilities import messages_create, count_tokens
        assert callable(messages_create)
        assert callable(count_tokens)
    
    def test_import_guardrails(self):
        """Test guardrails module imports."""
        from praisonai.capabilities import apply_guardrail
        assert callable(apply_guardrail)
    
    def test_import_rag(self):
        """Test rag module imports."""
        from praisonai.capabilities import rag_query
        assert callable(rag_query)
    
    def test_import_realtime(self):
        """Test realtime module imports."""
        from praisonai.capabilities import realtime_connect
        assert callable(realtime_connect)
    
    def test_import_mcp(self):
        """Test mcp module imports."""
        from praisonai.capabilities import mcp_list_tools
        assert callable(mcp_list_tools)
    
    def test_import_vector_store_files(self):
        """Test vector_store_files module imports."""
        from praisonai.capabilities import vector_store_file_create
        assert callable(vector_store_file_create)
    
    def test_import_container_files(self):
        """Test container_files module imports."""
        from praisonai.capabilities import container_file_read
        assert callable(container_file_read)

    def test_unimplemented_container_stubs_not_advertised(self):
        """Backend-less container stubs stay importable but are not in __all__."""
        import praisonai.capabilities as caps
        stubs = [
            'container_create', 'acontainer_create',
            'container_file_read', 'acontainer_file_read',
            'container_file_write', 'acontainer_file_write',
            'container_file_list', 'acontainer_file_list',
        ]
        for name in stubs:
            assert name not in caps.__all__
            assert callable(getattr(caps, name))
        with pytest.raises(NotImplementedError):
            caps.container_create(image="python:3.11")


class TestEmbeddingAliases:
    """Tests for embedding/embed alias consolidation."""
    
    def test_import_embed_from_praisonai(self):
        """Test that embed can be imported from top-level praisonai."""
        from praisonai import embed
        assert callable(embed)
    
    def test_import_embedding_from_praisonai(self):
        """Test that embedding can be imported from top-level praisonai."""
        from praisonai import embedding
        assert callable(embedding)
    
    def test_import_embedding_alias_from_capabilities(self):
        """Test that embedding alias works in capabilities module."""
        from praisonai.capabilities import embedding
        assert callable(embedding)
    
    def test_import_aembedding_alias_from_capabilities(self):
        """Test that aembedding alias works in capabilities module."""
        from praisonai.capabilities import aembedding
        assert callable(aembedding)
    
    def test_embed_and_embedding_are_same_function(self):
        """Test that embed and embedding point to the same function."""
        from praisonai.capabilities import embed, embedding
        # They should be the same function
        assert embed is embedding
    
    def test_aembed_and_aembedding_are_same_function(self):
        """Test that aembed and aembedding point to the same function."""
        from praisonai.capabilities import aembed, aembedding
        # They should be the same function
        assert aembed is aembedding
    
    def test_top_level_embed_returns_embedding_result(self):
        """Test that top-level embed returns EmbeddingResult type."""
        from praisonai import embed
        from praisonai.capabilities.embeddings import EmbeddingResult
        # Check that the function signature matches (returns EmbeddingResult)
        import inspect
        sig = inspect.signature(embed)
        # The function should have 'input' as first parameter
        params = list(sig.parameters.keys())
        assert 'input' in params
    
    def test_top_level_embedding_returns_embedding_result(self):
        """Test that top-level embedding returns EmbeddingResult type."""
        from praisonai import embedding
        from praisonai.capabilities.embeddings import EmbeddingResult
        # Check that the function signature matches (returns EmbeddingResult)
        import inspect
        sig = inspect.signature(embedding)
        # The function should have 'input' as first parameter
        params = list(sig.parameters.keys())
        assert 'input' in params
    
    def test_llm_embedding_shows_deprecation_warning(self):
        """Test that llm.embedding shows deprecation warning."""
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            from praisonai.llm import embedding
            # Call the function to trigger warning
            # Note: We can't actually call it without API key, but importing should work
            assert callable(embedding)
            # The deprecation warning should be raised when the function is called
            # We'll check that the function has the warning in its implementation


def _guardrail_response(payload):
    """Build a minimal litellm-completion-shaped response object."""
    message = SimpleNamespace(content=payload)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


class TestGuardrailFailClosed:
    """Regression tests for the fail-closed guardrail behaviour (PR #5380)."""

    def test_parse_valid_pass(self):
        from praisonai.capabilities.guardrails import _parse_guardrail_response

        resp = _guardrail_response('{"passed": true, "violations": []}')
        result = _parse_guardrail_response(resp, "content", "g", "block", None)
        assert result.passed is True

    def test_parse_valid_fail(self):
        from praisonai.capabilities.guardrails import _parse_guardrail_response

        resp = _guardrail_response('{"passed": false, "violations": ["pii"]}')
        result = _parse_guardrail_response(resp, "content", "g", "block", None)
        assert result.passed is False
        assert result.violations == ["pii"]

    def test_missing_passed_key_fails_closed(self):
        from praisonai.capabilities.guardrails import _parse_guardrail_response

        resp = _guardrail_response('{"violations": []}')
        result = _parse_guardrail_response(resp, "content", "g", "block", None)
        assert result.passed is False

    def test_non_bool_passed_fails_closed(self):
        from praisonai.capabilities.guardrails import _parse_guardrail_response

        resp = _guardrail_response('{"passed": "yes"}')
        result = _parse_guardrail_response(resp, "content", "g", "block", None)
        assert result.passed is False

    def test_empty_response_fails_closed(self):
        from praisonai.capabilities.guardrails import _parse_guardrail_response

        resp = SimpleNamespace(choices=[])
        result = _parse_guardrail_response(resp, "content", "g", "block", None)
        assert result.passed is False

    def test_non_dict_payload_fails_closed(self):
        from praisonai.capabilities.guardrails import _parse_guardrail_response

        resp = _guardrail_response('["passed"]')
        result = _parse_guardrail_response(resp, "content", "g", "block", None)
        assert result.passed is False

    def test_handler_block_allow_raise(self):
        from praisonai.capabilities.guardrails import _handle_guardrail_error

        exc = ValueError("boom")
        blocked = _handle_guardrail_error(exc, "c", "g", "block", None)
        assert blocked.passed is False
        allowed = _handle_guardrail_error(exc, "c", "g", "allow", None)
        assert allowed.passed is True
        with pytest.raises(ValueError):
            _handle_guardrail_error(exc, "c", "g", "raise", None)

    def _with_stub_litellm(self, completion=None, acompletion=None):
        stub = types.ModuleType("litellm")
        if completion is not None:
            stub.completion = completion
        if acompletion is not None:
            stub.acompletion = acompletion
        return patch.dict(sys.modules, {"litellm": stub})

    def test_apply_guardrail_blocks_on_completion_error(self):
        from praisonai.capabilities.guardrails import apply_guardrail

        def _boom(*a, **k):
            raise RuntimeError("rate limit")

        with self._with_stub_litellm(completion=_boom):
            result = apply_guardrail("content")
        assert result.passed is False
        assert result.violations[0]["reason"] == "guardrail_unavailable"

    def test_apply_guardrail_allow_passes_on_error(self):
        from praisonai.capabilities.guardrails import apply_guardrail

        def _boom(*a, **k):
            raise RuntimeError("timeout")

        with self._with_stub_litellm(completion=_boom):
            result = apply_guardrail("content", on_error="allow")
        assert result.passed is True

    def test_apply_guardrail_raise_reraises(self):
        from praisonai.capabilities.guardrails import apply_guardrail

        def _boom(*a, **k):
            raise RuntimeError("surface me")

        with self._with_stub_litellm(completion=_boom):
            with pytest.raises(RuntimeError):
                apply_guardrail("content", on_error="raise")

    def test_apply_guardrail_invalid_json_fails_closed(self):
        from praisonai.capabilities.guardrails import apply_guardrail

        def _bad_json(*a, **k):
            return _guardrail_response("this is not json")

        with self._with_stub_litellm(completion=_bad_json):
            result = apply_guardrail("content")
        assert result.passed is False

    def test_aapply_guardrail_blocks_on_error(self):
        import asyncio

        from praisonai.capabilities.guardrails import aapply_guardrail

        async def _boom(*a, **k):
            raise RuntimeError("async rate limit")

        async def _run():
            with self._with_stub_litellm(acompletion=_boom):
                return await aapply_guardrail("content")

        result = asyncio.run(_run())
        assert result.passed is False


class TestVideoGenerateKwargs:
    """video_generate must only send OpenAI Videos API field names upstream.

    LiteLLM forwards unknown keys (e.g. ``duration``) verbatim to
    OpenAI-compatible ``/v1/videos`` servers, which reject them.
    """

    @patch('litellm.video_generation')
    def test_defaults_send_no_duration_or_aspect_ratio(self, mock_gen):
        from praisonai.capabilities.videos import video_generate

        mock_gen.return_value = SimpleNamespace(id="video_1", status="queued")
        result = video_generate("a boat", model="openai/my-video-model")

        sent = mock_gen.call_args.kwargs
        assert "duration" not in sent
        assert "aspect_ratio" not in sent
        assert "seconds" not in sent
        assert result.id == "video_1"
        assert result.status == "queued"

    @patch('litellm.video_generation')
    def test_duration_maps_to_seconds(self, mock_gen):
        from praisonai.capabilities.videos import video_generate

        mock_gen.return_value = SimpleNamespace(id="video_1", status="queued")
        video_generate("a boat", model="openai/my-video-model", duration=8)

        sent = mock_gen.call_args.kwargs
        assert sent["seconds"] == "8"
        assert "duration" not in sent

    @patch('litellm.video_generation')
    def test_explicit_seconds_and_size_win(self, mock_gen):
        from praisonai.capabilities.videos import video_generate

        mock_gen.return_value = SimpleNamespace(id="video_1", status="queued")
        video_generate(
            "a boat", model="openai/my-video-model", duration=8, seconds="4", size="1344x768"
        )

        sent = mock_gen.call_args.kwargs
        assert sent["seconds"] == "4"
        assert sent["size"] == "1344x768"

    def test_async_uses_same_mapping(self):
        import asyncio
        from praisonai.capabilities.videos import avideo_generate

        async def fake(**kwargs):
            fake.kwargs = kwargs
            return SimpleNamespace(id="video_2", status="queued")

        with patch('litellm.avideo_generation', fake):
            asyncio.run(
                avideo_generate("a boat", model="openai/my-video-model", aspect_ratio="9:16")
            )

        assert "duration" not in fake.kwargs
        assert fake.kwargs["aspect_ratio"] == "9:16"

    @pytest.mark.parametrize("use_async", [False, True])
    def test_shape_and_frames_reach_veo(self, use_async):
        """LiteLLM drops these names for Vertex AI unless they are in ``extra_body``."""
        import asyncio
        from praisonai.capabilities.videos import avideo_generate, video_generate

        frame = {"gcsUri": "gs://bucket/last.png", "mimeType": "image/png"}
        options = {"aspect_ratio": "9:16", "generate_audio": False, "last_frame": frame}
        name, mock = ("avideo_generation", AsyncMock()) if use_async else ("video_generation", Mock())
        with patch(f"litellm.{name}", mock):
            if use_async:
                asyncio.run(avideo_generate("a boat", **options))
            else:
                video_generate("a boat", **options)

        sent = mock.call_args.kwargs
        assert sent["extra_body"] == {
            "parameters": {"aspectRatio": "9:16", "generateAudio": False},
            "instances": {"lastFrame": frame},
        }
        assert sent["seconds"] == "4"
        assert not {"aspect_ratio", "generate_audio", "last_frame"} & set(sent)


@pytest.mark.parametrize("use_async", [False, True])
def test_speech_default_model_uses_chat_audio(monkeypatch, use_async):
    """The default OpenAI voice speaks through a chat completion, not /audio/speech."""
    import asyncio
    import base64
    from types import SimpleNamespace

    import litellm
    from praisonai.capabilities import aspeech, speech

    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("USE_LITELLM_PROXY", raising=False)
    audio = SimpleNamespace(data=base64.b64encode(b"AUDIO").decode(), transcript="Hello")
    choice = SimpleNamespace(message=SimpleNamespace(audio=audio), finish_reason="stop")
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(choices=[choice])

    async def acompletion(**kwargs):
        return completion(**kwargs)

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "acompletion", acompletion)
    result = asyncio.run(aspeech("Hello")) if use_async else speech("Hello")

    assert (result.audio, result.model) == (b"AUDIO", "openai/gpt-audio-1.5")
    assert calls[0]["model"] == "openai/gpt-audio-1.5"
    assert calls[0]["audio"] == {"voice": "alloy", "format": "mp3"}


@pytest.mark.parametrize("use_async", [False, True])
def test_default_speech_keeps_its_model_name_on_a_litellm_proxy(monkeypatch, use_async):
    """A proxy looks the model up exactly as sent, so the bare name must stay."""
    import asyncio
    from types import SimpleNamespace

    import litellm
    from praisonai.capabilities import aspeech, speech

    monkeypatch.setenv("USE_LITELLM_PROXY", "True")
    calls = []

    def fake_speech(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content=b"AUDIO")

    async def fake_aspeech(**kwargs):
        return fake_speech(**kwargs)

    monkeypatch.setattr(litellm, "speech", fake_speech)
    monkeypatch.setattr(litellm, "aspeech", fake_aspeech)
    result = asyncio.run(aspeech("Hello")) if use_async else speech("Hello")

    assert (result.audio, calls[0]["model"]) == (b"AUDIO", "tts-1")
