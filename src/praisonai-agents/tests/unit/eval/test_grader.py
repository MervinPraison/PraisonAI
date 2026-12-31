"""
Tests for BaseLLMGrader and GradeResult.

TDD: Tests for the DRY base grader implementation.
"""

import pytest
import importlib
from unittest.mock import patch, MagicMock

from praisonaiagents.eval.grader import BaseLLMGrader, GradeResult


class TestGradeResult:
    """Tests for GradeResult dataclass."""
    
    def test_grade_result_creation(self):
        """Test creating a GradeResult."""
        result = GradeResult(
            score=8.5,
            reasoning="Good response",
            suggestions=["Add more detail"],
            input_text="What is Python?",
            output="Python is a programming language",
            expected_output="Python is a high-level programming language",
        )
        
        assert result.score == 8.5
        assert result.reasoning == "Good response"
        assert result.suggestions == ["Add more detail"]
        assert result.input_text == "What is Python?"
        assert result.output == "Python is a programming language"
        assert result.expected_output == "Python is a high-level programming language"
    
    def test_grade_result_defaults(self):
        """Test GradeResult default values."""
        result = GradeResult(score=7.0, reasoning="OK")
        
        assert result.suggestions == []
        assert result.input_text == ""
        assert result.output == ""
        assert result.expected_output is None
        assert result.timestamp  # Should have a timestamp
    
    def test_grade_result_to_dict(self):
        """Test GradeResult.to_dict()."""
        result = GradeResult(
            score=9.0,
            reasoning="Excellent",
            suggestions=["Minor improvement"],
            input_text="test input",
            output="test output",
        )
        
        d = result.to_dict()
        
        assert d["score"] == 9.0
        assert d["reasoning"] == "Excellent"
        assert d["suggestions"] == ["Minor improvement"]
        assert d["input_text"] == "test input"
        assert d["output"] == "test output"
        assert "timestamp" in d
    
    def test_grade_result_from_dict(self):
        """Test GradeResult.from_dict()."""
        data = {
            "score": 8.0,
            "reasoning": "Good",
            "suggestions": ["Suggestion 1"],
            "input_text": "input",
            "output": "output",
            "expected_output": "expected",
            "timestamp": "2024-01-01T00:00:00",
        }
        
        result = GradeResult.from_dict(data)
        
        assert result.score == 8.0
        assert result.reasoning == "Good"
        assert result.suggestions == ["Suggestion 1"]
        assert result.input_text == "input"
        assert result.output == "output"
        assert result.expected_output == "expected"
        assert result.timestamp == "2024-01-01T00:00:00"


class TestBaseLLMGrader:
    """Tests for BaseLLMGrader."""
    
    def test_grader_initialization(self, monkeypatch):
        """Test grader initialization with defaults."""
        monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
        grader = BaseLLMGrader()
        
        assert grader.model == "gpt-6-luna"
        assert grader.temperature == 0.1
        assert grader.max_tokens == 500
    
    def test_grader_custom_model(self):
        """Test grader with custom model."""
        grader = BaseLLMGrader(model="gpt-4", temperature=0.5, max_tokens=1000)
        
        assert grader.model == "gpt-4"
        assert grader.temperature == 0.5
        assert grader.max_tokens == 1000
    
    def test_build_prompt_without_expected(self):
        """Test prompt building without expected output."""
        grader = BaseLLMGrader()
        
        prompt = grader._build_prompt(
            input_text="What is Python?",
            output="Python is a programming language",
        )
        
        assert "What is Python?" in prompt
        assert "Python is a programming language" in prompt
        assert "EXPECTED OUTPUT" not in prompt
        assert "SCORE:" in prompt
        assert "REASONING:" in prompt
        assert "SUGGESTIONS:" in prompt
    
    def test_build_prompt_with_expected(self):
        """Test prompt building with expected output."""
        grader = BaseLLMGrader()
        
        prompt = grader._build_prompt(
            input_text="What is Python?",
            output="Python is a programming language",
            expected_output="Python is a high-level programming language",
        )
        
        assert "What is Python?" in prompt
        assert "Python is a programming language" in prompt
        assert "EXPECTED OUTPUT" in prompt
        assert "Python is a high-level programming language" in prompt
    
    def test_parse_response_valid(self):
        """Test parsing a valid LLM response."""
        grader = BaseLLMGrader()
        
        response = """SCORE: 8
REASONING: Good response with accurate information
SUGGESTIONS:
- Add more examples
- Include code snippets"""
        
        result = grader._parse_response(
            response,
            input_text="test",
            output="test output",
            expected_output=None,
        )
        
        assert result.score == 8.0
        assert "Good response" in result.reasoning
        assert len(result.suggestions) == 2
        assert "Add more examples" in result.suggestions
        assert "Include code snippets" in result.suggestions
    
    def test_parse_response_no_suggestions(self):
        """Test parsing response with no suggestions."""
        grader = BaseLLMGrader()
        
        response = """SCORE: 10
REASONING: Perfect response
SUGGESTIONS: None"""
        
        result = grader._parse_response(
            response,
            input_text="test",
            output="test output",
            expected_output=None,
        )
        
        assert result.score == 10.0
        assert result.suggestions == []
    
    def test_parse_response_clamps_score(self):
        """Test that scores are clamped to 1-10 range."""
        grader = BaseLLMGrader()
        
        # Test score > 10
        response = """SCORE: 15
REASONING: Over the top"""
        
        result = grader._parse_response(response, "", "", None)
        assert result.score == 10.0
        
        # Test score < 1
        response = """SCORE: -5
REASONING: Way too low"""
        
        result = grader._parse_response(response, "", "", None)
        assert result.score == 1.0
    
    def test_parse_response_invalid_score(self):
        """An unparseable score must fail closed, not fabricate a passing 5.0 (#4195)."""
        grader = BaseLLMGrader()
        
        response = """SCORE: not a number
REASONING: Invalid"""
        
        result = grader._parse_response(response, "", "", None)
        assert result.score == 1.0  # Fail closed: no trustworthy number parsed
        assert result.reasoning == "Invalid"
    
    def test_get_litellm_import_error(self):
        """Test that missing litellm raises ImportError."""
        grader = BaseLLMGrader()
        
        with patch.dict('sys.modules', {'litellm': None}):
            with pytest.raises(ImportError) as exc_info:
                grader._get_litellm()
            
            assert "litellm" in str(exc_info.value)
    
    def test_grade_success(self):
        """Test successful grading."""
        # Reload module to get fresh reference for patching
        import praisonaiagents.eval.grader as grader_module
        importlib.reload(grader_module)
        
        # Mock OpenAIClient
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = """SCORE: 8
REASONING: Good response
SUGGESTIONS: None"""
        mock_client.create_completion.return_value = mock_response
        
        with patch('praisonaiagents.llm.openai_client.get_openai_client', return_value=mock_client):
            grader = grader_module.BaseLLMGrader()
            result = grader.grade(
                input_text="What is Python?",
                output="Python is a programming language",
            )
        
            assert result.score == 8.0
            assert "Good response" in result.reasoning
            mock_client.create_completion.assert_called_once()
    
    def test_grade_error_handling(self):
        """Test grading error handling."""
        # Reload module to get fresh reference for patching
        import praisonaiagents.eval.grader as grader_module
        importlib.reload(grader_module)
        
        mock_client = MagicMock()
        mock_client.create_completion.side_effect = Exception("API Error")
        
        with patch('praisonaiagents.llm.openai_client.get_openai_client', return_value=mock_client):
            grader = grader_module.BaseLLMGrader()
            result = grader.grade(
                input_text="test",
                output="test output",
            )
        
            assert result.score == 0.0
            assert result.error == "API Error"
            assert "Grading error" in result.reasoning
    
    @pytest.mark.asyncio
    async def test_grade_async_success(self):
        """Test async grading."""
        # Reload module to get fresh reference for patching
        import praisonaiagents.eval.grader as grader_module
        importlib.reload(grader_module)
        
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = """SCORE: 9
REASONING: Excellent
SUGGESTIONS: None"""
        
        # Mock async completion
        async def mock_acreate_completion(*args, **kwargs):
            return mock_response
        
        mock_client.acreate_completion = mock_acreate_completion
        
        with patch('praisonaiagents.llm.openai_client.get_openai_client', return_value=mock_client):
            grader = grader_module.BaseLLMGrader()
            result = await grader.grade_async(
                input_text="test",
                output="test output",
            )
        
            assert result.score == 9.0
            assert "Excellent" in result.reasoning


class TestProtocolCompliance:
    """Test that BaseLLMGrader complies with GraderProtocol."""
    
    def test_grader_protocol_compliance(self):
        """Test that BaseLLMGrader has required protocol attributes."""
        from praisonaiagents.eval.protocols import GraderProtocol
        
        grader = BaseLLMGrader()
        
        # Check required attributes
        assert hasattr(grader, 'model')
        assert hasattr(grader, 'temperature')
        assert hasattr(grader, 'grade')
        
        # Check it's runtime checkable
        assert isinstance(grader, GraderProtocol)
    
    def test_grade_result_protocol_compliance(self):
        """Test that GradeResult has required protocol attributes."""
        from praisonaiagents.eval.protocols import GradeResultProtocol
        
        result = GradeResult(score=8.0, reasoning="Good")
        
        # Check required attributes
        assert hasattr(result, 'score')
        assert hasattr(result, 'reasoning')
        assert hasattr(result, 'to_dict')
        
        # Check it's runtime checkable
        assert isinstance(result, GradeResultProtocol)


class TestFailedCallIsNotAScore:
    """A judge that cannot be reached must not look like an average answer."""

    @staticmethod
    def _down(**kwargs):
        raise ConnectionError("no route to host")

    def _grader(self, monkeypatch):
        from praisonaiagents.llm import openai_client

        async def down_async(**kwargs):
            self._down()

        grader = BaseLLMGrader()
        client = MagicMock(create_completion=self._down, acreate_completion=down_async)
        monkeypatch.setattr(openai_client, "get_openai_client", lambda **kw: client)
        return grader

    def _check(self, result):
        assert result.score == 0.0
        assert result.error == "no route to host"
        assert result.reasoning == "Grading error: no route to host"
        assert (result.input_text, result.output, result.expected_output) == ("q", "a", "e")

    def test_sync(self, monkeypatch):
        self._check(self._grader(monkeypatch).grade("q", "a", "e"))

    def test_async(self, monkeypatch):
        import asyncio
        self._check(asyncio.run(self._grader(monkeypatch).grade_async("q", "a", "e")))

    def test_error_without_text_is_named(self, monkeypatch):
        from praisonaiagents.llm import openai_client

        grader = BaseLLMGrader()
        client = MagicMock()
        client.create_completion.side_effect = TimeoutError()
        monkeypatch.setattr(openai_client, "get_openai_client", lambda **kw: client)
        assert grader.grade("q", "a").error == "TimeoutError"

    def test_error_is_saved_and_read_back(self):
        result = GradeResult(score=0.0, reasoning="r", error="no route to host")
        assert GradeResult.from_dict(result.to_dict()).error == "no route to host"

    def test_old_saved_result_has_no_error(self):
        result = GradeResult.from_dict({"reasoning": "r"})
        assert (result.score, result.error) == (5.0, None)


class TestMediaFailedCall:
    """MediaEvaluator must not pass an output that nobody looked at."""

    @staticmethod
    def _evaluate(monkeypatch, tmp_path, kind, completion):
        import sys
        from praisonaiagents.eval.media import MediaEvaluator
        from praisonaiagents.llm import openai_client

        client = MagicMock(
            completion=completion,
            transcription=completion,
            create_completion=completion,
        )
        monkeypatch.setitem(sys.modules, "litellm", client)
        monkeypatch.setattr(openai_client, "get_openai_client", lambda **kw: client)
        if kind == "text":
            return MediaEvaluator(media_type="text", criteria="c").evaluate("answer")
        name = "a.png" if kind == "image" else "a.mp3"
        path = tmp_path / name
        path.write_bytes(b"x" * 500)
        settings = {"criteria": "c"} if kind == "image" else {"expected_text": "hello"}
        return MediaEvaluator(media_type=kind, **settings).evaluate(str(path))

    @pytest.mark.parametrize("kind", ["text", "image", "audio"])
    def test_failed_call_does_not_pass(self, monkeypatch, tmp_path, kind):
        down = MagicMock(side_effect=ConnectionError("no route to host"))
        result = self._evaluate(monkeypatch, tmp_path, kind, down)
        down.assert_called_once()
        assert (result.passed, result.score) == (False, 0.0)
        assert result.error == "no route to host"
        assert result.reasoning == "Evaluation failed: no route to host"

    def test_local_image_is_sent_as_data(self, monkeypatch, tmp_path):
        answer = MagicMock()
        answer.choices[0].message.content = "SCORE: 9\nREASONING: fine"
        judge = MagicMock(return_value=answer)
        result = self._evaluate(monkeypatch, tmp_path, "image", judge)
        content = judge.call_args.kwargs["messages"][0]["content"]
        assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert (result.passed, result.score, result.error) == (True, 9.0, None)

    def test_without_criteria_no_model_is_needed(self):
        from praisonaiagents.eval.media import MediaEvaluator
        result = MediaEvaluator(media_type="text").evaluate("answer")
        assert (result.passed, result.score, result.error) == (True, 8.0, None)
