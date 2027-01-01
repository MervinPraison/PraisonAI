"""
Base LLM Grader for PraisonAI Agents.

Provides a common base class for LLM-as-judge grading to eliminate duplication
across AccuracyEvaluator, CriteriaEvaluator, and TrainingGrader.

DRY: This module extracts the common prompt building and response parsing logic
that was duplicated across multiple evaluators.
"""

import math
import os
import re
from praisonaiagents._logging import get_logger
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from ..llm.model_providers import DEFAULT_MODEL, is_direct_openai_model, resolve_provider

logger = get_logger(__name__)


def _normalize_litellm_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize litellm completion kwargs via the shared Chat Completions helper."""
    from ..llm.model_capabilities import is_gpt6_luna_model
    from ..llm.openai_client import _normalize_chat_params

    _normalize_chat_params(params)
    if "reasoning_effort" in params:
        allowed = list(params.get("allowed_openai_params") or [])
        if "reasoning_effort" not in allowed:
            allowed.append("reasoning_effort")
        params["allowed_openai_params"] = allowed
        if is_gpt6_luna_model(params.get("model") or ""):
            # A LiteLLM whose model list predates Luna refuses any temperature.
            params.setdefault("drop_params", True)
    return params


def _import_litellm(
    message: str = (
        "litellm is required for LLM grading. "
        "Install with: pip install litellm"
    ),
):
    """Lazy import litellm with a caller-specific install message."""
    try:
        import litellm
        return litellm
    except ImportError:
        raise ImportError(message)


def _use_direct_openai_eval(model: Optional[str], base_url: Optional[str]) -> bool:
    """True when eval/judge calls should go directly through ``OpenAIClient``."""
    if is_direct_openai_model(model):
        return True
    if not base_url or not isinstance(model, str) or not model:
        return False
    if "/" in model:
        return model.startswith("openai/")
    provider = resolve_provider(model)
    # A native provider can also use an explicitly configured endpoint.
    return provider != "anthropic" and not (
        provider == "google" and model.lower().startswith("gemini")
    )


def _complete_eval(
    params: Dict[str, Any],
    *,
    get_litellm: Optional[Callable[[], Any]] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Any:
    """Run a sync scoring completion via OpenAIClient for bare/compatible OpenAI models, else LiteLLM."""
    if _use_direct_openai_eval(params.get("model"), base_url):
        from ..llm.openai_client import OpenAIClient, get_openai_client

        private = bool(api_key or base_url)
        client = OpenAIClient(api_key=api_key, base_url=base_url) if private else get_openai_client()
        call_params = dict(params)
        messages = call_params.pop("messages")
        model_name = call_params.pop("model")
        if isinstance(model_name, str) and model_name.startswith("openai/"):
            model_name = model_name[len("openai/"):]
        temperature = call_params.pop("temperature", None)
        try:
            return client.create_completion(
                messages=messages,
                model=model_name,
                temperature=temperature,
                stream=False,
                **call_params,
            )
        finally:
            if private:
                client.close()
    litellm = get_litellm() if get_litellm is not None else _import_litellm()
    litellm_params = _normalize_litellm_params(dict(params))
    if api_key is not None:
        litellm_params.setdefault("api_key", api_key)
    if base_url is not None:
        litellm_params.setdefault("api_base", base_url)
    return litellm.completion(**litellm_params)


async def _acomplete_eval(
    params: Dict[str, Any],
    *,
    get_litellm: Optional[Callable[[], Any]] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Any:
    """Run an async scoring completion via OpenAIClient for bare/compatible OpenAI models, else LiteLLM."""
    if _use_direct_openai_eval(params.get("model"), base_url):
        from ..llm.openai_client import OpenAIClient, get_openai_client

        private = bool(api_key or base_url)
        client = OpenAIClient(api_key=api_key, base_url=base_url) if private else get_openai_client()
        call_params = dict(params)
        messages = call_params.pop("messages")
        model_name = call_params.pop("model")
        if isinstance(model_name, str) and model_name.startswith("openai/"):
            model_name = model_name[len("openai/"):]
        temperature = call_params.pop("temperature", None)
        try:
            return await client.acreate_completion(
                messages=messages,
                model=model_name,
                temperature=temperature,
                stream=False,
                **call_params,
            )
        finally:
            if private:
                await client.aclose()
    litellm = get_litellm() if get_litellm is not None else _import_litellm()
    litellm_params = _normalize_litellm_params(dict(params))
    if api_key is not None:
        litellm_params.setdefault("api_key", api_key)
    if base_url is not None:
        litellm_params.setdefault("api_base", base_url)
    return await litellm.acompletion(**litellm_params)

# Tolerant matcher for judge field labels. Handles markdown bolding (**SCORE:**),
# leading bullets/whitespace, and case variations - the default output style of
# most models. Without this, bolded labels parse to nothing and the verdict
# silently falls through to a fabricated mid-range score. Mirrors the matcher in
# safety.py so grader/judge fail the same way safety already does.
_FIELD_RE = re.compile(
    r"^[\s>*_#`-]*(score|reasoning|suggestions)\s*\**\s*:\s*(.*)$",
    re.IGNORECASE,
)

@dataclass
class GradeResult:
    """
    Result from grading an agent output.
    
    This is the common result type used by all graders.
    
    Attributes:
        score: Quality score (1-10)
        reasoning: Explanation for the score
        suggestions: List of improvement suggestions (optional)
        input_text: The input that was given
        output: The output that was graded
        expected_output: Optional expected output
        timestamp: When grading occurred
        error: Why the grading call failed, or None when the judge answered
    """
    score: float
    reasoning: str
    suggestions: List[str] = field(default_factory=list)
    input_text: str = ""
    output: str = ""
    expected_output: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GradeResult":
        """Create from dictionary."""
        return cls(
            score=data.get("score", 5.0),
            reasoning=data.get("reasoning", ""),
            suggestions=data.get("suggestions", []),
            input_text=data.get("input_text", ""),
            output=data.get("output", ""),
            expected_output=data.get("expected_output"),
            timestamp=data.get("timestamp", datetime.now(timezone.utc).isoformat()),
            error=data.get("error"),
        )

class BaseLLMGrader:
    """
    Base class for LLM-as-judge grading.
    
    Provides common functionality for:
    - Building grading prompts
    - Parsing LLM responses (SCORE/REASONING/SUGGESTIONS format)
    - Lazy litellm import
    - Sync and async grading
    
    Subclasses can override:
    - _build_prompt() for custom prompt templates
    - _parse_response() for custom response parsing
    
    Usage:
        grader = BaseLLMGrader()
        result = grader.grade(
            input_text="What is Python?",
            output="Python is a programming language",
            expected_output="Python is a high-level programming language"
        )
        print(f"Score: {result.score}/10")
    """
    
    # Default prompt template - can be overridden by subclasses
    PROMPT_TEMPLATE = """You are an expert evaluator for AI agent outputs. Your task is to grade the quality of an agent's response.

INPUT (what the agent was asked):
{input_text}

AGENT OUTPUT (what the agent responded):
{output}
{expected_section}
GRADING CRITERIA:
- Accuracy: Is the response factually correct?
- Completeness: Does it fully address the input?
- Clarity: Is it well-written and easy to understand?
- Relevance: Does it stay on topic?

SCORING GUIDELINES:
- 10: Perfect - Excellent in all criteria
- 8-9: Very Good - Minor improvements possible
- 6-7: Good - Some issues but mostly correct
- 4-5: Fair - Significant issues
- 2-3: Poor - Major problems
- 1: Very Poor - Completely wrong or irrelevant

Respond in this EXACT format:
SCORE: [number 1-10]
REASONING: [brief explanation of the score]
SUGGESTIONS:
- [first suggestion for improvement]
- [second suggestion if applicable]
- [third suggestion if applicable]

If no suggestions are needed, write "SUGGESTIONS: None"
"""
    
    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 500,
    ):
        """
        Initialize the grader.
        
        Args:
            model: LLM model to use for grading (default: gpt-6-luna)
            temperature: Temperature for LLM calls (default: 0.1 for consistency)
            max_tokens: Maximum tokens for LLM response
        """
        self.model = model or os.getenv("OPENAI_MODEL_NAME", DEFAULT_MODEL)
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def _build_prompt(
        self,
        input_text: str,
        output: str,
        expected_output: Optional[str] = None,
    ) -> str:
        """
        Build the grading prompt.
        
        Override this method in subclasses for custom prompt templates.
        
        Args:
            input_text: The input given to the agent
            output: The agent's output to grade
            expected_output: Optional expected output for comparison
            
        Returns:
            The prompt string for the LLM
        """
        expected_section = ""
        if expected_output:
            expected_section = f"""
EXPECTED OUTPUT (ideal response):
{expected_output}
"""
        
        return self.PROMPT_TEMPLATE.format(
            input_text=input_text,
            output=output,
            expected_section=expected_section,
        )
    
    def _parse_response(
        self,
        response_text: str,
        input_text: str,
        output: str,
        expected_output: Optional[str],
    ) -> GradeResult:
        """
        Parse the LLM response into a GradeResult.
        
        Override this method in subclasses for custom parsing logic.
        
        Args:
            response_text: Raw LLM response
            input_text: Original input
            output: Original output
            expected_output: Original expected output
            
        Returns:
            Parsed GradeResult
        """
        score, reasoning, suggestions, score_parsed = _extract_score_reasoning(response_text)

        if not score_parsed:
            # No numeric score was parsed. Fail closed: a fabricated mid-range score
            # that silently passes a threshold is the one wrong number nobody
            # re-checks. Report the minimum instead.
            logger.warning(
                "Could not parse grader response; failing closed. Raw: %r",
                response_text[:200],
            )
            score = 1.0

        return GradeResult(
            score=score,
            reasoning=reasoning,
            suggestions=suggestions,
            input_text=input_text,
            output=output,
            expected_output=expected_output,
        )
    
    def _get_litellm(self):
        """
        Lazy import litellm.
        
        Returns:
            The litellm module
            
        Raises:
            ImportError: If litellm is not installed
        """
        try:
            import litellm
            return litellm
        except ImportError:
            raise ImportError(
                "litellm is required for LLM grading. "
                "Install with: pip install litellm"
            )
    
    def _raw_completion_params(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Build un-normalized completion arguments for ``messages``."""
        return {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _completion_params(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """Build the litellm completion arguments for ``messages``."""
        return _normalize_litellm_params(self._raw_completion_params(messages))

    def _complete(self, messages: List[Dict[str, str]]) -> Any:
        """Send a sync grading completion via OpenAIClient (bare OpenAI) or LiteLLM."""
        return _complete_eval(
            self._raw_completion_params(messages),
            get_litellm=self._get_litellm,
        )

    async def _acomplete(self, messages: List[Dict[str, str]]) -> Any:
        """Send an async grading completion via OpenAIClient (bare OpenAI) or LiteLLM."""
        return await _acomplete_eval(
            self._raw_completion_params(messages),
            get_litellm=self._get_litellm,
        )
    
    @staticmethod
    def _grading_error(
        error: Exception,
        input_text: str,
        output: str,
        expected_output: Optional[str],
    ) -> GradeResult:
        """Build the result for a grading call that failed: no score, and the reason."""
        message = str(error) or type(error).__name__
        return GradeResult(
            score=0.0,
            reasoning=f"Grading error: {message}",
            suggestions=[],
            input_text=input_text,
            output=output,
            expected_output=expected_output,
            error=message,
        )
    
    def _make_llm_call(self, messages: List[Dict[str, str]]) -> str:
        """
        Make an LLM call with chat-style messages.
        
        This method is used by subclasses like ComparisonGrader and SafetyGrader
        that need to send messages in chat format.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            
        Returns:
            The LLM response text
            
        Raises:
            Exception: If the LLM call fails
        """
        try:
            response = self._complete(messages)
            return response.choices[0].message.content or ""
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise
    
    def grade(
        self,
        input_text: str,
        output: str,
        expected_output: Optional[str] = None,
    ) -> GradeResult:
        """
        Grade an agent output.
        
        Args:
            input_text: The input given to the agent
            output: The agent's output to grade
            expected_output: Optional expected output for comparison
            
        Returns:
            GradeResult with score, reasoning, and suggestions
        """
        prompt = self._build_prompt(input_text, output, expected_output)
        
        try:
            response = self._complete([{"role": "user", "content": prompt}])
            
            response_text = response.choices[0].message.content or ""
            return self._parse_response(response_text, input_text, output, expected_output)
        except ImportError:
            raise
        except Exception as e:
            logger.warning(f"Grading failed: {e}")
            return self._grading_error(e, input_text, output, expected_output)
    
    async def grade_async(
        self,
        input_text: str,
        output: str,
        expected_output: Optional[str] = None,
    ) -> GradeResult:
        """
        Grade an agent output asynchronously.
        
        Args:
            input_text: The input given to the agent
            output: The agent's output to grade
            expected_output: Optional expected output for comparison
            
        Returns:
            GradeResult with score, reasoning, and suggestions
        """
        prompt = self._build_prompt(input_text, output, expected_output)
        
        try:
            response = await self._acomplete([{"role": "user", "content": prompt}])
            
            response_text = response.choices[0].message.content or ""
            return self._parse_response(response_text, input_text, output, expected_output)
        except ImportError:
            raise
        except Exception as e:
            logger.warning(f"Async grading failed: {e}")
            return self._grading_error(e, input_text, output, expected_output)

# Read the whole number, including conventional grouping and scientific notation.
_SCORE_NUMBER = re.compile(
    r"[\s\[(]*([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)",
    re.IGNORECASE,
)
_SCALE_RE = re.compile(r"[\s\[\]()]*(/|out\s+of\b|%)", re.IGNORECASE)
_NUMERIC_CONTINUATION = re.compile(r"[.,]\d")


def _parse_score_value(value: str) -> Optional[float]:
    """Read a 1-10 score, normalizing explicit scales and rejecting malformed ones."""
    text = re.sub(r"""[*_`'"“”‘’]""", " ", value)
    number = _SCORE_NUMBER.match(text)
    if not number:
        return None
    tail = text[number.end():]
    if _NUMERIC_CONTINUATION.match(tail) or re.match(r"[\s\])]*[-–—][\s\[(]*\d", tail):
        return None
    score = float(number.group(1).replace(",", ""))
    if not math.isfinite(score):
        return None

    marker = _SCALE_RE.match(tail)
    if marker:
        scale = 100.0
        if marker.group(1) != "%":
            raw_scale = tail[marker.end():]
            denominator = _SCORE_NUMBER.match(raw_scale)
            if not denominator or re.match(r"\w|[.,]\d|/", raw_scale[denominator.end():]):
                return None
            scale = float(denominator.group(1).replace(",", ""))
            if not math.isfinite(scale) or scale <= 0:
                return None
        if scale != 10:
            if score > scale:
                return None
            score = score / scale * 10
    return max(1.0, min(10.0, score))


parse_score_value = _parse_score_value  # public name for other PraisonAI packages (G-22); the private name stays


def _extract_score_reasoning(response_text: str) -> tuple:
    """
    Line-based tolerant extraction of SCORE / REASONING / SUGGESTIONS.

    Handles markdown-bolded labels (``**SCORE:** 1``), leading bullets and case
    variations - the default output style of most models. Returns a
    ``score_parsed`` sentinel so callers can distinguish a genuinely-scored
    verdict from an unparsable one and fail closed rather than fabricate a score.

    Returns:
        Tuple of (score: float, reasoning: str, suggestions: list, score_parsed: bool)

        ``score_parsed`` is True only when an actual numeric SCORE was read.
        Callers must fail closed when it is False: a reasoning-only verdict has
        no trustworthy number and must never be compared against - and pass - a
        threshold.
    """
    score = 5.0  # Default (only trusted when score_parsed is True)
    reasoning = "Unable to parse response"
    suggestions: List[str] = []
    score_parsed = False
    in_reasoning = False
    in_suggestions = False
    reasoning_lines: List[str] = []

    for raw_line in response_text.strip().split('\n'):
        line = raw_line.strip()

        match = _FIELD_RE.match(line) if line else None
        if match:
            field_name = match.group(1).lower()
            value = match.group(2).strip().strip('*_`').strip()

            if field_name == 'score':
                parsed = _parse_score_value(value)
                if parsed is not None:
                    score = parsed
                    score_parsed = True
                in_reasoning = False
                in_suggestions = False
            elif field_name == 'reasoning':
                in_reasoning = True
                in_suggestions = False
                if value:
                    reasoning_lines.append(value)
            elif field_name == 'suggestions':
                in_suggestions = True
                in_reasoning = False
                if value and value.lower() != 'none':
                    suggestions.append(value)
            continue

        if not line:
            continue

        if in_suggestions and line.lstrip('*_`').startswith('-'):
            suggestion = line.lstrip('*_`- ').strip()
            if suggestion and suggestion.lower() != 'none':
                suggestions.append(suggestion)
        elif in_reasoning:
            reasoning_lines.append(line)

    if reasoning_lines:
        reasoning = ' '.join(reasoning_lines).strip()

    return score, reasoning, suggestions, score_parsed


def parse_score_reasoning(response_text: str) -> tuple:
    """
    Parse SCORE and REASONING from LLM response.

    DRY: Static utility function for parsing LLM-as-judge responses.
    Used by AccuracyEvaluator, CriteriaEvaluator, and BaseLLMGrader.

    Tolerant of markdown-bolded labels. When nothing can be parsed the verdict
    fails closed (score 1.0) rather than silently returning a mid-range 5.0 that
    could pass a threshold - the one wrong number nobody re-checks.

    Args:
        response_text: Raw LLM response text

    Returns:
        Tuple of (score: float, reasoning: str)
    """
    score, reasoning, _suggestions, score_parsed = _extract_score_reasoning(response_text)

    if not score_parsed:
        logger.warning(
            "Could not parse judge response; failing closed. Raw: %r",
            response_text[:200],
        )
        score = 1.0

    return score, reasoning

__all__ = [
    'GradeResult',
    'BaseLLMGrader',
    'parse_score_reasoning',
]
