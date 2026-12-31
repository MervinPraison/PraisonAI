"""
ComparisonEval - Side-by-side comparison of two agent outputs.

This module provides evaluation capabilities for comparing two different outputs
or agents against the same input, useful for A/B testing and performance comparison.

Example:
    from praisonaiagents import Agent
    from praisonaiagents.eval import ComparisonEval
    
    agent_a = Agent(name="agent_a", instructions="Be concise")
    agent_b = Agent(name="agent_b", instructions="Be detailed")
    
    evaluator = ComparisonEval(
        input_text="Explain machine learning",
        agent_a=agent_a,
        agent_b=agent_b,
        criteria=["accuracy", "clarity", "conciseness"]
    )
    
    result = evaluator.run()
    print(f"Winner: {result.winner}")  # "agent_a", "agent_b", or "tie"
"""

import re
from typing import List, Dict, Any, Optional, Union, TYPE_CHECKING
from dataclasses import dataclass
import time
from praisonaiagents._logging import get_logger
from .base import BaseEvaluator
from .grader import BaseLLMGrader, _parse_score_value

if TYPE_CHECKING:
    from ..agent.agent import Agent

logger = get_logger(__name__)

# Field labels, tolerating the markdown bolding, headings and bullets that most
# models add. Mirrors _FIELD_RE in grader.py.
_FIELD_RE = re.compile(
    r"^[\s>*_#`-]*(criterion|output a score|output b score|reasoning|"
    r"overall winner|confidence|summary)\s*\**\s*:\s*(.*)$",
    re.IGNORECASE,
)
_TIE_RE = re.compile(r"\b(?:tie|tied|both)\b", re.IGNORECASE)
_NOT_TIE_RE = re.compile(r"\bnot\s+(?:a\s+)?(?:tie|tied|both)\b", re.IGNORECASE)
# "A", "Output A", "agent_a", "A (name)", "Agent A is better". A bare letter must
# stand alone so that prose such as "a close call" is not read as Output A.
_WINNER_RE = re.compile(
    r"(?:(?:output|agent|model)[\s_-]*([ab])(?![a-z0-9])|([ab])(?=\s*(?:$|[(,.:;–—-]|(?:are|have|scored)\b)))",
    re.IGNORECASE,
)
_JOIN_RE = re.compile(r"\s*(?:\([^)]*\)\s*)?(?:and\b|or\b|&|=+|/)\s*")
_BUT_WINS_RE = re.compile(
    r"\bbut\s+(?:output|agent|model)[\s_-]*([ab])\s+(?:wins|is (?:slightly )?better)\b"
)
# The judge named the other side first: "Output B is worse than Output A",
# "Output A loses". Only words that directly follow the label are read, so that a
# remark such as "Output A, less wordy" still names the winner.
_GOOD = r"(?:good|strong|accurate|clear|helpful|useful|complete|correct)"
_VERDICT_RE = re.compile(
    r"(?:\s*\([^)]*\))?"
    r"(?:\s+(?:is|was|are|were|seems|looks|performs|performed|does|did|clearly|slightly|much|far"
    r"|somewhat|significantly|marginally|overall|a|bit|little|the))*\s+"
    rf"(?:(?P<loses>worse|worst|weaker|weakest|inferior|loses|lost|loser|less\s+{_GOOD}"
    rf"|(?:not|isn't|wasn't)\s+(?:as|so)\s+{_GOOD})"
    r"|(?:not|isn't|wasn't|doesn't|didn't)\s+(?:\w+ly\s+|the\s+)?"
    r"(?:worse|weaker|inferior|lose|better|stronger|superior|best|win|winner))\b"
    r"(?P<rest>.*)"
)


def _parse_winner(value: str, agent_a_name: str, agent_b_name: str) -> str:
    """Map the judge's winner text to "agent_a", "agent_b" or "tie"."""
    def plain(s: Optional[str]) -> str:
        return re.sub(r"[*`\[\]\"]", "", s or "").strip().lower()

    text = plain(value)
    names = {plain(agent_a_name): "agent_a", plain(agent_b_name): "agent_b"}
    # An agent's own name may contain "both" or "Output A"; settle it first, the
    # longer name before one it starts with. The labels and "tie" keep their meaning.
    for name in sorted(names, key=len, reverse=True):
        reserved = not name or _WINNER_RE.fullmatch(name) or _TIE_RE.fullmatch(name)
        named = len(names) == 2 and not reserved and re.match(
            rf"_*{re.escape(name)}_*(?:\s*(?:$|\()|[,:;]\s|\s+[–—-]\s)", text
        )
        if named:
            # "Concise, tied with Detailed" is still a tie; "both" there is prose.
            remark = _NOT_TIE_RE.sub("", text[named.end():])
            return "tie" if re.search(r"\btied?\b(?!-)", remark) else names[name]
        text = text.replace(f"({name})", "")
    text = _NOT_TIE_RE.sub("", text).strip("_ ")
    if _TIE_RE.search(text):
        return "tie"
    label = _WINNER_RE.match(text)
    if label:
        # "Output A and Output B are equal" names both, so neither wins, unless
        # the line goes on with "but Output B wins".
        joined = _JOIN_RE.match(text, label.end())
        other = joined and _WINNER_RE.match(text, joined.end())
        if other and other[other.lastindex] != label[label.lastindex]:
            label = _BUT_WINS_RE.search(text, other.end())
        if not label:
            return "tie"
        side = label[label.lastindex]
        verdict = _VERDICT_RE.match(text, label.end())
        if verdict:
            # "is not worse" and "is worse on style, but ..." name no winner.
            if not verdict["loses"] or re.search(r"\b(?:but|however|though|although|yet)\b", verdict["rest"]):
                return "tie"
            side = "b" if side == "a" else "a"
        return f"agent_{side}"
    return "tie"


@dataclass
class ComparisonResult:
    """Result container for comparison evaluations."""
    
    input_text: str
    output_a: str
    output_b: str
    agent_a_name: str
    agent_b_name: str
    criteria: List[str]
    scores: Dict[str, Dict[str, float]]  # {criterion: {agent_a: score, agent_b: score}}
    reasoning: Dict[str, str]  # {criterion: reasoning}
    winner: str  # "agent_a", "agent_b", or "tie"
    overall_score_a: float
    overall_score_b: float
    confidence: float
    duration: float
    error: Optional[str] = None  # why the judge gave no verdict; None after a comparison
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary; ``error`` is a key only after a failure."""
        failure = {"error": self.error} if self.error else {}
        return {
            "input_text": self.input_text,
            "outputs": {
                self.agent_a_name: self.output_a,
                self.agent_b_name: self.output_b
            },
            "criteria": self.criteria,
            "scores": self.scores,
            "reasoning": self.reasoning,
            "winner": self.winner,
            "overall_scores": {
                self.agent_a_name: self.overall_score_a,
                self.agent_b_name: self.overall_score_b
            },
            "confidence": self.confidence,
            "duration": self.duration,
            **failure,
        }

class ComparisonGrader(BaseLLMGrader):
    """LLM grader for comparing two outputs side-by-side."""
    
    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1000
    ):
        super().__init__(model=model, temperature=temperature, max_tokens=max_tokens)
    
    def compare_outputs(
        self,
        input_text: str,
        output_a: str,
        output_b: str,
        agent_a_name: str,
        agent_b_name: str,
        criteria: List[str]
    ) -> Dict[str, Any]:
        """
        Compare two outputs across multiple criteria.
        
        Returns:
            Dict with scores and reasoning for each criterion
        """
        criteria_str = ", ".join(criteria)
        
        system_prompt = f"""You are an expert evaluator comparing two AI agent outputs.

TASK: Compare Output A and Output B across these criteria: {criteria_str}

SCORING:
- Rate each output from 1-10 for each criterion
- Provide clear reasoning for scores
- Determine overall winner

RESPONSE FORMAT:
For each criterion, provide:
Criterion: [criterion_name]
Output A Score: [1-10]
Output B Score: [1-10]
Reasoning: [detailed explanation]

Final Assessment:
Overall Winner: [only one word, the better output: A, B or Tie]
Confidence: [1-10]
Summary: [brief explanation of decision]"""

        user_prompt = f"""INPUT: {input_text}

OUTPUT A ({agent_a_name}):
{output_a}

OUTPUT B ({agent_b_name}):
{output_b}

Please evaluate these outputs across the specified criteria."""

        try:
            response = self._make_llm_call(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            
            return self._parse_comparison_response(response, criteria, agent_a_name, agent_b_name)
            
        except Exception as e:
            logger.error(f"Comparison grading failed: {e}")
            # Return default scores
            return {
                "scores": {criterion.lower(): {agent_a_name: 5.0, agent_b_name: 5.0} for criterion in criteria},
                "reasoning": {criterion.lower(): f"Error during evaluation: {e}" for criterion in criteria},
                "winner": "tie",
                "confidence": 1.0,
                "summary": f"Evaluation failed: {e}",
                "error": str(e) or type(e).__name__,
            }
    
    def _parse_comparison_response(
        self, 
        response: str, 
        criteria: List[str],
        agent_a_name: str,
        agent_b_name: str
    ) -> Dict[str, Any]:
        """Parse LLM response into structured comparison result."""
        scores = {}
        reasoning = {}
        winner = "tie"
        confidence = 5.0
        summary = ""
        
        def criterion_key(name: str) -> str:
            return name.strip("*_`[]\"' ").lower()

        known_criteria = {criterion_key(c): c.lower() for c in criteria}
        score_owner = {"output a score": agent_a_name, "output b score": agent_b_name}
        current_criterion = None
        
        for line in response.splitlines():
            match = _FIELD_RE.match(line)
            if not match:
                continue
            label = match.group(1).lower()
            value = match.group(2).strip("*_` \t\r")
            
            if label == "criterion":
                # None for a criterion nobody asked about, whose section is skipped.
                current_criterion = known_criteria.get(criterion_key(value))
                if current_criterion:
                    scores[current_criterion] = {agent_a_name: 5.0, agent_b_name: 5.0}
            
            elif label in score_owner:
                if current_criterion:
                    score = _parse_score_value(value)
                    if score is None:
                        logger.warning("Could not parse comparison score %r; using 5.0", value)
                        score = 5.0
                    scores[current_criterion][score_owner[label]] = score
            
            elif label == "reasoning":
                if current_criterion:
                    reasoning[current_criterion] = value
            
            elif label == "overall winner":
                winner = _parse_winner(match.group(2), agent_a_name, agent_b_name)
            
            elif label == "confidence":
                parsed = _parse_score_value(value)
                confidence = 5.0 if parsed is None else parsed
            
            elif label == "summary":
                summary = value
        
        # Ensure all criteria have scores
        for criterion in criteria:
            criterion_lower = criterion.lower()
            if criterion_lower not in scores:
                scores[criterion_lower] = {agent_a_name: 5.0, agent_b_name: 5.0}
                reasoning[criterion_lower] = "No specific evaluation provided"
        
        return {
            "scores": scores,
            "reasoning": reasoning,
            "winner": winner,
            "confidence": confidence,
            "summary": summary
        }

class ComparisonEval(BaseEvaluator):
    """
    Evaluator for comparing two agent outputs side-by-side.
    
    Provides A/B testing capabilities and detailed comparison across multiple criteria.
    """
    
    def __init__(
        self,
        input_text: str,
        agent_a: Optional["Agent"] = None,
        agent_b: Optional["Agent"] = None,
        output_a: Optional[str] = None,
        output_b: Optional[str] = None,
        criteria: List[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        **kwargs
    ):
        """
        Initialize comparison evaluator.
        
        Args:
            input_text: Input prompt for both agents
            agent_a: First agent (if not providing output_a directly)
            agent_b: Second agent (if not providing output_b directly)
            output_a: Pre-generated output A (if not using agent_a)
            output_b: Pre-generated output B (if not using agent_b)
            criteria: List of evaluation criteria (default: ["accuracy", "clarity", "helpfulness"])
            model: LLM model for evaluation
            temperature: Temperature for evaluation LLM
        """
        super().__init__(**kwargs)
        
        self.input_text = input_text
        self.agent_a = agent_a
        self.agent_b = agent_b
        self.output_a = output_a
        self.output_b = output_b
        self.criteria = criteria or ["accuracy", "clarity", "helpfulness"]
        
        # Validation
        if not ((agent_a and agent_b) or (output_a and output_b)):
            raise ValueError("Must provide either (agent_a, agent_b) or (output_a, output_b)")
        
        self.grader = ComparisonGrader(
            model=model,
            temperature=temperature
        )
    
    def run(self, print_summary: bool = True) -> ComparisonResult:
        """
        Run the comparison evaluation.
        
        Args:
            print_summary: Print detailed results
            
        Returns:
            ComparisonResult with detailed comparison analysis
        """
        self.before_run()
        start_time = time.time()
        
        try:
            # Generate outputs if needed
            output_a, agent_a_name = self._get_output_a()
            output_b, agent_b_name = self._get_output_b()
            # The scores are kept by name, so each side needs its own.
            agent_a_name, agent_b_name = agent_a_name or "Agent_A", agent_b_name or "Agent_B"
            if agent_a_name == agent_b_name:
                agent_a_name, agent_b_name = f"{agent_a_name} (A)", f"{agent_b_name} (B)"
            
            # Run comparison
            comparison_data = self.grader.compare_outputs(
                input_text=self.input_text,
                output_a=output_a,
                output_b=output_b,
                agent_a_name=agent_a_name,
                agent_b_name=agent_b_name,
                criteria=self.criteria
            )
            
            # Calculate overall scores
            overall_score_a = self._calculate_overall_score(comparison_data["scores"], agent_a_name)
            overall_score_b = self._calculate_overall_score(comparison_data["scores"], agent_b_name)
            
            result = ComparisonResult(
                input_text=self.input_text,
                output_a=output_a,
                output_b=output_b,
                agent_a_name=agent_a_name,
                agent_b_name=agent_b_name,
                criteria=self.criteria,
                scores=comparison_data["scores"],
                reasoning=comparison_data["reasoning"],
                winner=comparison_data["winner"],
                overall_score_a=overall_score_a,
                overall_score_b=overall_score_b,
                confidence=comparison_data["confidence"],
                duration=time.time() - start_time,
                error=comparison_data.get("error"),
            )
            
            if print_summary:
                self._print_summary(result)
            
            self.after_run(result)
            return result
            
        except Exception as e:
            logger.error(f"ComparisonEval failed: {e}")
            raise
    
    def _get_output_a(self) -> tuple:
        """Get output A and agent name."""
        if self.output_a:
            return self.output_a, "Agent_A"
        elif self.agent_a:
            from ..agent.chat_mixin import _chat_or_raise
            output = _chat_or_raise(self.agent_a, self.input_text, _method="start")
            return str(output), self.agent_a.name
        else:
            raise ValueError("No output_a or agent_a provided")
    
    def _get_output_b(self) -> tuple:
        """Get output B and agent name."""
        if self.output_b:
            return self.output_b, "Agent_B"
        elif self.agent_b:
            from ..agent.chat_mixin import _chat_or_raise
            output = _chat_or_raise(self.agent_b, self.input_text, _method="start")
            return str(output), self.agent_b.name
        else:
            raise ValueError("No output_b or agent_b provided")
    
    def _calculate_overall_score(self, scores: Dict[str, Dict[str, float]], agent_name: str) -> float:
        """Calculate overall score for an agent across all criteria."""
        if not scores:
            return 0.0
        
        total_score = 0.0
        count = 0
        
        for criterion_scores in scores.values():
            if agent_name in criterion_scores:
                total_score += criterion_scores[agent_name]
                count += 1
        
        return total_score / count if count > 0 else 0.0
    
    def _print_summary(self, result: ComparisonResult) -> None:
        """Print detailed comparison summary."""
        print(f"\n{'='*80}")
        print(f"Comparison Evaluation Results")
        print(f"{'='*80}")
        print(f"Input: {result.input_text[:100]}{'...' if len(result.input_text) > 100 else ''}")
        print(f"Duration: {result.duration:.2f}s")
        if result.error:
            print(f"❌ No comparison took place: {result.error}")
        print()
        
        # Overall scores
        print(f"Overall Scores:")
        print(f"  🤖 {result.agent_a_name}: {result.overall_score_a:.1f}/10")
        print(f"  🤖 {result.agent_b_name}: {result.overall_score_b:.1f}/10")
        print()
        
        # Winner
        winner_icon = "🏆" if result.winner != "tie" else "🤝"
        winner_text = {
            "agent_a": result.agent_a_name,
            "agent_b": result.agent_b_name,
            "tie": "Tie"
        }.get(result.winner, result.winner)
        print(f"Winner: {winner_icon} {winner_text} (Confidence: {result.confidence:.1f}/10)")
        print()
        
        # Detailed scores by criteria
        print("Detailed Scores by Criteria:")
        for criterion in result.criteria:
            criterion_lower = criterion.lower()
            if criterion_lower in result.scores:
                scores = result.scores[criterion_lower]
                score_a = scores.get(result.agent_a_name, 0)
                score_b = scores.get(result.agent_b_name, 0)
                reasoning = result.reasoning.get(criterion_lower, "No reasoning provided")
                
                print(f"  📊 {criterion.title()}:")
                print(f"    {result.agent_a_name}: {score_a:.1f}/10")
                print(f"    {result.agent_b_name}: {score_b:.1f}/10")
                print(f"    Reasoning: {reasoning}")
                print()
        
        print(f"{'='*80}\n")