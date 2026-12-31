"""
Tests for ComparisonEval - side-by-side comparison evaluator.
"""

import pytest
from unittest.mock import Mock, patch
from praisonaiagents.eval.comparison import ComparisonEval, ComparisonResult, ComparisonGrader

class TestComparisonGrader:
    """Test the ComparisonGrader class."""
    
    def test_init_default_params(self):
        """Test ComparisonGrader initialization with defaults."""
        grader = ComparisonGrader()
        assert grader.temperature == 0.1
        assert grader.max_tokens == 1000
    
    def test_init_custom_params(self):
        """Test ComparisonGrader initialization with custom parameters."""
        grader = ComparisonGrader(model="gpt-4", temperature=0.2, max_tokens=500)
        assert grader.temperature == 0.2
        assert grader.max_tokens == 500
    
    @patch.object(ComparisonGrader, '_make_llm_call')
    def test_compare_outputs_success(self, mock_llm_call):
        """Test successful output comparison."""
        # Mock LLM response
        mock_llm_call.return_value = """
Criterion: accuracy
Output A Score: 8
Output B Score: 6
Reasoning: Output A is more accurate

Criterion: clarity  
Output A Score: 7
Output B Score: 9
Reasoning: Output B is clearer

Final Assessment:
Overall Winner: A
Confidence: 8
Summary: A wins on accuracy
"""
        
        grader = ComparisonGrader()
        result = grader.compare_outputs(
            input_text="Test input",
            output_a="Output A text",
            output_b="Output B text",
            agent_a_name="Agent A",
            agent_b_name="Agent B",
            criteria=["accuracy", "clarity"]
        )
        
        assert result["winner"] == "agent_a"
        assert result["confidence"] == 8.0
        assert "accuracy" in result["scores"]
        assert result["scores"]["accuracy"]["Agent A"] == 8.0
        assert result["scores"]["clarity"]["Agent B"] == 9.0
    
    @patch.object(ComparisonGrader, '_make_llm_call')
    def test_compare_outputs_error_handling(self, mock_llm_call):
        """Test error handling in comparison."""
        mock_llm_call.side_effect = Exception("LLM error")
        
        grader = ComparisonGrader()
        result = grader.compare_outputs(
            input_text="Test input",
            output_a="Output A text",
            output_b="Output B text", 
            agent_a_name="Agent A",
            agent_b_name="Agent B",
            criteria=["accuracy"]
        )
        
        assert result["winner"] == "tie"
        assert result["confidence"] == 1.0
        assert "accuracy" in result["scores"]

def _judge(text, criteria=("accuracy",), names=("concise", "detailed")):
    grader = ComparisonGrader()
    with patch.object(ComparisonGrader, "_make_llm_call", return_value=text):
        return grader.compare_outputs("in", "out a", "out b", *names, list(criteria))


class TestComparisonParsing:
    """Judges rarely return the requested format verbatim."""

    @pytest.mark.parametrize("a, b, confidence", [
        ("9", "2", "8"),
        ("9/10", "2/10", "8/10"),
        ("[9]", "[2]", "[8]"),
        ("**9**", "**2**", "**8**"),
        ("9 (strong)", "2 (weak)", "8 (high)"),
    ])
    @pytest.mark.parametrize("label", ["{}:", "**{}:**", "- **{}**:", "### {}:"])
    def test_decorated_fields(self, label, a, b, confidence):
        fields = [
            ("Criterion", "Accuracy"), ("Output A Score", a), ("Output B Score", b),
            ("Reasoning", "A is right"), ("Overall Winner", "A"),
            ("Confidence", confidence), ("Summary", "A wins"),
        ]
        result = _judge("\n".join(f"{label.format(k)} {v}" for k, v in fields))

        assert result["scores"] == {"accuracy": {"concise": 9.0, "detailed": 2.0}}
        assert result["reasoning"] == {"accuracy": "A is right"}
        assert result["winner"] == "agent_a"
        assert result["confidence"] == 8.0
        assert result["summary"] == "A wins"

    @pytest.mark.parametrize("requested, line", [
        ("accuracy", "**Criterion:** **Accuracy**"),
        ("accuracy", "Criterion: [Accuracy]"),
        ("[Accuracy]", "Criterion: [accuracy]"),
    ])
    def test_decorated_criterion_name(self, requested, line):
        result = _judge(f"{line}\nOutput A Score: 9\nOutput B Score: 2", criteria=(requested,))

        assert result["scores"] == {requested.lower(): {"concise": 9.0, "detailed": 2.0}}

    def test_unrequested_criterion_keeps_the_other_scores(self):
        result = _judge(
            "Criterion: accuracy\nOutput A Score: 9\nOutput B Score: 2\nReasoning: ok\n"
            "Criterion: tone\nOutput A Score: 1\nOutput B Score: 10\nReasoning: extra\n"
            "Overall Winner: A\nConfidence: 8"
        )

        assert result["scores"] == {"accuracy": {"concise": 9.0, "detailed": 2.0}}
        assert result["reasoning"] == {"accuracy": "ok"}
        assert result["winner"] == "agent_a"

    @pytest.mark.parametrize("text, expected", [
        ("A", "agent_a"),
        ("[B]", "agent_b"),
        ("Output A", "agent_a"),
        ("agent_b", "agent_b"),
        ("A (concise)", "agent_a"),
        ("Output B (detailed)", "agent_b"),
        ("Agent A is better", "agent_a"),
        ("detailed", "agent_b"),
        ("Tie", "tie"),
        ("A tie", "tie"),
        ("Both", "tie"),
        ("A/B", "tie"),
        ("Output A and Output B are equal", "tie"),
        ("Output B and Output A are equal", "tie"),
        ("Output A (concise) and Output B (detailed) are equal", "tie"),
        ("Output A and B are equal", "tie"),
        ("Output A or Output B", "tie"),
        ("Output A & Output B", "tie"),
        ("Output A = Output B", "tie"),
        ("Output A/Output B", "tie"),
        ("Output A (short answer) and Output B (long answer) are equal", "tie"),
        ("Output A and B have equal scores", "tie"),
        ("Output A and Output B are close, but Output A wins on accuracy", "agent_a"),
        ("Output A and Output B are close, but Output B is better", "agent_b"),
        ("Output A and Output B are equal, but neither is good", "tie"),
        ("Output A is better than Output B", "agent_a"),
        ("Output B and a clear margin", "agent_b"),
        ("a close call", "tie"),
        ("unclear", "tie"),
    ])
    def test_winner(self, text, expected):
        assert _judge(f"Overall Winner: {text}")["winner"] == expected

    @pytest.mark.parametrize("names", [(None, None), (None, "detailed")])
    def test_unnamed_agents(self, names):
        assert _judge("Overall Winner: A\nConfidence: 8", names=names)["winner"] == "agent_a"
        assert _judge("Overall Winner:", names=names)["winner"] == "tie"

    def test_winner_name_is_not_read_as_a_label_or_tie(self):
        names = ("agent_beta", "Katie")
        assert _judge("Overall Winner: agent_beta", names=names)["winner"] == "agent_a"
        assert _judge("Overall Winner: Katie", names=names)["winner"] == "agent_b"

        names = ("Both Labs", "Output A Research")
        assert _judge("Overall Winner: A (Both Labs)", names=names)["winner"] == "agent_a"
        assert _judge("Overall Winner: Both Labs", names=names)["winner"] == "agent_a"
        assert _judge("Overall Winner: Output A Research", names=names)["winner"] == "agent_b"
        assert _judge("Overall Winner: Output A", names=names)["winner"] == "agent_a"
        assert _judge("Overall Winner: Both", names=names)["winner"] == "tie"

    @pytest.mark.parametrize("names, text, expected", [
        (("Both Labs", "Output A Research"), "Output A Research (higher accuracy)", "agent_b"),
        (("gpt-4", "gpt-4 - pro"), "gpt-4 - pro: clearer", "agent_b"),
        (("gpt", "gpt-4"), "gpt - shorter", "agent_a"),
        (("_agent_b", "detailed"), "_agent_b", "agent_a"),
        (("concise", "detailed"), "_detailed_", "agent_b"),
        (("Tie", "detailed"), "Tie", "tie"),
        (("concise", "detailed"), "A, not both", "agent_a"),
        (("concise", "detailed"), "Agent B - not a tie", "agent_b"),
        (("concise", "detailed"), "Concise, tied with Detailed", "tie"),
        (("concise", "detailed"), "Concise (not tied, both were clear)", "agent_a"),
        (("concise", "detailed"), "_Output B_", "agent_b"),
    ])
    def test_winner_with_names_and_remarks(self, names, text, expected):
        assert _judge(f"Overall Winner: {text}", names=names)["winner"] == expected

    def test_missing_score_falls_back_to_the_middle(self):
        result = _judge("Criterion: accuracy\nOutput A Score: 9")
        assert result["scores"]["accuracy"] == {"concise": 9.0, "detailed": 5.0}


class TestComparisonEval:
    """Test the ComparisonEval class."""
    
    def test_init_with_agents(self):
        """Test initialization with agents."""
        agent_a = Mock()
        agent_a.name = "Agent A"
        agent_b = Mock()
        agent_b.name = "Agent B"
        
        evaluator = ComparisonEval(
            input_text="Test input",
            agent_a=agent_a,
            agent_b=agent_b
        )
        
        assert evaluator.input_text == "Test input"
        assert evaluator.agent_a == agent_a
        assert evaluator.agent_b == agent_b
    
    def test_init_with_outputs(self):
        """Test initialization with pre-generated outputs."""
        evaluator = ComparisonEval(
            input_text="Test input",
            output_a="Output A",
            output_b="Output B"
        )
        
        assert evaluator.output_a == "Output A"
        assert evaluator.output_b == "Output B"
    
    def test_init_validation_error(self):
        """Test validation error when neither agents nor outputs provided."""
        with pytest.raises(ValueError, match="Must provide either"):
            ComparisonEval(input_text="Test input")
    
    @patch.object(ComparisonGrader, 'compare_outputs')
    def test_run_with_outputs(self, mock_compare):
        """Test running evaluation with pre-generated outputs."""
        # Mock comparison result
        mock_compare.return_value = {
            "scores": {"accuracy": {"Agent_A": 8.0, "Agent_B": 6.0}},
            "reasoning": {"accuracy": "A is better"},
            "winner": "agent_a",
            "confidence": 8.0,
            "summary": "A wins"
        }
        
        evaluator = ComparisonEval(
            input_text="Test input",
            output_a="Output A",
            output_b="Output B",
            criteria=["accuracy"]
        )
        
        result = evaluator.run(print_summary=False)
        
        assert isinstance(result, ComparisonResult)
        assert result.winner == "agent_a"
        assert result.overall_score_a == 8.0
        assert result.overall_score_b == 6.0
        assert result.confidence == 8.0
    
    @patch.object(ComparisonGrader, 'compare_outputs')
    def test_run_with_agents(self, mock_compare):
        """Test running evaluation with agents."""
        # Mock agents
        agent_a = Mock()
        agent_a.name = "Test Agent A"
        agent_a.start.return_value = "Agent A response"
        
        agent_b = Mock()
        agent_b.name = "Test Agent B"
        agent_b.start.return_value = "Agent B response"
        
        # Mock comparison result
        mock_compare.return_value = {
            "scores": {"helpfulness": {"Test Agent A": 7.0, "Test Agent B": 8.0}},
            "reasoning": {"helpfulness": "B is more helpful"},
            "winner": "agent_b",
            "confidence": 7.0,
            "summary": "B wins"
        }
        
        evaluator = ComparisonEval(
            input_text="Help me",
            agent_a=agent_a,
            agent_b=agent_b,
            criteria=["helpfulness"]
        )
        
        result = evaluator.run(print_summary=False)
        
        # Verify agents were called
        agent_a.start.assert_called_once_with("Help me")
        agent_b.start.assert_called_once_with("Help me")
        
        assert result.winner == "agent_b"
        assert result.agent_a_name == "Test Agent A"
        assert result.agent_b_name == "Test Agent B"

class TestComparisonResult:
    """Test the ComparisonResult dataclass."""
    
    def test_result_to_dict(self):
        """Test converting result to dictionary."""
        result = ComparisonResult(
            input_text="Test input",
            output_a="Output A",
            output_b="Output B",
            agent_a_name="Agent A",
            agent_b_name="Agent B",
            criteria=["accuracy", "clarity"],
            scores={"accuracy": {"Agent A": 8.0, "Agent B": 6.0}},
            reasoning={"accuracy": "A is better"},
            winner="agent_a",
            overall_score_a=8.0,
            overall_score_b=6.0,
            confidence=8.0,
            duration=1.5
        )
        
        result_dict = result.to_dict()
        
        assert result_dict["input_text"] == "Test input"
        assert result_dict["winner"] == "agent_a"
        assert result_dict["outputs"]["Agent A"] == "Output A"
        assert result_dict["overall_scores"]["Agent A"] == 8.0
        assert result_dict["duration"] == 1.5

@pytest.mark.integration
class TestComparisonEvalIntegration:
    """Integration tests for ComparisonEval."""
    
    def test_smoke_test(self):
        """Basic smoke test that evaluator can be instantiated."""
        evaluator = ComparisonEval(
            input_text="What is 2+2?",
            output_a="The answer is 4",
            output_b="2 plus 2 equals 4"
        )
        
        assert evaluator.input_text == "What is 2+2?"
        assert evaluator.criteria == ["accuracy", "clarity", "helpfulness"]  # defaults



class TestWrongWinners:
    """The judge names the losing side first, the names clash, or there is no judge."""

    @pytest.mark.parametrize("text, expected", [
        ("Output B is worse than Output A", "agent_a"),
        ("Output A loses to Output B", "agent_b"),
        ("Output A is weaker than Output B", "agent_b"),
        ("Output B is clearly worse", "agent_a"),
        ("Output B (detailed) is much less accurate", "agent_a"),
        ("Output A is not as good as Output B", "agent_b"),
        ("Output B is the loser", "agent_a"),
        ("**Output A** is inferior", "agent_b"),
        # Not clear enough to name a winner.
        ("Output B is not worse than Output A", "tie"),
        ("Output A is not better than Output B", "tie"),
        ("Output A did not win", "tie"),
        ("Output A is worse on style, but wins overall", "tie"),
        # A remark about the winner does not turn it into the loser.
        ("Output A, less wordy", "agent_a"),
        ("Output A - B is worse", "agent_a"),
        ("Output A wins, no errors", "agent_a"),
        ("Output A is less wordy", "agent_a"),
        ("Output A is better, Output B is worse", "agent_a"),
    ])
    def test_a_losing_side_named_first(self, text, expected):
        assert _judge(f"Overall Winner: {text}")["winner"] == expected

    @staticmethod
    def _run(name_a, name_b, reply, **kwargs):
        agents = [Mock(), Mock()]
        for agent, name in zip(agents, (name_a, name_b)):
            agent.name = name
            agent.start.return_value = "output"
        with patch.object(ComparisonGrader, "_make_llm_call", **reply):
            return ComparisonEval(
                input_text="q", agent_a=agents[0], agent_b=agents[1], criteria=["Accuracy"],
            ).run(**{"print_summary": False, **kwargs})

    @pytest.mark.parametrize("names, shown", [
        ((None, None), ("Agent_A", "Agent_B")),
        (("", "detailed"), ("Agent_A", "detailed")),
        (("bot", "bot"), ("bot (A)", "bot (B)")),
        ((None, "Agent_A"), ("Agent_A (A)", "Agent_A (B)")),
        (("bot", "helper"), ("bot", "helper")),
    ])
    def test_each_side_keeps_its_own_score(self, names, shown):
        reply = "Criterion: accuracy\nOutput A Score: 9\nOutput B Score: 2\nOverall Winner: {}\nConfidence: 8"
        for winner in ("A", shown[0]):
            result = self._run(*names, {"return_value": reply.format(winner)})
            assert (result.agent_a_name, result.agent_b_name) == shown
            assert (result.overall_score_a, result.overall_score_b) == (9.0, 2.0)
            assert result.winner == "agent_a"
            assert result.error is None
            saved = result.to_dict()
            assert saved["overall_scores"] == {shown[0]: 9.0, shown[1]: 2.0}
            assert set(saved["outputs"]) == set(shown)
            assert "error" not in saved

    def test_a_judge_that_cannot_be_reached_is_reported(self, capsys):
        result = self._run("a", "b", {"side_effect": ConnectionError("no route")}, print_summary=True)
        assert result.winner == "tie"
        assert result.error == "no route"
        assert result.to_dict()["error"] == "no route"
        assert result.reasoning["accuracy"].startswith("Error during evaluation")
        assert "No comparison took place: no route" in capsys.readouterr().out
