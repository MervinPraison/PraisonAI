"""
Condition Evaluator - Shared condition evaluation logic.

This module provides the shared condition evaluation logic used by both
AgentFlow (string-based conditions) and AgentTeam (dict-based routing).

The implementation is extracted from workflows.py _evaluate_condition()
to enable DRY condition handling across the codebase.
"""
import re
from praisonaiagents._logging import get_logger
from typing import Dict, Any, List, Optional

logger = get_logger(__name__)

class ExpressionCondition:
    """
    String-based condition evaluator for expressions like "{{score}} > 80".
    
    Supports:
        - Numeric comparison: "{{var}} > 80", "{{var}} >= 50", "{{var}} < 10"
        - String equality: "{{var}} == approved", "{{var}} != rejected"
        - Contains check: "error in {{message}}", "{{status}} contains success"
        - Boolean: "{{flag}}" (truthy check)
        - Nested property: "{{item.score}} >= 60"
    
    Example:
        ```python
        cond = ExpressionCondition("{{score}} > 80")
        result = cond.evaluate({"score": 90})  # True
        ```
    """
    
    def __init__(self, expression: str):
        """
        Initialize with a condition expression.
        
        Args:
            expression: Condition string with {{var}} placeholders.
        """
        self.expression = expression
    
    def evaluate(self, context: Dict[str, Any]) -> bool:
        """
        Evaluate the condition against the given context.
        
        Args:
            context: Dictionary containing variables for evaluation.
                     Special key 'previous_output' is also substituted.
            
        Returns:
            Boolean result of condition evaluation.
            Returns False on evaluation errors (fail-safe).
        """
        return evaluate_condition(
            self.expression,
            context,
            previous_output=context.get('previous_output')
        )
    
    def __repr__(self) -> str:
        return f"ExpressionCondition({self.expression!r})"

class DictCondition:
    """
    Dict-based condition evaluator for routing decisions.
    
    Used by AgentTeam for task routing based on decision keys.
    
    Example:
        ```python
        cond = DictCondition(
            {"approved": ["publish"], "rejected": ["revise"]},
            key="decision"
        )
        result = cond.evaluate({"decision": "approved"})  # True
        targets = cond.get_target({"decision": "approved"})  # ["publish"]
        ```
    """
    
    def __init__(self, routes: Dict[str, List[str]], key: str = "decision"):
        """
        Initialize with routing configuration.
        
        Args:
            routes: Dict mapping decision values to target task lists.
            key: Context key to read decision value from.
        """
        self.routes = routes
        self.key = key
    
    def evaluate(self, context: Dict[str, Any]) -> bool:
        """
        Check if the context contains a valid routing decision.
        
        Args:
            context: Dictionary containing the decision key.
            
        Returns:
            True if decision value matches a route key.
        """
        decision = context.get(self.key, "")
        if isinstance(decision, str):
            decision = decision.lower()
        return decision in self.routes
    
    def get_target(self, context: Dict[str, Any]) -> List[str]:
        """
        Get target tasks based on the decision value.
        
        Args:
            context: Dictionary containing the decision key.
            
        Returns:
            List of target task names, or empty list if no match.
        """
        decision = context.get(self.key, "")
        if isinstance(decision, str):
            decision = decision.lower()
        targets = self.routes.get(decision, [])
        if isinstance(targets, str):
            return [targets]
        return targets if targets else []
    
    def __repr__(self) -> str:
        return f"DictCondition(routes={self.routes!r}, key={self.key!r})"

def evaluate_condition(
    condition: str,
    variables: Dict[str, Any],
    previous_output: Optional[str] = None
) -> bool:
    """
    Evaluate a condition expression with variable substitution.
    
    This is the shared condition evaluation function used by both
    AgentFlow and AgentTeam. It supports various condition formats.
    
    Supported formats:
        - Numeric comparison: "{{var}} > 80", "{{var}} >= 50", "{{var}} < 10"
        - String equality: "{{var}} == approved", "{{var}} != rejected"
        - Contains check: "error in {{message}}", "{{status}} contains success"
        - Boolean: "{{flag}}" (truthy check)
        - Nested property: "{{item.score}} >= 60"
    
    Args:
        condition: Condition expression with {{var}} placeholders.
        variables: Dictionary containing variables for substitution.
        previous_output: Optional output from previous step (substitutes {{previous_output}}).
        
    Returns:
        Boolean result of condition evaluation.
        Returns False on evaluation errors (fail-safe).
    
    Example:
        ```python
        result = evaluate_condition("{{score}} > 80", {"score": 90})  # True
        result = evaluate_condition("{{status}} == approved", {"status": "approved"})  # True
        result = evaluate_condition("error in {{message}}", {"message": "An error occurred"})  # True
        ```
    """
    try:
        # The operator is found in the *template* only, with placeholders
        # masked out, so text substituted from a value (e.g. an LLM answer
        # containing " in " or "==") can never be taken as the operator.
        masked = _PLACEHOLDER.sub(lambda m: "\0" * len(m.group(0)), condition)

        for op in _COMPARISON_OPS:
            idx = masked.find(op)
            if idx == -1:
                continue
            if sum(
                any(o in part for o in _COMPARISON_OPS)
                for part in _COMPOUND.split(masked)
            ) > 1:
                logger.warning(
                    "Compound conditions ('and'/'or') are not supported: %r", condition
                )
                return False
            left = _resolve_operand(condition[:idx], variables, previous_output)
            right = _resolve_operand(condition[idx + len(op):], variables, previous_output)
            # A missing operand fails safe instead of comparing against "".
            if not left or not right:
                return False
            if _NUMBER.match(left) and _NUMBER.match(right):
                lnum, rnum = float(left), float(right)
                return {
                    '>=': lnum >= rnum, '<=': lnum <= rnum, '==': lnum == rnum,
                    '!=': lnum != rnum, '>': lnum > rnum, '<': lnum < rnum,
                }[op]
            if op == '==':
                return left == right
            if op == '!=':
                return left != right
            # Relational operator on non-numeric operands.
            return False

        # "status contains success" (haystack first) / "error in message" (needle first)
        for op, haystack_first in ((' contains ', True), (' in ', False)):
            idx = masked.find(op)
            if idx == -1:
                continue
            left = _resolve_operand(condition[:idx], variables, previous_output)
            right = _resolve_operand(condition[idx + len(op):], variables, previous_output)
            haystack, needle = (left, right) if haystack_first else (right, left)
            return needle.lower() in haystack.lower()

        # Truthy check: "", "false" and numeric zero are falsy.
        value = _resolve_operand(condition, variables, previous_output)
        if value.lower() == 'false':
            return False
        if _NUMBER.match(value):
            return float(value) != 0
        return bool(value)

    except Exception as e:
        logger.warning(f"Condition evaluation failed for '{condition}': {e}")
        return False


_PLACEHOLDER = re.compile(r'\{\{([^}]+)\}\}')
# Operands may carry an exponent because str(float) writes very small or
# large values that way (0.00003 -> "3e-05").
_NUMBER = re.compile(r'^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$')
# Two-character operators first so ">=" is not read as ">".
_COMPARISON_OPS = ('>=', '<=', '==', '!=', '>', '<')
_COMPOUND = re.compile(r'\s(?:and|or)\s', re.IGNORECASE)


def _resolve_operand(
    text: str, variables: Dict[str, Any], previous_output: Optional[str]
) -> str:
    """Substitute {{var}} / {{a.b}} placeholders in one operand and strip it."""
    def replace(match: "re.Match[str]") -> str:
        name = match.group(1).strip()
        if name == 'previous_output' and previous_output is not None:
            return str(previous_output)
        value: Any = variables
        for part in name.split('.'):
            value = value.get(part) if isinstance(value, dict) else None
        return "" if value is None else str(value)

    return _PLACEHOLDER.sub(replace, text).strip()
