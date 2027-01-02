"""
Condition Evaluator - Shared condition evaluation logic.

This module provides the shared condition evaluation logic used by both
AgentFlow (string-based conditions) and AgentTeam (dict-based routing).

The implementation is extracted from workflows.py _evaluate_condition()
to enable DRY condition handling across the codebase.
"""
import operator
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
    
    def _lookup(self, context: Dict[str, Any]):
        """Return ``(found, targets)`` for the context decision.

        String decisions match route keys case-insensitively and ignore
        surrounding whitespace on both sides, so a route declared as
        ``"Approved"`` matches an LLM answer of ``" approved\\n"``.
        Non-string decisions and keys keep exact matching. When two route
        keys normalise to the same string, the later one wins, mirroring
        duplicate keys in a dict literal.
        """
        decision = context.get(self.key, "")
        if not isinstance(decision, str):
            try:
                return decision in self.routes, self.routes.get(decision, [])
            except TypeError:
                # Unhashable decision (e.g. a list from a parsed answer)
                # can never be a route key.
                return False, []
        wanted = decision.strip().lower()
        found = False
        targets: Any = []
        for route_key, route_targets in self.routes.items():
            if isinstance(route_key, str) and route_key.strip().lower() == wanted:
                found = True
                targets = route_targets
        return found, targets

    def evaluate(self, context: Dict[str, Any]) -> bool:
        """
        Check if the context contains a valid routing decision.

        Args:
            context: Dictionary containing the decision key.

        Returns:
            True if decision value matches a route key.
        """
        return self._lookup(context)[0]

    def get_target(self, context: Dict[str, Any]) -> List[str]:
        """
        Get target tasks based on the decision value.

        Args:
            context: Dictionary containing the decision key.

        Returns:
            List of target task names, or empty list if no match.
        """
        targets = self._lookup(context)[1]
        if isinstance(targets, str):
            return [targets]
        # Copy so callers cannot mutate the route table through the result.
        return list(targets) if targets else []
    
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

        match = _OPERATOR.search(masked)
        if not match:
            value = _resolve_operand(condition, variables, previous_output)
            if _NUMBER.fullmatch(value):
                return float(value) != 0
            return bool(value) and value.lower() != 'false'

        op = match.group()
        left_template = condition[:match.start()].strip()
        right_template = condition[match.end():].strip()
        left = _resolve_operand(left_template, variables, previous_output)
        right = _resolve_operand(right_template, variables, previous_output)
        # A new template operand after "and"/"or" denotes another
        # expression. Bare text there may be part of a literal operand.
        parts = _COMPOUND.split(masked[match.end():])[1:]
        if any(part.lstrip().startswith("\0") and _OPERATOR.search(part) for part in parts):
            logger.warning("Compound conditions ('and'/'or') are not supported: %r", condition)
            return False

        if not left or not right:
            return False
        if op == ' contains ':
            return right.lower() in left.lower()
        if op == ' in ':
            return left.lower() in right.lower()

        if _NUMBER.fullmatch(left) and _NUMBER.fullmatch(right):
            return _COMPARISONS[op](float(left), float(right))
        if op in ('==', '!='):
            # Normalize a real boolean only when it is compared with a bare
            # boolean literal. Values supplied as strings keep text equality.
            if right_template.lower() in _BOOLEANS and _is_boolean_variable(left_template, variables, previous_output):
                left, right = left.lower(), right.lower()
            elif left_template.lower() in _BOOLEANS and _is_boolean_variable(right_template, variables, previous_output):
                left, right = left.lower(), right.lower()
            return _COMPARISONS[op](left, right)

        # Numeric comparisons cannot have prose as an operand. Warn when
        # the template appears to contain a second comparison, while
        # preserving literal text on the right of equality and membership.
        if any(_OPERATOR.search(part) for part in parts):
            logger.warning(
                "Compound conditions ('and'/'or') are not supported: %r", condition
            )
        return False

    except Exception as e:
        logger.warning(f"Condition evaluation failed for '{condition}': {e}")
        return False


_PLACEHOLDER = re.compile(r'\{\{([^}]+)\}\}')
# Operands may carry an exponent because str(float) writes very small or
# large values that way (0.00003 -> "3e-05").
_NUMBER = re.compile(r'^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$')
# Select the first operator by position. At that position prefer the
# two-character comparison tokens over their one-character prefixes.
_OPERATOR = re.compile(r' contains | in |>=|<=|==|!=|>|<')
_COMPARISONS = {
    '>=': operator.ge,
    '<=': operator.le,
    '==': operator.eq,
    '!=': operator.ne,
    '>': operator.gt,
    '<': operator.lt,
}
_COMPOUND = re.compile(r'\s(?:and|or)\s', re.IGNORECASE)
_BOOLEANS = frozenset({'true', 'false'})


def _variable_value(name: str, variables: Dict[str, Any]) -> Any:
    value: Any = variables
    for part in name.split('.'):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def _is_boolean_variable(
    template: str, variables: Dict[str, Any], previous_output: Optional[str]
) -> bool:
    match = _PLACEHOLDER.fullmatch(template)
    if not match:
        return False
    name = match.group(1).strip()
    if name == 'previous_output' and previous_output is not None:
        return isinstance(previous_output, bool)
    return isinstance(_variable_value(name, variables), bool)


def _resolve_operand(
    text: str, variables: Dict[str, Any], previous_output: Optional[str]
) -> str:
    """Substitute {{var}} / {{a.b}} placeholders in one operand and strip it."""
    def replace(match: "re.Match[str]") -> str:
        name = match.group(1).strip()
        if name == 'previous_output' and previous_output is not None:
            return str(previous_output)
        value = _variable_value(name, variables)
        return "" if value is None else str(value)

    return _PLACEHOLDER.sub(replace, text).strip()
