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
    # Handle nested property access like {{item.score}}
    def get_nested_value(var_path: str, vars_dict: Dict[str, Any]) -> Any:
        parts = var_path.split('.')
        value = vars_dict
        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                return None
        return value
    
    def substitute(text: str) -> str:
        # First substitute {{previous_output}} if provided (before general variable substitution)
        if previous_output is not None:
            text = text.replace("{{previous_output}}", str(previous_output))

        # Find all {{var}} patterns and substitute
        matches = re.findall(r'\{\{([^}]+)\}\}', text)

        for var_name in matches:
            # Skip previous_output as it's already handled
            if var_name == 'previous_output':
                continue

            if '.' in var_name:
                # Nested property access
                value = get_nested_value(var_name, variables)
            else:
                value = variables.get(var_name)

            if value is None:
                value = ""

            # Replace the placeholder with the value
            placeholder = f"{{{{{var_name}}}}}"
            if isinstance(value, (int, float)):
                text = text.replace(placeholder, str(value))
            elif isinstance(value, bool):
                text = text.replace(placeholder, str(value).lower())
            else:
                text = text.replace(placeholder, str(value))
        return text

    substituted = substitute(condition)

    # A comparison operator in the *template* (not the substituted values)
    # is what makes this a comparison condition. When the template has no
    # operator, it is a plain flag/contains/truthy check and the comparison
    # parsers below must be skipped, otherwise a placeholder whose value
    # happens to look like a comparison (e.g. "{{flag}}" -> "5 < 3") would be
    # mis-parsed as a comparison instead of honoring the truthy-string path.
    template_has_comparison = re.search(r'>=|<=|==|!=|>|<', condition) is not None

    # Now evaluate the substituted condition
    try:
        # Handle different condition formats
        
        if template_has_comparison:
            # Check if we have unsubstituted empty values in comparisons
            # If a variable was missing, it becomes empty string which can cause issues
            if ' > ' in substituted or ' < ' in substituted or ' >= ' in substituted or ' <= ' in substituted:
                # Check for empty left side in comparison (missing variable)
                if substituted.strip().startswith('>') or substituted.strip().startswith('<'):
                    return False
                if substituted.strip().startswith('='):
                    return False
            
            # Numeric comparisons: "90 > 80", "50 >= 50", "10 < 20", etc.
            # Operands may carry an exponent because str(float) writes very
            # small or large values that way (0.00003 -> "3e-05").
            number = r'(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
            numeric_pattern = rf'^{number}\s*(>|>=|<|<=|==|!=)\s*{number}$'
            numeric_match = re.match(numeric_pattern, substituted.strip())
            if numeric_match:
                left = float(numeric_match.group(1))
                op = numeric_match.group(2)
                right = float(numeric_match.group(3))
                
                if op == '>':
                    return left > right
                if op == '>=':
                    return left >= right
                if op == '<':
                    return left < right
                if op == '<=':
                    return left <= right
                if op == '==':
                    return left == right
                if op == '!=':
                    return left != right
            
            # String equality: "approved == approved", "status != rejected"
            string_eq_pattern = r'^(.+?)\s*(==|!=)\s*(.+)$'
            string_match = re.match(string_eq_pattern, substituted.strip())
            if string_match:
                left = string_match.group(1).strip()
                op = string_match.group(2)
                right = string_match.group(3).strip()
                
                if op == '==':
                    return left == right
                if op == '!=':
                    return left != right
        
        # Contains check: "error in some message", "status contains success"
        # As with comparisons, the operator must come from the template, and the
        # template is split before substitution, so that a value containing
        # " in " or " contains " is never read as part of the expression.
        # Placeholders are masked (keeping their length) while looking for the
        # operator, so a key such as {{sign in status}} is not split either.
        masked = re.sub(r'\{\{[^}]+\}\}', lambda m: '_' * len(m.group()), condition)

        if ' in ' in masked:
            at = masked.index(' in ')
            needle = substitute(condition[:at]).strip()
            haystack = substitute(condition[at + len(' in '):]).strip()
            return needle.lower() in haystack.lower()
        
        if ' contains ' in masked:
            at = masked.index(' contains ')
            haystack = substitute(condition[:at]).strip()
            needle = substitute(condition[at + len(' contains '):]).strip()
            return needle.lower() in haystack.lower()
        
        # Boolean check: truthy evaluation
        # Handle "true", "false", "True", "False"
        if substituted.strip().lower() == 'true':
            return True
        if substituted.strip().lower() == 'false':
            return False

        # A comparison operator in the template survived every format-specific
        # check above, so the comparison it was meant to drive never matched
        # (e.g. a missing or non-numeric operand). Fail safe per this
        # function's own contract instead of treating the leftover operator
        # text as a truthy string. Plain flag values (no template operator)
        # are untouched and fall through to the truthy check below.
        if template_has_comparison:
            return False

        # Non-empty string is truthy
        return bool(substituted.strip())
        
    except Exception as e:
        logger.warning(f"Condition evaluation failed for '{condition}': {e}")
        return False
