"""
Guardrail result classes for PraisonAI Agents.

This module provides the result types for guardrail validation,
following the same pattern as CrewAI for consistency.
"""

import inspect
from types import UnionType
from typing import Any, Callable, Tuple, Union, get_args, get_origin
from pydantic import BaseModel, Field
from .retry import GuardrailRetry


class GuardrailResult(BaseModel):
    """Result of a guardrail validation."""
    
    success: bool = Field(description="Whether the guardrail check passed")
    # Agents and tasks take text or a TaskOutput; a workflow step can also take structured output.
    result: Any = Field(description="The result if modified, or None if unchanged")
    error: str = Field(default="", description="Error message if validation failed")
    
    @classmethod
    def from_tuple(cls, result: Union[bool, GuardrailRetry, Tuple[bool, Any]]) -> "GuardrailResult":
        """Create a GuardrailResult from what a guardrail function returned.
        
        Args:
            result: Tuple of (success, result_or_error), just the bool, or a
                returned (not raised) GuardrailRetry
            
        Returns:
            GuardrailResult: The structured result
        """
        if isinstance(result, GuardrailRetry):
            result = (False, result.feedback)
        if isinstance(result, (str, bytes, dict)):
            # Unpacking these would read two characters/keys as a verdict:
            # an unreadable verdict is an error, never an approval.
            raise TypeError(f"guardrail returned {type(result).__name__}; expected a verdict")
        success, data = (result, None) if isinstance(result, bool) else result
        
        if success:
            return cls(
                success=True,
                result=data,
                error=""
            )
        else:
            return cls(
                success=False,
                result=None,
                error=str(data) if data else "Guardrail validation failed"
            )


def is_verdict_annotation(annotation: Any) -> bool:
    """Whether a guardrail may declare this return type: what ``from_tuple`` reads, or a union of it."""
    if annotation in (bool, GuardrailResult, GuardrailRetry):
        return True
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, UnionType):
        return all(is_verdict_annotation(arg) for arg in args)
    return origin is tuple and len(args) == 2 and args[0] is bool


def check_guardrail_callable(guardrail: Callable, label: str) -> None:
    """Raise ValueError unless ``guardrail`` takes one required argument and declares a known verdict."""
    signature = inspect.signature(guardrail)
    required = [p for p in signature.parameters.values() if p.default is inspect.Parameter.empty]
    if len(required) != 1:
        raise ValueError(f"{label} must accept exactly one parameter (TaskOutput)")
    annotation = signature.return_annotation
    if annotation != inspect.Signature.empty and not is_verdict_annotation(annotation):
        raise ValueError(
            "If return type is annotated, it must be bool, GuardrailResult, GuardrailRetry or Tuple[bool, Any]")
