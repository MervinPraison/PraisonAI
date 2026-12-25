"""
Guardrail result classes for PraisonAI Agents.

This module provides the result types for guardrail validation,
following the same pattern as CrewAI for consistency.
"""

from typing import Any, Tuple, Union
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