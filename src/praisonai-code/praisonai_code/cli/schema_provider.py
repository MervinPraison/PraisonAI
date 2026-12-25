"""
The schema provider for PraisonAI unified configuration.
"""

from .fallback_schema import basic_rag_schema_provider  # noqa: F401 -- public name
from .unified_schema import RAGSchemaProvider, rag_schema_provider  # noqa: F401

PYDANTIC_AVAILABLE = True

__all__ = ['rag_schema_provider']
