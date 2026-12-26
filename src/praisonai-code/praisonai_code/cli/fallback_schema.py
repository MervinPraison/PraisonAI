"""
Basic RAG schema provider with hand-written validation.
"""

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional

from praisonaiagents.config.protocols import (
    CliMapping,
    ConfigSchemaProtocol,  # noqa: F401 -- public name
    PrecedenceChain,  # noqa: F401 -- public name
    ValidationResult,
)

from .unified_schema import RAGSchemaProvider


@dataclass
class BasicRAGSchema:
    """
    Basic RAG schema using dataclasses.
    
    Provides the same fields as UnifiedRAGSchema but with simpler validation.
    """
    collection: str = "default"
    top_k: int = 5
    hybrid: bool = False
    rerank: bool = False
    min_score: float = 0.0
    include_citations: bool = True
    max_context_tokens: int = 4000
    vector_store_provider: str = "chroma"
    vector_store_path: Optional[str] = None
    host: str = "127.0.0.1"
    port: int = 8080
    openai_compat: bool = False
    model: Optional[str] = None
    verbose: bool = False


class BasicRAGSchemaProvider(RAGSchemaProvider):
    """
    Basic schema provider: simpler validation, and defaults in the CLI mappings.
    """
    
    # This provider's flag map is public, and a replaced map is used
    _cli_flag_map = property(
        lambda self: self.cli_flag_map,
        lambda self, value: setattr(self, "cli_flag_map", value),
    )
    
    def __init__(self):
        super().__init__()
        self.schema_class = BasicRAGSchema
    
    def validate(self, config: Dict[str, Any]) -> ValidationResult:
        """Basic validation without Pydantic."""
        errors = []
        warnings = []
        
        # Check for unknown fields first
        known_fields = {
            "collection", "top_k", "hybrid", "rerank", "min_score", 
            "include_citations", "max_context_tokens", "vector_store_provider",
            "vector_store_path", "host", "port", "openai_compat", "model", "verbose"
        }
        unknown_fields = set(config.keys()) - known_fields
        if unknown_fields:
            for fld in unknown_fields:
                errors.append(f"Unknown field '{fld}'. Valid fields: {', '.join(sorted(known_fields))}")
        
        # Collection has a default, so it's not required to be present in input
        
        # Check value ranges
        if "top_k" in config:
            if not isinstance(config["top_k"], int) or config["top_k"] <= 0 or config["top_k"] > 100:
                errors.append("top_k must be an integer between 1 and 100")
        
        if "min_score" in config:
            if not isinstance(config["min_score"], (int, float)) or config["min_score"] < 0 or config["min_score"] > 1:
                errors.append("min_score must be a number between 0 and 1")
        
        if "port" in config:
            if not isinstance(config["port"], int) or config["port"] < 1000 or config["port"] > 65535:
                errors.append("port must be an integer between 1000 and 65535")
        
        if "vector_store_provider" in config:
            valid_providers = ["chroma", "pinecone", "weaviate", "qdrant"]
            if config["vector_store_provider"] not in valid_providers:
                errors.append(f"vector_store_provider must be one of: {valid_providers}")
        
        # Type checking
        bool_fields = ["hybrid", "rerank", "include_citations", "openai_compat", "verbose"]
        for field_name in bool_fields:
            if field_name in config and not isinstance(config[field_name], bool):
                errors.append(f"{field_name} must be a boolean (true/false)")
        
        is_valid = len(errors) == 0
        normalized = self.normalize_config(config) if is_valid else None
        
        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            normalized=normalized
        )
    
    def get_cli_mapping(self) -> List[CliMapping]:
        """Generate CLI mappings from schema."""
        # The full schema has the same fields; only the defaults are filled in here
        full = RAGSchemaProvider().get_cli_mapping()
        return [replace(m, default=getattr(BasicRAGSchema, m.field_name)) for m in full]
    
    def normalize_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize config by applying defaults."""
        return {**asdict(BasicRAGSchema()), **config}
    
    def get_schema_info(self) -> Dict[str, Any]:
        """Get schema metadata."""
        return {
            "name": "BasicRAGSchema",
            "description": "Basic unified schema for RAG configuration (fallback)",
            "fields": {
                "collection": {"type": "str", "description": "Collection name", "default": "default"},
                "top_k": {"type": "int", "description": "Number of results", "default": 5},
                "hybrid": {"type": "bool", "description": "Hybrid retrieval", "default": False},
                "rerank": {"type": "bool", "description": "Enable reranking", "default": False},
                "min_score": {"type": "float", "description": "Min score", "default": 0.0},
                "include_citations": {"type": "bool", "description": "Include citations", "default": True},
                "max_context_tokens": {"type": "int", "description": "Max context", "default": 4000},
                "vector_store_provider": {"type": "str", "description": "Vector store", "default": "chroma"},
                "host": {"type": "str", "description": "Host", "default": "127.0.0.1"},
                "port": {"type": "int", "description": "Port", "default": 8080},
                "model": {"type": "str", "description": "LLM model", "default": None},
                "verbose": {"type": "bool", "description": "Verbose", "default": False},
            },
            "precedence": ["cli_flags", "env_vars", "config_file", "defaults"],
        }


# Create the fallback provider
basic_rag_schema_provider = BasicRAGSchemaProvider()
