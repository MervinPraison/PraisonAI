from typing import List, Union, Optional, Dict, Any
from functools import cached_property
import importlib
import importlib.util

#: Names accepted for a chunking strategy that are not chunker ids themselves.
#: ``ChunkingStrategy.FIXED`` and ``.PARAGRAPH`` had no chunker at all, so they
#: silently did nothing; they now map onto the chunkers that implement them.
CHUNKER_ALIASES = {
    "fixed": "token",
    "paragraph": "recursive",
}


def normalize_chunker_type(name: str) -> str:
    """Map a user-facing chunking strategy name onto a chunker id."""
    if not name:
        return "recursive"
    key = str(name).strip().lower()
    key = CHUNKER_ALIASES.get(key, key)
    if key not in Chunking.CHUNKER_PARAMS:
        from ..config.parse_utils import make_preset_error
        raise make_preset_error(
            "chunking strategy", name,
            sorted(set(Chunking.CHUNKER_PARAMS) | set(CHUNKER_ALIASES)),
        )
    return key


class Chunking:
    """A unified class for text chunking with various chunking strategies."""
    
    CHUNKER_PARAMS = {
        'token': ['chunk_size', 'chunk_overlap', 'tokenizer'],
        'sentence': ['chunk_size', 'chunk_overlap', 'tokenizer_or_token_counter'],
        'recursive': ['chunk_size', 'tokenizer_or_token_counter'],
        'semantic': ['chunk_size', 'embedding_model'],
        'sdpm': ['chunk_size', 'embedding_model'],
        'late': ['chunk_size', 'embedding_model'],
        'code': ['chunk_size', 'tokenizer_or_token_counter'],
        'neural': ['chunk_size', 'tokenizer_or_token_counter'],
        'slumber': ['chunk_size', 'genie'],
    }
    
    @cached_property
    def SUPPORTED_CHUNKERS(self) -> Dict[str, Any]:
        """Lazy load chunker classes."""
        chunkers = {}
        try:
            from chonkie import TokenChunker
            chunkers['token'] = TokenChunker
        except ImportError:
            pass
        try:
            from chonkie import SentenceChunker
            chunkers['sentence'] = SentenceChunker
        except ImportError:
            pass
        try:
            from chonkie import SemanticChunker
            chunkers['semantic'] = SemanticChunker
        except ImportError:
            pass
        try:
            from chonkie import SDPMChunker
            chunkers['sdpm'] = SDPMChunker
        except ImportError:
            pass
        try:
            from chonkie import LateChunker
            chunkers['late'] = LateChunker
        except ImportError:
            pass
        try:
            from chonkie import RecursiveChunker
            chunkers['recursive'] = RecursiveChunker
        except ImportError:
            pass
        try:
            from chonkie import CodeChunker
            chunkers['code'] = CodeChunker
        except ImportError:
            pass
        try:
            from chonkie import NeuralChunker
            chunkers['neural'] = NeuralChunker
        except ImportError:
            pass
        try:
            from chonkie import SlumberChunker
            chunkers['slumber'] = SlumberChunker
        except ImportError:
            pass

        if not chunkers:
            raise ImportError(
                "chonkie package not found. Please install it using: pip install 'praisonaiagents[knowledge]'"
            )

        return chunkers

    def __init__(
        self,
        chunker_type: str = 'token',
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        tokenizer_or_token_counter: str = "gpt2",
        embedding_model: Optional[Union[str, Any]] = None,
        **kwargs
    ):
        """Initialize the Chunking class."""
        if chunker_type not in self.CHUNKER_PARAMS:
            raise ValueError(
                f"Unsupported chunker type: {chunker_type}. "
                f"Must be one of: {list(self.CHUNKER_PARAMS.keys())}"
            )
        
        self.chunker_type = chunker_type
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.tokenizer_or_token_counter = tokenizer_or_token_counter
        self._embedding_model = embedding_model
        self.kwargs = kwargs
        
        # Initialize these as None for lazy loading
        self._chunker = None
        self._embeddings = None
        
    @staticmethod
    def _import_auto_embeddings():
        """Import chonkie's AutoEmbeddings with an actionable error message.

        Only a genuinely missing ``chonkie`` package is translated into the
        install hint. If ``chonkie`` is installed but its import fails for a
        different reason (e.g. a missing transitive dependency), the original
        error is re-raised unchanged so the real cause is not masked.
        """
        try:
            from chonkie.embeddings import AutoEmbeddings
        except ImportError as e:
            try:
                has_chonkie = importlib.util.find_spec("chonkie") is not None
            except (ImportError, ValueError):
                has_chonkie = False
            if not has_chonkie:
                raise ImportError(
                    "chonkie package not found. Please install it using: pip install 'praisonaiagents[knowledge]'"
                ) from e
            raise
        return AutoEmbeddings

    @cached_property
    def embedding_model(self):
        """Lazy load the embedding model."""
        if self._embedding_model is None and self.chunker_type in ['semantic', 'sdpm', 'late']:
            return self._import_auto_embeddings().get_embeddings("all-MiniLM-L6-v2")
        elif isinstance(self._embedding_model, str):
            return self._import_auto_embeddings().get_embeddings(self._embedding_model)
        return self._embedding_model

    def _get_chunker_params(self) -> Dict[str, Any]:
        """Get the appropriate parameters for the current chunker type."""
        allowed_params = self.CHUNKER_PARAMS[self.chunker_type]
        params = {'chunk_size': self.chunk_size}
        
        if 'chunk_overlap' in allowed_params:
            params['chunk_overlap'] = self.chunk_overlap
            
        if 'tokenizer_or_token_counter' in allowed_params:
            params['tokenizer_or_token_counter'] = self.tokenizer_or_token_counter
        elif 'tokenizer' in allowed_params:
            params['tokenizer'] = self.tokenizer_or_token_counter
                
        if 'embedding_model' in allowed_params:
            params['embedding_model'] = self.embedding_model
            
        # Add any additional kwargs that are in allowed_params
        for key, value in self.kwargs.items():
            if key in allowed_params:
                params[key] = value
                
        return params

    @cached_property
    def chunker(self):
        """Lazy load the chunker instance."""
        if self._chunker is None:
            chunker_cls = self.SUPPORTED_CHUNKERS[self.chunker_type]
            common_params = self._get_chunker_params()
            try:
                self._chunker = chunker_cls(**common_params)
            except TypeError:
                # Chonkie API may have changed — retry with just chunk_size
                fallback_params = {'chunk_size': self.chunk_size}
                if 'embedding_model' in common_params:
                    fallback_params['embedding_model'] = common_params['embedding_model']
                try:
                    self._chunker = chunker_cls(**fallback_params)
                except TypeError:
                    # Last resort — no params
                    self._chunker = chunker_cls()
        
        return self._chunker
    
    # NOTE: OverlapRefinery is not supported, disabled for now
    # As soon as Chonkie is updated to support it, we can re-enable it! 
    # Track in https://github.com/chonkie-inc/chonkie/issues/21

    # def _get_overlap_refinery(self, context_size: Optional[int] = None, **kwargs):
    #     """Lazy load the overlap refinery."""
    #     try:
    #         from chonkie.refinery import OverlapRefinery
    #     except ImportError:
    #         raise ImportError("Failed to import OverlapRefinery from chonkie.refinery")
            
    #     if context_size is None:
    #         context_size = self.chunk_overlap
            
    #     return OverlapRefinery(
    #         context_size=context_size,
    #         tokenizer=self.chunker.tokenizer,
    #         **kwargs
    #     )
    
    # def add_overlap_context(
    #     self,
    #     chunks: List[Any],
    #     context_size: int = None,
    #     mode: str = "suffix",
    #     merge_context: bool = True
    # ) -> List[Any]:
    #     """Add overlap context to chunks using OverlapRefinery."""
    #     refinery = self._get_overlap_refinery(
    #         context_size=context_size,
    #         mode=mode,
    #         merge_context=merge_context
    #     )
    #     return refinery.refine(chunks)
    
    def chunk(
        self,
        text: Union[str, List[str]],
        # Disable context for now, as it's not supported
        # add_context: bool = False,
        # context_params: Optional[Dict[str, Any]] = None
        **kwargs # Added to maintain compatibility with the original `chunk` method signature
    ) -> Union[List[Any], List[List[Any]]]:
        """Chunk text using the configured chunking strategy."""
        chunks = self.chunker(text)
        
        # NOTE: OverlapRefinery is not supported, disabled for now
        # As soon as Chonkie is updated to support it, we can re-enable it! 
        # Track in https://github.com/chonkie-inc/chonkie/issues/21

        # if add_context:
        #     context_params = context_params or {}
        #     if isinstance(text, str):
        #         chunks = self.add_overlap_context(chunks, **context_params)
        #     else:
        #         chunks = [self.add_overlap_context(c, **context_params) for c in chunks]

        if 'add_context' in kwargs or 'context_params' in kwargs:
            import warnings
            warnings.warn(
                "The `add_context` and `context_params` parameters are currently not supported for Chonkie as of version 1.0.2. They would be added in the future. Track in https://github.com/chonkie-inc/chonkie/issues/21",
                UserWarning
            )
                
        return chunks
    
    def __call__(
        self,
        text: Union[str, List[str]],
        # Disable context for now, as it's not supported
        # add_context: bool = False,
        # context_params: Optional[Dict[str, Any]] = None
        **kwargs # Added to maintain compatibility with the original `chunk` method signature
    ) -> Union[List[Any], List[List[Any]]]:
        """Make the Chunking instance callable."""
        return self.chunk(text, **kwargs)
    
    def __repr__(self) -> str:
        """String representation of the Chunking instance."""
        return (
            f"Chunking(chunker_type='{self.chunker_type}', "
            f"chunk_size={self.chunk_size}, "
            f"chunk_overlap={self.chunk_overlap})"
        )