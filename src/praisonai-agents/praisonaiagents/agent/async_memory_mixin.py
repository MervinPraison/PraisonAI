"""
Async memory operations mixin for the Agent class.

Provides async-safe memory operations that can be used in async contexts
without blocking the event loop. This extends the base MemoryMixin with
async capabilities following the AsyncMemoryProtocol.
"""

import asyncio
from typing import List, Dict, Any, Optional, Union
from praisonaiagents._logging import get_logger
from ..memory.protocols import AsyncMemoryProtocol
from .memory_mixin import _memory_write_metadata

logger = get_logger(__name__)


class AsyncMemoryMixin:
    """
    Mixin providing async-safe memory operations for agents.
    
    This mixin adds async memory methods that can be used in async contexts
    like async agent execution methods (achat, arun, astart) without
    blocking the event loop.
    """
    
    async def astore_memory(
        self,
        content: str, 
        memory_type: str = "short_term",
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> Optional[str]:
        """
        Async store content in agent memory.
        
        Args:
            content: Content to store
            memory_type: "short_term" or "long_term"
            metadata: Optional metadata
            **kwargs: Additional parameters
            
        Returns:
            Memory ID if successful, None otherwise
        """
        if not hasattr(self, '_memory_instance') or self._memory_instance is None:
            logger.debug("No memory configured for async storage")
            return None
            
        if getattr(self, "_memory_read_only", False):
            return None

        metadata = _memory_write_metadata(getattr(self, "_memory_config", None), metadata)
        # Check if memory adapter supports async operations
        if isinstance(self._memory_instance, AsyncMemoryProtocol):
            try:
                if memory_type == "long_term":
                    return await self._memory_instance.astore_long_term(content, metadata, **kwargs)
                else:
                    return await self._memory_instance.astore_short_term(content, metadata, **kwargs)
            except Exception as e:
                logger.error(f"Error in async memory storage: {e}")
                return None
        else:
            # Fallback: run sync memory operations in thread pool
            return await self._run_memory_in_thread(
                "store", content, memory_type, metadata, **kwargs
            )
    
    async def asearch_memory(
        self,
        query: str,
        memory_type: str = "short_term", 
        limit: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Async search agent memory.
        
        Args:
            query: Search query
            memory_type: "short_term" or "long_term"
            limit: Maximum results
            **kwargs: Additional parameters
            
        Returns:
            List of memory entries
        """
        if not hasattr(self, '_memory_instance') or self._memory_instance is None:
            logger.debug("No memory configured for async search")
            return []

        # Shared adapters must receive the configured identity explicitly.
        # FileMemory is already bound to a user-specific path and accepts these
        # as harmless protocol kwargs.
        scoped_kwargs = dict(kwargs)
        config = getattr(self, "_memory_config", None)
        from ..memory.scope import get_memory_user_id, get_store_scope

        user_id = get_memory_user_id(config)
        session_id = getattr(config, "session_id", None)
        if user_id:
            scoped_kwargs["user_id"] = user_id
        elif "user_id" not in scoped_kwargs and "user_id" not in (scoped_kwargs.get("metadata_filter") or {}):
            scope = get_store_scope(self._memory_instance)
            if "metadata_filter" in scope:
                scope["metadata_filter"].update(scoped_kwargs.get("metadata_filter") or {})
            scoped_kwargs.update(scope)
        if session_id:
            scoped_kwargs["session_id"] = session_id
            metadata_filter = dict(scoped_kwargs.get("metadata_filter") or {})
            metadata_filter["session_id"] = session_id
            scoped_kwargs["metadata_filter"] = metadata_filter
            
        # Check if memory adapter supports async operations
        if isinstance(self._memory_instance, AsyncMemoryProtocol):
            try:
                if memory_type == "long_term":
                    return await self._memory_instance.asearch_long_term(query, limit, **scoped_kwargs)
                else:
                    return await self._memory_instance.asearch_short_term(query, limit, **scoped_kwargs)
            except Exception as e:
                logger.error(f"Error in async memory search: {e}")
                return []
        else:
            # Fallback: run sync memory operations in thread pool
            return await self._run_memory_in_thread(
                "search", query, memory_type, limit=limit, **scoped_kwargs
            )
    
    async def _run_memory_in_thread(
        self,
        operation: str,
        content: str,
        memory_type: str,
        metadata: Optional[Dict[str, Any]] = None,
        limit: int = 5,
        **kwargs
    ) -> Union[str, List[Dict[str, Any]], None]:
        """
        Run synchronous memory operations in a thread pool to avoid blocking.
        
        Args:
            operation: "store" or "search"
            content: Content to store or query to search
            memory_type: "short_term" or "long_term"
            metadata: Optional metadata for store operations
            limit: Limit for search operations
            **kwargs: Additional parameters
            
        Returns:
            Result of the memory operation
        """
        loop = asyncio.get_running_loop()
        
        try:
            if operation == "store":
                if memory_type == "long_term" and hasattr(self._memory_instance, 'store_long_term'):
                    return await loop.run_in_executor(
                        None, 
                        lambda: self._memory_instance.store_long_term(content, metadata, **kwargs)
                    )
                elif hasattr(self._memory_instance, 'store_short_term'):
                    return await loop.run_in_executor(
                        None,
                        lambda: self._memory_instance.store_short_term(content, metadata, **kwargs)
                    )
            elif operation == "search":
                if memory_type == "long_term" and hasattr(self._memory_instance, 'search_long_term'):
                    return await loop.run_in_executor(
                        None,
                        lambda: self._memory_instance.search_long_term(content, limit, **kwargs)
                    )
                elif hasattr(self._memory_instance, 'search_short_term'):
                    return await loop.run_in_executor(
                        None,
                        lambda: self._memory_instance.search_short_term(content, limit, **kwargs)
                    )
                    
        except Exception as e:
            logger.error(f"Error in threaded memory operation {operation}: {e}")
            
        return [] if operation == "search" else None
