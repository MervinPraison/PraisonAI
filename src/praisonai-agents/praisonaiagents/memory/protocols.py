"""
Memory Protocol Definitions.

Provides Protocol interfaces that define the minimal contract for memory implementations.
This enables:
- Mocking memory in tests without real database dependencies
- Creating custom memory backends (Redis, PostgreSQL, etc.)
- Type checking with static analyzers

These protocols are lightweight and have zero performance impact.
"""
from enum import Enum
from typing import Protocol, runtime_checkable, Optional, Any, Dict, List

# Imported at module scope (not under TYPE_CHECKING) so that the string
# annotations on the consolidation protocols resolve via typing.get_type_hints().
# results.py has zero heavy dependencies and does not import protocols, so this
# is import-safe and adds no measurable startup cost.
from .results import ConsolidationResult


class MemoryTrust(str, Enum):
    """Provenance/trust signal for a memory write.

    Recorded in a dedicated metadata field the model cannot forge through
    prose, so recall can be gated on origin trust:

    - ``TRUSTED``: operator/first-party content (default, backward compatible).
    - ``UNTRUSTED``: third-party channel input (e.g. a gateway bot ingesting a
      Telegram/Discord/Slack group message). By default this is not recalled as
      trusted context and is kept out of long-term promotion by gateway callers.
    - ``SYSTEM``: framework-generated content.

    Ordering (via :meth:`rank`) is ``untrusted < trusted < system`` so a
    ``min_trust`` recall filter can drop lower-trust records. An *absent* trust
    field ranks as ``TRUSTED`` (legacy compatibility) while a *present but
    unrecognised* value ranks as ``UNTRUSTED`` so malformed/forged provenance
    fails closed rather than crossing a trusted boundary.
    """

    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"
    SYSTEM = "system"

    @classmethod
    def rank(cls, value: "MemoryTrust | str | None") -> int:
        """Return an ordinal for trust comparison (higher == more trusted).

        An absent value (``None``) is treated as ``TRUSTED`` so legacy,
        unstamped records keep their historical behaviour. A *present but
        unrecognised* value (e.g. a misspelled or forged ``"trust"`` label) is
        ranked as ``UNTRUSTED`` — the lowest rank — so malformed provenance
        fails closed instead of silently crossing a trusted boundary.
        """
        order = {cls.UNTRUSTED: 0, cls.TRUSTED: 1, cls.SYSTEM: 2}
        if value is None:
            return order[cls.TRUSTED]
        try:
            return order[cls(value)]
        except ValueError:
            return order[cls.UNTRUSTED]


@runtime_checkable
class MemoryProtocol(Protocol):
    """
    Minimal Protocol for memory implementations.
    
    This defines the essential interface that any memory backend must provide.
    It enables proper mocking and testing without real database dependencies.
    
    Example:
        ```python
        # Create a simple in-memory store for testing
        class InMemoryStore:
            def __init__(self):
                self._data = []
            
            def store_short_term(self, text: str, metadata=None, **kwargs) -> str:
                self._data.append({"text": text, "type": "short"})
                return str(len(self._data))
            
            def search_short_term(self, query: str, limit: int = 5, **kwargs):
                return self._data[:limit]
            
            def store_long_term(self, text: str, metadata=None, **kwargs) -> str:
                self._data.append({"text": text, "type": "long"})
                return str(len(self._data))
            
            def search_long_term(self, query: str, limit: int = 5, **kwargs):
                return self._data[:limit]
            
            def get_all_memories(self, **kwargs):
                return self._data
        
        # Use in agent
        memory: MemoryProtocol = InMemoryStore()
        ```
    """
    
    def store_short_term(
        self, 
        text: str, 
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """
        Store content in short-term memory.
        
        Args:
            text: The content to store
            metadata: Optional metadata dictionary
            **kwargs: Additional backend-specific parameters. Implementations
                SHOULD honour an optional ``trust`` (:class:`MemoryTrust`) and
                ``origin`` (str) keyword, recording provenance in a metadata
                field the model cannot forge through prose.
            
        Returns:
            An identifier for the stored content
        """
        ...
    
    def search_short_term(
        self, 
        query: str, 
        limit: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search short-term memory.
        
        Args:
            query: The search query
            limit: Maximum number of results
            **kwargs: Additional backend-specific parameters. Implementations
                SHOULD honour an optional ``min_trust`` (:class:`MemoryTrust`)
                keyword that filters out records below the given trust level.
            
        Returns:
            List of matching memory entries
        """
        ...
    
    def store_long_term(
        self, 
        text: str, 
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """
        Store content in long-term memory.
        
        Args:
            text: The content to store
            metadata: Optional metadata dictionary
            **kwargs: Additional backend-specific parameters. Implementations
                SHOULD honour an optional ``trust`` (:class:`MemoryTrust`) and
                ``origin`` (str) keyword, recording provenance in a metadata
                field the model cannot forge through prose.
            
        Returns:
            An identifier for the stored content
        """
        ...
    
    def search_long_term(
        self, 
        query: str, 
        limit: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search long-term memory.
        
        Args:
            query: The search query
            limit: Maximum number of results
            **kwargs: Additional backend-specific parameters. Implementations
                SHOULD honour an optional ``min_trust`` (:class:`MemoryTrust`)
                keyword that filters out records below the given trust level.
            
        Returns:
            List of matching memory entries
        """
        ...

    def get_all_memories(self, **kwargs) -> List[Dict[str, Any]]:
        """
        Get all memories from all backends.
        
        Returns:
            List of all memory entries (short-term and long-term combined)
        """
        ...


@runtime_checkable
class ResettableMemoryProtocol(MemoryProtocol, Protocol):
    """
    Extended Protocol for memory that can be reset/cleared.
    """
    
    def reset_short_term(self) -> None:
        """Clear all short-term memory."""
        ...
    
    def reset_long_term(self) -> None:
        """Clear all long-term memory."""
        ...


@runtime_checkable
class DeletableMemoryProtocol(MemoryProtocol, Protocol):
    """
    Protocol for memory that supports selective deletion.
    
    Enables removing specific memories by ID without clearing all data.
    Essential for:
    - Privacy compliance (GDPR right to erasure)
    - Context window management (removing large image-based memories)
    - Correcting outdated information
    
    Example:
        ```python
        class MyMemory:
            def delete_memory(self, memory_id: str) -> bool:
                if memory_id in self._store:
                    del self._store[memory_id]
                    return True
                return False
            
            def delete_memories(self, memory_ids: List[str]) -> int:
                count = 0
                for mid in memory_ids:
                    if self.delete_memory(mid):
                        count += 1
                return count
        ```
    """
    
    def delete_memory(self, memory_id: str, memory_type: Optional[str] = None) -> bool:
        """
        Delete a specific memory by ID.
        
        Args:
            memory_id: The unique identifier of the memory to delete
            memory_type: Optional type hint (short_term, long_term, entity)
                        If None, searches all types.
            
        Returns:
            True if memory was found and deleted, False otherwise
        """
        ...
    
    def delete_memories(self, memory_ids: List[str]) -> int:
        """
        Delete multiple memories by their IDs.
        
        Args:
            memory_ids: List of memory IDs to delete
            
        Returns:
            Number of memories successfully deleted
        """
        ...


@runtime_checkable
class AsyncDeletableMemoryProtocol(Protocol):
    """
    Async Protocol for memory deletion operations.
    """
    
    async def adelete_memory(self, memory_id: str, memory_type: Optional[str] = None) -> bool:
        """Async delete a specific memory by ID."""
        ...
    
    async def adelete_memories(self, memory_ids: List[str]) -> int:
        """Async delete multiple memories by their IDs."""
        ...


@runtime_checkable
class AsyncMemoryProtocol(Protocol):
    """
    Async Protocol for memory implementations.
    
    For memory backends that support async operations.
    """
    
    async def astore_short_term(
        self, 
        text: str, 
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """Async store in short-term memory."""
        ...
    
    async def asearch_short_term(
        self, 
        query: str, 
        limit: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Async search short-term memory."""
        ...
    
    async def astore_long_term(
        self, 
        text: str, 
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> str:
        """Async store in long-term memory."""
        ...
    
    async def asearch_long_term(
        self, 
        query: str, 
        limit: int = 5,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Async search long-term memory."""
        ...


@runtime_checkable
class EntityMemoryProtocol(Protocol):
    """
    Protocol for memory that supports entity storage.
    """
    
    def store_entity(
        self, 
        name: str, 
        type_: str, 
        desc: str,
        relations: str = ""
    ) -> str:
        """Store an entity in memory."""
        ...
    
    def get_entity(self, name: str) -> Optional[Dict[str, Any]]:
        """Retrieve an entity by name."""
        ...


@runtime_checkable
class AgentMemoryProtocol(Protocol):
    """
    Protocol for memory implementations used by the Agent class.
    
    This defines the interface that Agent expects from its _memory_instance.
    Both FileMemory and Memory satisfy this protocol, enabling consistent
    usage across backends.
    
    Example:
        ```python
        class CustomMemory:
            def get_context(self, query=None):
                return "remembered facts here"
            
            def save_session(self, name, conversation_history=None, metadata=None):
                pass  # persist session
        
        agent = Agent(memory=CustomMemory())
        ```
    """
    
    def get_context(
        self,
        query: Optional[str] = None,
        **kwargs
    ) -> str:
        """Get memory context for injection into system prompt."""
        ...
    
    def save_session(
        self,
        name: str,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> None:
        """Save a conversation session to memory."""
        ...


@runtime_checkable
class AgentMemoryLifecycleProtocol(Protocol):
    """
    Optional protocol for memory lifecycle hooks.
    
    Memory providers can implement these hooks to respond to agent lifecycle
    events like context compression, session changes, and delegation.
    All hooks are optional and have no-op defaults.
    """

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        """Called before context compaction discards messages.

        Implementations should extract and persist any facts worth preserving
        from ``messages``. The return value is a short text summary that the
        compactor MAY include in the structured summary it generates.
        Keep it fast. Default chat compaction may run this hook in a worker
        thread to enforce turn cancellation and deadlines. Providers with
        thread-bound clients should implement a thread-safe hook (and
        ``aon_pre_compress`` for async chat). A callback that raises after
        persisting data may be retried; durable writes should be idempotent.
        Preservation is best effort: a failing provider does not block compaction.
        
        Args:
            messages: List of message dictionaries about to be discarded
            
        Returns:
            Short text summary of extracted facts (optional)
        """
        return ""

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
    ) -> None:
        """Called when the active session ID changes.

        ``reset=True`` indicates a genuinely new conversation; ``False`` means
        a continuation lineage (post-compression rotation). Providers should
        update internal caches and route future writes to ``new_session_id``.
        
        NOTE: This hook is currently defined but not called anywhere in the 
        codebase. Call sites need to be implemented for session rotation.
        
        Args:
            new_session_id: The new session identifier
            parent_session_id: The previous session identifier
            reset: Whether this is a fresh conversation (True) or continuation (False)
        """
        pass

    def on_memory_write(
        self,
        action: str,          # "add" | "replace" | "remove"
        target: str,          # "short_term" | "long_term" | "entity"
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when auto_memory or store_learning writes to built-in memory.

        Allows external providers to mirror built-in memory writes for
        cross-system consistency.
        
        Args:
            action: The type of operation ("add", "replace", "remove")
            target: The memory type being written to
            content: The content being stored
            metadata: Optional metadata for the memory entry
        """
        pass

    def on_delegation(
        self,
        task: str,
        result: str,
        *,
        agent_name: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called on the parent agent after a subagent completes a delegated task.

        Allows memory backends to incorporate subagent work into the parent's
        knowledge store without waiting for the parent to explicitly call store_*.
        
        Args:
            task: Description of the delegated task
            result: Result returned by the subagent
            agent_name: Name of the agent that performed the task
            metadata: Optional metadata about the delegation
        """
        pass

    # ── Async lifecycle hooks (for async contexts) ─────────────────────────

    async def aon_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        """Async version of on_pre_compress for async agent contexts.
        
        Called before context compaction discards messages in async flows.
        Implementations should extract and persist any facts worth preserving
        from ``messages``. The return value is a short text summary that the
        compactor MAY include in the structured summary it generates.
        
        Args:
            messages: List of message dictionaries about to be discarded
            
        Returns:
            Short text summary of extracted facts (optional)
        """
        return ""

    async def aon_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
    ) -> None:
        """Async version of on_session_switch for async agent contexts.

        Called when the active session ID changes in async flows.
        ``reset=True`` indicates a genuinely new conversation; ``False`` means
        a continuation lineage (post-compression rotation). Providers should
        update internal caches and route future writes to ``new_session_id``.
        
        Args:
            new_session_id: The new session identifier
            parent_session_id: The previous session identifier
            reset: Whether this is a fresh conversation (True) or continuation (False)
        """
        pass

    async def aon_memory_write(
        self,
        action: str,          # "add" | "replace" | "remove"
        target: str,          # "short_term" | "long_term" | "entity"
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Async version of on_memory_write for async agent contexts.

        Called when auto_memory or store_learning writes to built-in memory
        in async flows. Allows external providers to mirror built-in memory 
        writes for cross-system consistency.
        
        Args:
            action: The type of operation ("add", "replace", "remove")
            target: The memory type being written to
            content: The content being stored
            metadata: Optional metadata for the memory entry
        """
        pass

    async def aon_delegation(
        self,
        task: str,
        result: str,
        *,
        agent_name: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Async version of on_delegation for async agent contexts.

        Called on the parent agent after a subagent completes a delegated task
        in async flows. Allows memory backends to incorporate subagent work 
        into the parent's knowledge store without waiting for the parent to 
        explicitly call store_*.
        
        Args:
            task: Description of the delegated task
            result: Result returned by the subagent
            agent_name: Name of the agent that performed the task
            metadata: Optional metadata about the delegation
        """
        pass



@runtime_checkable
class MemoryConsolidationProtocol(Protocol):
    """
    Protocol for a scheduled, off-hot-path memory consolidation pass.

    Long-running agents capture memories inline during a turn; over time the
    store accretes near-duplicate, never-merged, never-pruned entries, which
    degrades recall precision and grows context/token cost. A consolidation
    pass runs on a schedule (never on the reply path) to:

    - merge / deduplicate near-duplicate memories,
    - promote durable, high-value facts into a curated tier,
    - prune stale / low-importance entries,

    all under a deterministic gate and a **maximum-loss guard** so a bad
    rewrite cannot catastrophically wipe existing memory.

    Core defines only this contract; the heavy implementation (an LLM
    consolidation turn) and its scheduling live in a lifecycle plugin
    (``PraisonAI-Plugins``), keeping core protocol-only and lightweight.

    Implementations MUST refuse any rewrite that would drop more than
    ``max_loss_fraction`` of existing entries, returning a
    ``ConsolidationResult`` with ``rejected=True`` and leaving the store
    untouched.

    Example:
        ```python
        from praisonaiagents.memory import ConsolidationResult

        class MyConsolidator:
            def consolidate(self, memory, *, max_loss_fraction=0.25):
                before = memory.get_all_memories()
                # ... merge/promote/prune to produce `after`, tracking how many
                # ORIGINAL entries survive via `retained` ...
                result = ConsolidationResult(
                    entries_before=len(before),
                    entries_after=len(after),
                    retained_originals=retained,
                )
                if result.exceeds_loss(max_loss_fraction):
                    result.rejected = True
                    result.reason = "loss guard tripped"
                    return result  # leave store untouched
                # ... apply the rewrite concurrency-safely ...
                return result
        ```
    """

    def consolidate(
        self,
        memory: "MemoryProtocol",
        *,
        max_loss_fraction: float = 0.25,
    ) -> "ConsolidationResult":
        """Run a consolidation pass over ``memory``.

        Args:
            memory: The memory store to consolidate.
            max_loss_fraction: Maximum fraction of existing *original* entries a
                single pass is allowed to remove (measured via
                ``ConsolidationResult.retained_originals`` where available, so a
                destructive equal-size rewrite still trips the guard). Must be a
                finite value in ``[0.0, 1.0]``. A rewrite that would exceed this
                is rejected and the store is left untouched.

        Returns:
            A ``ConsolidationResult`` describing what the pass did (or why it
            was rejected).
        """
        ...


@runtime_checkable
class AsyncMemoryConsolidationProtocol(Protocol):
    """Async variant of :class:`MemoryConsolidationProtocol`."""

    async def aconsolidate(
        self,
        memory: "MemoryProtocol",
        *,
        max_loss_fraction: float = 0.25,
    ) -> "ConsolidationResult":
        """Async version of :meth:`MemoryConsolidationProtocol.consolidate`."""
        ...


__all__ = [
    'MemoryTrust',
    'MemoryProtocol',
    'ResettableMemoryProtocol',
    'DeletableMemoryProtocol',
    'AsyncDeletableMemoryProtocol',
    'AsyncMemoryProtocol',
    'EntityMemoryProtocol',
    'AgentMemoryProtocol',
    'AgentMemoryLifecycleProtocol',
    'MemoryConsolidationProtocol',
    'AsyncMemoryConsolidationProtocol',
]

