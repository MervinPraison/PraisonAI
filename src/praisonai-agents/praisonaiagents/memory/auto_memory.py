"""
Auto-Generated Memory System for PraisonAI Agents.

Provides automatic memory generation similar to Windsurf's Cascade,
where the AI automatically decides what context is worth remembering.

Features:
- Automatic extraction of important facts from conversations
- Entity recognition and storage
- Preference detection
- Lazy evaluation to avoid performance impact
- Configurable importance thresholds

This module is designed to be lightweight and only activates
when explicitly enabled to avoid impacting performance.
"""

import re
import threading
from praisonaiagents._logging import get_logger
from typing import Any, Dict, List, Optional, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from .file_memory import FileMemory

logger = get_logger(__name__)

_MAX_PENDING_INTERACTIONS = 1000

# A name or a place is told from other words by its capital letter. [^\W\d_] is
# any letter, so "José" is not cut to "Jos".
_CAPITALIZED = r"[A-ZÀ-ÖØ-Þ][^\W\d_]+"
# "Call me ASAP" and "call me Monday" ask for a call, and "in Berlin on Mon."
# ends after Berlin.
_NOT_A_NAME = (
    r"(?!(?i:asap|(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:days?)?)\b)"
)
# "New York", and also "Rio de Janeiro", "Bradford on Avon" or "Baden-Baden".
_PLACE = (
    rf"{_CAPITALIZED}(?:[\s-](?:(?:am|da|de|del|di|do|of|on|upon)[\s-])?"
    rf"{_NOT_A_NAME}{_CAPITALIZED})*"
)
_CASE_SENSITIVE = ("name", "location")


def _to_period(head: str, word: str = "", optional: str = "") -> str:
    """Pattern for ``head [word] [optional] <text up to a period or the end>``.

    Text that reaches a line break instead is no fact, nor is any later phrase on
    that line except one that continues on the next line. The match then runs up to
    there with an empty group, which is skipped, so a long line is read only once.
    """
    follows = word or optional
    follows = rf"(?:[^\S\n]+(?:{follows}))?" if follows else ""
    word = rf"(?:{word})\s+(?!\s)" if word else ""
    if optional:
        optional = rf"(?:(?:{optional})\s*(?!\s)|(?!(?:{optional})[^\S\n]+(?:\.|$)))"
    return rf"{head}\s+(?!\s){word}(?:{optional}(.+?)(?:\.|$)|.*?(?=\n|{head}{follows}[^\S\n]*\n))"


class AutoMemoryExtractor:
    """
    Automatically extracts memorable content from conversations.
    
    Uses pattern matching for fast extraction without LLM calls,
    with optional LLM enhancement for better accuracy.
    
    Example:
        ```python
        extractor = AutoMemoryExtractor()
        
        # Extract from conversation
        memories = extractor.extract(
            "My name is John and I prefer Python for backend work."
        )
        # Returns: [
        #   {"type": "entity", "name": "John", "entity_type": "person"},
        #   {"type": "preference", "content": "prefers Python for backend work"}
        # ]
        ```
    """
    
    # Patterns for fast extraction (no LLM needed)
    PATTERNS = {
        # Name patterns. Not "I'm ...": "I'm Maria" looks the same as "I'm Senior".
        "name": [
            rf"\b(?i:my name is)\s+({_CAPITALIZED})",
            rf"\b(?i:call me)\s+{_NOT_A_NAME}({_CAPITALIZED})",
            # Not "file name: Dockerfile".
            rf"(?<!\w\s)\b(?i:(?:my )?name):\s*({_CAPITALIZED})",
        ],
        # Preference patterns
        "preference": [
            _to_period("i (?:prefer|like|love|enjoy|use)"),
            _to_period("(?:my favorite|i always use)"),
        ],
        # Role/job patterns
        "role": [
            # Words that end in another character are taken with an empty group,
            # up to a possible "i 'm", so they are read only once.
            r"i (?:am|work as|'m)\s+(?:a|an)\s+(?!\s)"
            r"(?:([a-z\s]+?)(?:\.|,|$)|[a-z\s]*?(?=i 'm|[^a-z\s]))",
            _to_period("(?:my job|my role|i do)", optional="is|as"),
        ],
        # Location patterns. Not "I work in ...": that can be IT as well as Berlin.
        "location": [
            rf"\b(?i:i live (?:in|at)|i(?: am|'m) (?:from|(?:based|located) (?:in|at)))(?:\s+the)?"
            rf"\s+({_PLACE})",
        ],
        # Project/task patterns
        "project": [
            _to_period("(?:working on|building|developing|creating)", optional="a|an|the"),
            _to_period("(?:my project|the project)", optional="is|called"),
        ],
        # Technology preferences
        "technology": [
            r"(?:using|use|prefer)\s+(Python|JavaScript|TypeScript|Go|Rust|Java|C\+\+|Ruby|PHP)",
            _to_period("(?:framework|library|tool)s?", word="like|such as|including"),
        ],
    }
    
    # Importance scores by type
    IMPORTANCE_SCORES = {
        "name": 0.95,
        "preference": 0.7,
        "role": 0.85,
        "location": 0.6,
        "project": 0.75,
        "technology": 0.7,
    }
    
    def __init__(
        self,
        min_importance: float = 0.5,
        use_llm: bool = False,
        llm_func: Optional[Callable[[str], str]] = None,
        verbose: int = 0
    ):
        """
        Initialize AutoMemoryExtractor.
        
        Args:
            min_importance: Minimum importance score to extract (0.0-1.0)
            use_llm: Whether to use LLM for enhanced extraction
            llm_func: LLM function for extraction (if use_llm=True)
            verbose: Verbosity level
        """
        self.min_importance = min_importance
        self.use_llm = use_llm
        self.llm_func = llm_func
        self.verbose = verbose
        
        # Compile patterns for performance
        self._compiled_patterns = {}
        for category, patterns in self.PATTERNS.items():
            flags = 0 if category in _CASE_SENSITIVE else re.IGNORECASE
            self._compiled_patterns[category] = [re.compile(p, flags) for p in patterns]
    
    def extract(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract memorable content from text.
        
        Args:
            text: Text to extract from (conversation, message, etc.)
            
        Returns:
            List of extracted memories with type, content, and importance
        """
        memories = []
        seen = set()
        
        # Fast pattern-based extraction
        for category, patterns in self._compiled_patterns.items():
            importance = self.IMPORTANCE_SCORES.get(category, 0.5)
            
            if importance < self.min_importance:
                continue
            
            for pattern in patterns:
                matches = pattern.findall(text)
                for match in matches:
                    if isinstance(match, tuple):
                        match = match[0]
                    
                    match = match.strip()
                    if len(match) < 2 or len(match) > 200:
                        continue
                    
                    memory = {
                        "type": category,
                        "content": match,
                        "importance": importance,
                        "source": "pattern"
                    }
                    
                    # Avoid duplicates
                    if match.lower() not in seen:
                        seen.add(match.lower())
                        memories.append(memory)
        
        # Optional LLM enhancement
        if self.use_llm and self.llm_func and len(text) > 50:
            llm_memories = self._extract_with_llm(text)
            for mem in llm_memories:
                if mem.get("importance", 0) >= self.min_importance:
                    if not any(m["content"].lower() == mem["content"].lower() for m in memories):
                        memories.append(mem)
        
        return memories
    
    def _extract_with_llm(self, text: str) -> List[Dict[str, Any]]:
        """Extract memories using LLM for better accuracy."""
        if not self.llm_func:
            return []
        
        prompt = f"""Extract important facts from this text that should be remembered.
Return a JSON array of objects with: type (name/preference/role/location/project/technology), content, importance (0.0-1.0).
Only extract clear, specific facts. Be concise.

Text: {text[:1500]}

JSON array (no markdown, just the array):"""

        try:
            response = self.llm_func(prompt)
            
            # Parse JSON from response
            import json
            # Find JSON array in response
            start = response.find("[")
            end = response.rfind("]") + 1
            if start >= 0 and end > start:
                return json.loads(response[start:end])
        except Exception as e:
            if self.verbose:
                logger.warning(f"LLM extraction failed: {e}")
        
        return []
    
    def should_remember(self, text: str) -> bool:
        """
        Quick check if text likely contains memorable content.
        
        Useful for filtering before full extraction.
        
        Args:
            text: Text to check
            
        Returns:
            True if text likely contains memorable content
        """
        # Quick keyword check
        keywords = [
            "my name", "call me", "i am", "i'm", "i prefer", "i like", "i love", "i enjoy",
            "i use", "i work", "i live", "my role", "my job", "working on", "building", "my project",
            "favorite", "always use"
        ]
        
        text_lower = text.lower()
        return any(kw in text_lower for kw in keywords)

class AutoMemory:
    """
    Wrapper that adds auto-generation capabilities to FileMemory or Memory.
    
    Intercepts interactions and automatically extracts/stores memories.
    Designed to be lightweight - only processes when enabled.
    
    Example:
        ```python
        from praisonaiagents.memory import FileMemory
        
        base_memory = FileMemory(user_id="user123")
        auto_memory = AutoMemory(base_memory, enabled=True)
        
        # Process conversation and auto-store memories
        auto_memory.process_interaction(
            user_message="My name is John and I prefer Python",
            assistant_response="Nice to meet you, John!"
        )
        ```
    """
    
    def __init__(
        self,
        memory: Any,
        enabled: bool = True,
        extractor: Optional[AutoMemoryExtractor] = None,
        min_importance: float = 0.6,
        verbose: int = 0,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize AutoMemory wrapper.
        
        Args:
            memory: Base FileMemory or Memory instance
            enabled: Whether auto-generation is enabled
            extractor: Custom extractor (or use default)
            min_importance: Minimum importance to auto-store
            verbose: Verbosity level
            metadata: Stored with every fact, e.g. the user_id that recall filters by
        """
        self.memory = memory
        self.metadata = metadata or {}
        self.enabled = enabled
        self.min_importance = min_importance
        self.verbose = verbose
        
        self.extractor = extractor or AutoMemoryExtractor(
            min_importance=min_importance,
            verbose=verbose
        )
        
        # Track what we've already processed to avoid duplicates. The lock keeps
        # the dedup check and store atomic so overlapping calls (shared agent in
        # worker threads) with the same interaction store exactly once.
        self._processed_hashes: set = set()
        self._processing_lock = threading.RLock()
        self._pending_memories: Dict[str, tuple] = {}  # hash -> (memories, metadata)
        self._stored_offsets: Dict[str, int] = {}
    
    def process_interaction(
        self,
        user_message: str,
        assistant_response: Optional[str] = None,
        store: bool = True,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Process an interaction and extract memories.
        
        Args:
            user_message: User's message
            assistant_response: Not searched: only the user can state facts
                about the user. It only tells two turns with the same message apart.
            store: Whether to store extracted memories
            metadata: Used instead of the wrapper's own metadata for this
                interaction, e.g. when one agent serves several users
            
        Returns:
            List of extracted memories
        """
        result = self._process_interaction(
            user_message, assistant_response, store, self.metadata if metadata is None else metadata
        )
        if not store:
            from copy import deepcopy
            return deepcopy(result)
        return result

    def _make_pending_room(self) -> None:
        """Retry the oldest pending write before refusing a new interaction.

        Caller holds the processing lock. Successful partial offsets are kept
        on failure, and no pending interaction is evicted to admit new work.
        """
        if len(self._pending_memories) < _MAX_PENDING_INTERACTIONS:
            return
        pending_hash = next(iter(self._pending_memories))
        try:
            self._store_memories(*self._pending_memories[pending_hash], pending_hash)
        except Exception as exc:
            raise RuntimeError("AutoMemory pending interaction limit reached; pending retry failed") from exc
        self._processed_hashes.add(pending_hash)
        self._pending_memories.pop(pending_hash)
        self._stored_offsets.pop(pending_hash, None)

    def _process_interaction(
        self, text: str, assistant_response: Optional[str], store: bool, metadata: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        
        turn = f"{text}\n{assistant_response}" if assistant_response else text
        # Two users can say the same thing; each keeps their own fact.
        if metadata.get("user_id"):
            turn = f"{metadata['user_id']}\n{turn}"
        
        # Previews must not consume dedup, so only the hash is checked (not
        # recorded) when store is False.
        import hashlib
        text_hash = hashlib.sha256(turn.encode()).hexdigest()[:16]
        with self._processing_lock:
            if text_hash in self._processed_hashes:
                return []
            memories = self._pending_memories.get(text_hash, (None,))[0]

        if memories is None:
            # Quick filter
            if not self.extractor.should_remember(text):
                return []
            memories = self.extractor.extract(text)
        
        if store and memories:
            with self._processing_lock:
                # Another caller may have completed or partially stored this
                # interaction while extraction ran outside the lock.
                if text_hash in self._processed_hashes:
                    return []
                pending = self._pending_memories.get(text_hash)
                if pending is not None:
                    memories = pending[0]
                elif len(self._pending_memories) >= _MAX_PENDING_INTERACTIONS:
                    self._make_pending_room()
                self._pending_memories[text_hash] = (memories, metadata)
                self._store_memories(memories, metadata, text_hash)
                # Keep partial progress on failure; do not evict it to admit
                # another interaction and duplicate its successful writes.
                self._processed_hashes.add(text_hash)
                self._pending_memories.pop(text_hash, None)
                self._stored_offsets.pop(text_hash, None)
        
        return memories
    
    def _remember(self, text: str, importance: float, metadata: Dict[str, Any]) -> None:
        """Store one fact in long-term memory, on FileMemory and on Memory."""
        if hasattr(self.memory, "add_long_term"):
            self.memory.add_long_term(text, metadata=dict(metadata), importance=importance)
        else:
            self.memory.store_long_term(text, metadata={**metadata, "importance": importance})

    def _store_memories(
        self, memories: List[Dict[str, Any]], metadata: Dict[str, Any], text_hash: Optional[str] = None
    ):
        """Store extracted memories in the base memory."""
        for index, mem in enumerate(memories):
            if text_hash is not None and index < self._stored_offsets.get(text_hash, 0):
                continue
            mem_type = mem.get("type", "")
            content = mem.get("content", "")
            importance = mem.get("importance", 0.5)
            
            if not content:
                continue
            
            # Store based on type
            if mem_type == "name" and hasattr(self.memory, "add_entity"):
                # Store as entity
                self.memory.add_entity(
                    name=content,
                    entity_type="person",
                    attributes={"relationship": "user"}
                )
            elif mem_type in ("name", "role", "location"):
                # Store as entity attribute
                self._remember(f"User's {mem_type}: {content}", importance, metadata)
            else:
                # Store as long-term memory
                self._remember(content, importance, metadata)
            
            if text_hash is not None:
                self._stored_offsets[text_hash] = index + 1

            if self.verbose:
                logger.info(f"Auto-stored memory: {mem_type} - {content[:50]}...")
    
    def enable(self):
        """Enable auto-generation."""
        self.enabled = True
    
    def disable(self):
        """Disable auto-generation."""
        self.enabled = False
    
    def set_llm(self, llm_func: Callable[[str], str]):
        """Set LLM function for enhanced extraction."""
        self.extractor.use_llm = True
        self.extractor.llm_func = llm_func

def create_auto_memory(
    memory: "FileMemory",
    enabled: bool = True,
    **kwargs
) -> AutoMemory:
    """
    Create an AutoMemory wrapper.
    
    Args:
        memory: Base FileMemory instance
        enabled: Whether auto-generation is enabled
        **kwargs: Additional configuration
        
    Returns:
        AutoMemory instance
    """
    return AutoMemory(memory, enabled=enabled, **kwargs)
