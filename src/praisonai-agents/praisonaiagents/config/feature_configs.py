"""
Feature Configuration Classes for PraisonAI Agents.

Provides dataclasses for consolidated feature configuration:
- MemoryConfig: Memory and session management
- KnowledgeConfig: RAG and knowledge retrieval
- PlanningConfig: Planning mode settings
- ReflectionConfig: Self-reflection settings
- GuardrailConfig: Safety and validation
- WebConfig: Web search and fetch
- ToolSearchConfig: Progressive tool disclosure

All configs follow the agent-centric pattern:
- False: Feature disabled (zero overhead)
- True: Feature enabled with safe defaults
- Config: Custom configuration
- Instance: Pre-configured manager/engine

Usage:
    from praisonaiagents import Agent, MemoryConfig, KnowledgeConfig, ToolSearchConfig
    
    # Simple enable
    agent = Agent(instructions="...", memory=True, tool_search=True)
    
    # With config
    agent = Agent(
        instructions="...",
        memory=MemoryConfig(backend="sqlite", user_id="user123"),
        knowledge=KnowledgeConfig(sources=["docs/"], rerank=True),
        tool_search=ToolSearchConfig(enabled="auto", threshold_pct=15),
    )
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import math
from typing import Dict, List, Any, Optional, Callable, Tuple, Union, FrozenSet, TYPE_CHECKING
from enum import Enum

if TYPE_CHECKING:
    # Type-only: the eager import pulled agent.autonomy and escalation.types onto
    # every `from praisonaiagents import Agent` path (see resolve_autonomy).
    from ..agent.autonomy import AutonomyConfig

# Default tool output limit (16000 chars ≈ 4000 tokens)
# Single source of truth shared by OutputConfig.tool_output_limit and
# ToolConfig.output_limit (and re-exported for agent.py) to prevent drift.
DEFAULT_TOOL_OUTPUT_LIMIT = 16000

# TYPE_CHECKING import to avoid circular dependency
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ..compaction.config import CompactionConfig
    from ..compaction.strategy import CompactionStrategy
    from ..context.artifact_store import FileSystemArtifactStore


class MemoryBackend(str, Enum):
    """Memory storage backends.

    Every member must have an adapter in ``praisonaiagents.memory.adapters``
    (FILE is served by ``FileMemory``). Declaring a backend with no adapter
    used to silently swap in a local SQLite/JSON store.
    """
    FILE = "file"
    SQLITE = "sqlite"
    CHROMA = "chroma"
    MEM0 = "mem0"
    MONGODB = "mongodb"
    DAKERA = "dakera"
    IN_MEMORY = "in_memory"


#: Accepted before but never implemented: requests were silently redirected.
UNIMPLEMENTED_MEMORY_BACKENDS = ("redis", "valkey", "postgres", "postgresql")


def available_memory_backends() -> List[str]:
    """Backends ``MemoryConfig(backend=...)`` accepts, read from the registry.

    Adapters added via ``register_memory_adapter()`` are accepted automatically.
    """
    from ..memory.adapters import list_memory_adapters
    return sorted(set(list_memory_adapters()) | {MemoryBackend.FILE.value})


def validate_memory_backend(backend: Union[str, "MemoryBackend"]) -> str:
    """Normalise a backend name; raise rather than substitute a different store."""
    from .parse_utils import make_preset_error
    from ..memory.adapters import registry  # the package first: see _lazy._import_module

    name = backend.value if isinstance(backend, MemoryBackend) else str(backend)
    name = registry.MEMORY_PROVIDER_ALIASES.get(name.strip().lower(), name.strip().lower())
    valid = available_memory_backends()
    if name in valid:
        return name
    if name in UNIMPLEMENTED_MEMORY_BACKENDS:
        raise ValueError(
            f"Memory backend '{name}' is not implemented - no {name} memory "
            f"adapter is registered. Earlier releases accepted it and silently "
            f"stored to a local file instead. Valid backends: {', '.join(valid)}. "
            f"To keep using {name}, pass a live store (memory=<instance> or "
            f"db(url=...)), or register an adapter with "
            f"register_memory_adapter('{name}', MyAdapter)."
        )
    raise make_preset_error("memory backend", name, valid)


class LearnScope(str, Enum):
    """Scope for learning data visibility.
    
    PRIVATE: Learning data is private to this user/agent (default, safest)
    SHARED: Learning data is shared with all agents, and by all users of a store_path or database.
            The default folder still has a place for each user
    """
    PRIVATE = "private"   # Private to this user/agent
    SHARED = "shared"     # Shared with all agents


class LearnMode(str, Enum):
    """Learning mode for automatic learning extraction.
    
    DISABLED: No automatic learning (manual capture only)
    AGENTIC: Agent autonomously extracts and stores learnings after each conversation
    PROPOSE: (Future) Agent proposes learnings for user approval before storing.
             Note: PROPOSE mode is defined but not yet implemented. Using it will
             behave the same as DISABLED until the approval workflow is added.
    """
    DISABLED = "disabled"
    AGENTIC = "agentic"
    PROPOSE = "propose"


class LearnBackend(str, Enum):
    """Storage backend for learning data.
    
    FILE: JSON files (default, zero dependencies)
    SQLITE: SQLite database
    REDIS: Redis (requires redis package)
    MONGODB: MongoDB (requires pymongo)
    """
    FILE = "file"
    SQLITE = "sqlite"
    REDIS = "redis"
    MONGODB = "mongodb"


@dataclass
class LearnConfig:
    """
    Configuration for continuous learning within memory system.
    
    Learning captures patterns, preferences, and insights from agent interactions
    to improve future responses. All learning data is stored within the memory system.
    
    Usage:
        # Simple enable (top-level param)
        Agent(learn=True)
        
        # With specific capabilities
        Agent(learn=LearnConfig(
            persona=True,      # User preferences
            insights=True,     # Observations
            patterns=True,     # Reusable knowledge
            mode="agentic",    # Auto-extract learnings
        ))
        
        # With database backend
        Agent(learn=LearnConfig(
            backend="sqlite",
            db_url="sqlite:///learn.db",
        ))
    """
    # Learning capabilities
    persona: bool = True       # User preferences and profile
    insights: bool = True      # Observations and learnings
    thread: bool = True        # Session/conversation context
    patterns: bool = False     # Reusable knowledge patterns
    decisions: bool = False    # Decision logging
    feedback: bool = False     # Outcome signals
    improvements: bool = False # Self-improvement proposals
    
    # Nudge mechanism (self-improving agent loop)
    nudge_interval: int = 0    # 0=disabled; N=nudge every N turns  
    nudge_min_tool_iters: int = 3  # Only nudge if agent did real work
    propose_skills: bool = False   # Enable skill_manage tool (propose mode)
    
    # Learning mode
    mode: Union[str, LearnMode] = LearnMode.DISABLED  # How to extract learnings
    
    # Scope configuration
    scope: Union[str, LearnScope] = LearnScope.PRIVATE
    
    # Storage backend configuration
    backend: Union[str, LearnBackend] = LearnBackend.FILE  # Storage backend
    db_url: Optional[str] = None  # Database connection URL (for non-file backends)
    store_path: Optional[str] = None  # Custom folder, for the file backend and a SQLite file without db_url
    
    # Retention / lifecycle governance (0 = unbounded; backward-compatible default)
    max_entries: int = 0      # Per-store cap; least-used/oldest archived beyond it
    retention_days: int = 0   # Archive entries unused for this many days (staleness)
    
    # LLM for learning extraction
    llm: Optional[str] = None  # LLM model for extracting learnings (defaults to agent's LLM)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "persona": self.persona,
            "insights": self.insights,
            "thread": self.thread,
            "patterns": self.patterns,
            "decisions": self.decisions,
            "feedback": self.feedback,
            "improvements": self.improvements,
            "nudge_interval": self.nudge_interval,
            "nudge_min_tool_iters": self.nudge_min_tool_iters,
            "propose_skills": self.propose_skills,
            "mode": self.mode.value if isinstance(self.mode, LearnMode) else self.mode,
            "scope": self.scope.value if isinstance(self.scope, LearnScope) else self.scope,
            "backend": self.backend.value if isinstance(self.backend, LearnBackend) else self.backend,
            "db_url": self.db_url,
            "store_path": self.store_path,
            "max_entries": self.max_entries,
            "retention_days": self.retention_days,
            "llm": self.llm,
        }


@dataclass
class MemoryConfig:
    """
    Configuration for agent memory and session management.
    
    Consolidates: memory, auto_memory, claude_memory, user_id, session_id, db, learn
    
    Usage:
        # Simple enable (uses FileMemory)
        Agent(memory=True)
        
        # With backend
        Agent(memory=MemoryConfig(backend="sqlite"))
        
        # Full config with learning
        Agent(memory=MemoryConfig(
            backend="sqlite",
            user_id="user123",
            session_id="session456",
            auto_memory=True,
            learn=True,  # Enable continuous learning
        ))
        
        # With detailed learn config
        Agent(memory=MemoryConfig(
            learn=LearnConfig(
                persona=True,
                insights=True,
                patterns=True,
            )
        ))
    """
    # Backend selection
    backend: Union[str, MemoryBackend] = MemoryBackend.FILE
    
    # Session identification
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    
    # Auto-memory extraction
    auto_memory: bool = False
    
    # Claude-specific memory (for Anthropic models)
    claude_memory: bool = False
    
    # Database adapter (for advanced use)
    db: Optional[Any] = None
    
    # Memory configuration dict (for provider-specific settings)
    config: Optional[Dict[str, Any]] = None
    
    # Continuous learning configuration
    learn: Optional[Union[bool, LearnConfig]] = None
    
    # History injection (auto-inject session history into context).
    # history_limit counts user and assistant messages, not their tool calls.
    history: bool = False
    history_limit: int = 10

    # Turn-start long-term memory retrieval. None = auto: on for query-based
    # backends (sqlite/chroma/mem0), whose system-prompt context is empty
    # without a query; off for FileMemory, which injects recent items itself.
    # True/False force it on/off.
    prefetch: Optional[bool] = None
    prefetch_limit: int = 5
    prefetch_token_budget: int = 512
    
    # Auto-save session name (consolidated from standalone auto_save param)
    # When set, automatically saves session to memory with this name
    auto_save: Optional[str] = None

    # Store for the messages of the session, for example SqliteSessionStore or
    # EncryptedSessionStore. It needs a session (session_id, history or
    # auto_save). None = the default store. Not used together with ``db``.
    session_store: Optional[Any] = None

    def __post_init__(self):
        # Reject a backend we cannot provide instead of substituting another.
        self.backend = validate_memory_backend(self.backend)
        # Agent copies ``config`` with dict(), which also takes a list of pairs.
        # Config files are checked by key, so only a mapping is accepted.
        if self.config is not None and not isinstance(self.config, Mapping):
            raise TypeError(
                "MemoryConfig.config must be a dict of provider settings, "
                f"not {type(self.config).__name__}."
            )
        # Fail fast on a non-adapter ``db``. The memory bridge drives this object
        # through the ``DbAdapter`` lifecycle hooks
        # (``on_agent_start``/``on_user_message``/``on_agent_message``). A bare
        # path string or other non-adapter used to flow through, where each hook
        # raised ``'str' object has no attribute 'on_agent_start'`` and was
        # swallowed as a warning -- memory looked enabled while every message was
        # silently dropped (Issue #5668). A valid ``db`` is a DbAdapter or a
        # ``db(...)`` backend instance; both implement these hooks. Require the
        # hooks themselves (callable), not a weaker signal like ``database_url``
        # that a half-built object could expose while still dropping messages.
        if self.db is not None and not all(
            callable(getattr(self.db, hook, None))
            for hook in ("on_agent_start", "on_user_message", "on_agent_message")
        ):
            raise TypeError(
                "MemoryConfig.db must be a DbAdapter instance (e.g. db(...) / "
                "db.SQLiteDB(path=...)) implementing the on_agent_start/"
                "on_user_message/on_agent_message hooks, not "
                f"{type(self.db).__name__}. For a SQLite file use "
                'db(database_url="sqlite:///path/to.db") or '
                'MemoryConfig(backend="sqlite", config={"short_db": "short.db", '
                '"long_db": "long.db"}).'
            )
        # A wrong object would only fail later, inside a try block that logs it.
        if self.session_store is not None and not all(
            callable(getattr(self.session_store, method, None))
            for method in ("add_message", "get_chat_history")
        ):
            raise TypeError(
                "MemoryConfig.session_store must be a session store such as "
                "SqliteSessionStore(), not "
                f"{type(self.session_store).__name__}."
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        learn_dict = None
        if self.learn is True:
            learn_dict = LearnConfig().to_dict()
        elif isinstance(self.learn, LearnConfig):
            learn_dict = self.learn.to_dict()
        elif isinstance(self.learn, dict):
            # Pass through dict directly (user provided learn config as dict)
            learn_dict = self.learn
        
        return {
            "backend": self.backend.value if isinstance(self.backend, MemoryBackend) else self.backend,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "auto_memory": self.auto_memory,
            "claude_memory": self.claude_memory,
            "config": self.config,
            "learn": learn_dict,
            "history": self.history,
            "history_limit": self.history_limit,
            "prefetch": self.prefetch,
            "prefetch_limit": self.prefetch_limit,
            "prefetch_token_budget": self.prefetch_token_budget,
            "auto_save": self.auto_save,
        }


class ChunkingStrategy(str, Enum):
    """Knowledge chunking strategies.

    Every member must resolve to a chunker via
    ``praisonaiagents.knowledge.chunking.normalize_chunker_type``. FIXED and
    PARAGRAPH are aliases for ``token``/``recursive``; the rest are chunker ids.
    """
    FIXED = "fixed"
    PARAGRAPH = "paragraph"
    TOKEN = "token"
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    SENTENCE = "sentence"


@dataclass
class KnowledgeConfig:
    """
    Configuration for RAG and knowledge retrieval.
    
    Consolidates: knowledge, retrieval_config, knowledge_config, rag_config, embedder_config
    
    Usage:
        # Simple enable with sources
        Agent(knowledge=["docs/", "data.pdf"])
        
        # With config
        Agent(knowledge=KnowledgeConfig(
            sources=["docs/"],
            embedder="openai",
            chunking_strategy="semantic",
            retrieval_k=5,
            rerank=True,
        ))
        
        # With chunker config
        Agent(knowledge={
            "sources": ["docs/"],
            "chunker": {
                "type": "semantic",
                "chunk_size": 512
            }
        })
    """
    # Knowledge sources (files, directories, URLs)
    sources: List[str] = field(default_factory=list)
    
    # Embedder configuration
    embedder: str = "openai"
    embedder_config: Optional[Dict[str, Any]] = None
    
    # Chunking (direct fields). Defaults match what Knowledge actually used
    # while these fields were inert, so enabling them changes nothing for
    # anyone who did not set them.
    chunking_strategy: Union[str, ChunkingStrategy] = ChunkingStrategy.RECURSIVE
    chunk_size: int = 512
    chunk_overlap: int = 50
    
    # Chunker config dict (alternative to direct fields)
    # Supports: {"type": "semantic", "chunk_size": 512, ...}
    chunker: Optional[Dict[str, Any]] = None
    
    # Retrieval
    retrieval_k: int = 5
    retrieval_threshold: float = 0.0
    
    # Reranking
    rerank: bool = False
    rerank_model: Optional[str] = None
    
    # Auto-retrieval (inject context automatically)
    auto_retrieve: bool = True
    
    # Vector store config dict (for vector database settings)
    # Supports: {"provider": "qdrant", "url": "...", ...}
    vector_store: Optional[Dict[str, Any]] = None
    
    # Full config dict (for advanced use)
    config: Optional[Dict[str, Any]] = None
    
    # Name of the partition ``sources`` are stored in, next to the user_id.
    # None (default) keeps them with the agent, under a key that is stable
    # across restarts. Give several agents the same value to share sources.
    agent_id: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "sources": self.sources,
            "embedder": self.embedder,
            "embedder_config": self.embedder_config,
            "chunking_strategy": self.chunking_strategy.value if isinstance(self.chunking_strategy, ChunkingStrategy) else self.chunking_strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "chunker": self.chunker,
            "retrieval_k": self.retrieval_k,
            "retrieval_threshold": self.retrieval_threshold,
            "rerank": self.rerank,
            "rerank_model": self.rerank_model,
            "auto_retrieve": self.auto_retrieve,
            "vector_store": self.vector_store,
            "agent_id": self.agent_id,
            "config": self.config,
        }


@dataclass
class PlanningConfig:
    """
    Configuration for planning mode.
    
    Consolidates: planning, plan_mode, planning_tools, planning_reasoning, planning_llm
    
    Usage:
        # Simple enable
        Agent(planning=True)
        
        # With config
        Agent(planning=PlanningConfig(
            llm="gpt-4o",
            tools=[search_tool],
            reasoning=True,
            auto_approve=False,
        ))
    """
    # Planning LLM (if different from main)
    llm: Optional[str] = None
    
    # Tools available during planning
    tools: Optional[List[Any]] = None
    
    # Enable reasoning during planning
    reasoning: bool = False
    
    # Auto-approve plans without user confirmation
    auto_approve: bool = False
    
    # Read-only mode (plan_mode) - only read operations allowed
    read_only: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "llm": self.llm,
            "tools": [str(t) for t in (self.tools or [])],
            "reasoning": self.reasoning,
            "auto_approve": self.auto_approve,
            "read_only": self.read_only,
        }


@dataclass
class ReflectionConfig:
    """
    Configuration for self-reflection.
    
    Consolidates: self_reflect, max_reflect, min_reflect, reflect_llm, reflect_prompt
    
    Usage:
        # Simple enable
        Agent(reflection=True)
        
        # With config
        Agent(reflection=ReflectionConfig(
            min_iterations=1,
            max_iterations=3,
            llm="gpt-4o",
            prompt="Evaluate your response for accuracy...",
        ))
    """
    # Iteration limits
    min_iterations: int = 1
    max_iterations: int = 3
    
    # Reflection LLM (if different from main)
    llm: Optional[str] = None
    
    # Custom reflection prompt
    prompt: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "min_iterations": self.min_iterations,
            "max_iterations": self.max_iterations,
            "llm": self.llm,
            "prompt": self.prompt,
        }


@dataclass
class RulesConfig:
    """
    Configuration for auto-applying per-project rules/instructions.

    Discovers and injects per-repository instruction files (AGENTS.md,
    CLAUDE.md, .praisonai/rules/*.md, etc.) into the agent system prompt
    on every run, honouring the existing activation modes (always, glob,
    manual, ai_decision), priority ordering, and a character budget.

    Usage:
        # Simple enable (auto-discover + apply)
        Agent(rules=True)

        # Opt out (reproducible/sandboxed runs)
        Agent(rules=False)

        # With config
        Agent(rules=RulesConfig(
            char_budget=6000,
            files=["docs/CONVENTIONS.md"],
        ))
    """
    # Character budget for injected rules context (None = manager default)
    char_budget: Optional[int] = None

    # Extra instruction file paths/globs to include beyond auto-discovery
    files: Optional[List[str]] = None

    # Optional workspace path override (defaults to current working directory)
    workspace_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "char_budget": self.char_budget,
            "files": list(self.files or []),
            "workspace_path": self.workspace_path,
        }


class GuardrailAction(str, Enum):
    """Action to take when guardrail fails."""
    RETRY = "retry"
    SKIP = "skip"
    RAISE = "raise"


@dataclass
class GuardrailConfig:
    """
    Configuration for guardrails and safety validation.
    
    Consolidates: guardrail, max_guardrail_retries, policy
    
    Usage:
        # With validator function
        Agent(guardrails=my_validator_fn)
        
        # With a string: an LLM-validation prompt (not a preset name)
        Agent(guardrails="Ensure the response is polite")

        # With a preset (sets max_retries only) plus a validator
        Agent(guardrails=["strict", {"validator": my_validator_fn}])

        # For tool policy enforcement, set the agent's `policy` instead:
        agent.policy = PolicyEngine(...)  # policy strings on guardrails are NOT enforced

        # With config
        Agent(guardrails=GuardrailConfig(
            validator=my_validator_fn,
            max_retries=3,
            on_fail="retry",  # only "retry" is implemented
        ))
        
        # With LLM-based validation
        Agent(guardrails=GuardrailConfig(
            llm_validator="Ensure response is helpful and safe",
            max_retries=2,
        ))
    """
    # Validator function: (TaskOutput) -> Tuple[bool, Any]
    validator: Optional[Callable[..., Tuple[bool, Any]]] = None
    
    # LLM-based validation prompt
    llm_validator: Optional[str] = None
    
    # Retry settings
    max_retries: int = 3
    on_fail: Union[str, GuardrailAction] = GuardrailAction.RETRY
    
    # Policy engine (for advanced use)
    policy: Optional[Any] = None
    
    # Policy strings (e.g., ["policy:strict", "pii:redact"])
    policies: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "validator": str(self.validator) if self.validator else None,
            "llm_validator": self.llm_validator,
            "max_retries": self.max_retries,
            "on_fail": self.on_fail.value if isinstance(self.on_fail, GuardrailAction) else self.on_fail,
            "policies": self.policies,
        }


class WebSearchProvider(str, Enum):
    """Web search providers."""
    DUCKDUCKGO = "duckduckgo"
    GOOGLE = "google"
    BING = "bing"
    TAVILY = "tavily"
    SERPER = "serper"


@dataclass
class WebConfig:
    """
    Configuration for web search and fetch capabilities.
    
    Consolidates: web_search, web_fetch
    
    Usage:
        # Simple enable
        Agent(web=True)
        
        # With config
        Agent(web=WebConfig(
            search=True,
            fetch=True,
            search_provider="duckduckgo",
            max_results=5,
        ))
    """
    # Enable web search
    search: bool = True
    
    # Enable web fetch (retrieve full page content)
    fetch: bool = True
    
    # Search provider
    search_provider: Union[str, WebSearchProvider] = WebSearchProvider.DUCKDUCKGO
    
    # Search settings
    max_results: int = 5
    
    # Search config dict (for provider-specific settings)
    search_config: Optional[Dict[str, Any]] = None
    
    # Fetch config dict
    fetch_config: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "search": self.search,
            "fetch": self.fetch,
            "search_provider": self.search_provider.value if isinstance(self.search_provider, WebSearchProvider) else self.search_provider,
            "max_results": self.max_results,
            "search_config": self.search_config,
            "fetch_config": self.fetch_config,
        }


class OutputPreset(str, Enum):
    """Output style presets."""
    MINIMAL = "minimal"
    NORMAL = "normal"
    VERBOSE = "verbose"
    DEBUG = "debug"
    SILENT = "silent"


@dataclass
class OutputConfig:
    """
    Configuration for agent output behavior.
    
    Consolidates: verbose, markdown, stream, metrics, reasoning_steps, output_style
    
    DEFAULT: output="silent" (zero overhead, fastest performance)
    
    Usage:
        # Default is silent mode (no output overhead, programmatic use)
        Agent(instructions="...")  # Uses output="silent"
        
        # Actions mode (tool calls + final output trace)
        Agent(output="actions")
        
        # Verbose mode with Rich panels
        Agent(output="verbose")
        
        # JSON mode for piping
        Agent(output="json")
        
        # With config
        Agent(output=OutputConfig(
            verbose=True,
            markdown=True,
            stream=True,
            metrics=True,
            reasoning_steps=True,
        ))
    """
    # Verbosity - False by default for silent mode (fastest)
    verbose: bool = False
    
    # Formatting - False by default for silent mode
    markdown: bool = False
    
    # Streaming
    stream: bool = False
    
    # Metrics display
    metrics: bool = False
    
    # Show reasoning steps
    reasoning_steps: bool = False
    
    # Output style (custom styling)
    style: Optional[Any] = None
    
    # Actions trace mode - shows tool calls, agent lifecycle, final output
    # When True, registers callbacks and outputs to stderr
    # DEFAULT: False for zero overhead (silent mode)
    actions_trace: bool = False
    
    # JSON output mode - emit JSONL events for piping
    json_output: bool = False
    
    # Simple output mode - just print response without panels
    simple_output: bool = False
    
    # Show LLM parameters (for debug mode)
    show_parameters: bool = False
    
    # Status trace mode - clean inline status updates
    # Shows: [timestamp] Calling LLM..., Executing tool..., Response: ...
    status_trace: bool = False
    
    # Editor output mode - beginner-friendly numbered steps
    # Shows: Step 1: 📄 Creating file: path → ✓ Done
    editor_output: bool = False
    
    # Output file - save agent response to file automatically
    # When set, saves the response to the specified file path
    output_file: Optional[str] = None
    
    # Output template - format template for the response
    # Agent will be instructed to follow this template when generating response
    # Example: "# {{title}}\n\n{{content}}\n\n---\nGenerated by AI"
    template: Optional[str] = None
    
    # Tool output limit - maximum characters for tool output
    # Default: 16000 chars (≈ 4000 tokens) to prevent runaway tool outputs
    # Alias reconciled with ToolConfig.output_limit (ToolConfig wins when supplied);
    # default sourced from DEFAULT_TOOL_OUTPUT_LIMIT to avoid drift.
    tool_output_limit: int = DEFAULT_TOOL_OUTPUT_LIMIT

    def __post_init__(self) -> None:
        if not isinstance(self.tool_output_limit, int) or self.tool_output_limit <= 0:
            raise ValueError(
                "OutputConfig.tool_output_limit must be a positive integer."
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "verbose": self.verbose,
            "markdown": self.markdown,
            "stream": self.stream,
            "metrics": self.metrics,
            "reasoning_steps": self.reasoning_steps,
            "actions_trace": self.actions_trace,
            "json_output": self.json_output,
            "simple_output": self.simple_output,
            "show_parameters": self.show_parameters,
            "status_trace": self.status_trace,
            "editor_output": self.editor_output,
            "output_file": self.output_file,
            "template": self.template,
            "tool_output_limit": self.tool_output_limit,
        }


class ExecutionPreset(str, Enum):
    """Execution mode presets."""
    FAST = "fast"
    BALANCED = "balanced"
    THOROUGH = "thorough"
    UNLIMITED = "unlimited"


@dataclass
class PreCompactionMemoryFlushConfig:
    """Bounded policy for extracting durable memories before compaction.

    The feature is enabled only when this config (or ``True``) is assigned to
    ``ExecutionConfig.pre_compaction_memory_flush``. The nested config defaults
    to enabled so ``PreCompactionMemoryFlushConfig(...)`` is ergonomic while
    the containing execution feature remains default-off.
    """

    enabled: bool = True
    timeout_seconds: float = 20.0
    min_turns_to_flush: int = 2
    max_flush_tokens: int = 8000
    llm: Optional[str] = None

    def __post_init__(self) -> None:
        try:
            self.timeout_seconds = float(self.timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise ValueError("timeout_seconds must be finite and positive") from exc
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if self.min_turns_to_flush < 1:
            raise ValueError("min_turns_to_flush must be >= 1")
        if self.max_flush_tokens < 1:
            raise ValueError("max_flush_tokens must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "timeout_seconds": self.timeout_seconds,
            "min_turns_to_flush": self.min_turns_to_flush,
            "max_flush_tokens": self.max_flush_tokens,
            "llm": self.llm,
        }


@dataclass
class ExecutionConfig:
    """
    Configuration for agent execution limits.
    
    Consolidates: max_iter, max_rpm, max_execution_time, max_retry_limit,
                  allow_code_execution, code_execution_mode, rate_limiter
    
    Usage:
        # Simple preset
        Agent(execution="thorough")
        
        # With config
        Agent(execution=ExecutionConfig(
            max_iter=50,
            max_rpm=100,
            max_execution_time=300,
            max_retry_limit=5,
        ))
        
        # With code execution and rate limiter
        Agent(execution=ExecutionConfig(
            code_execution=True,
            code_mode="safe",
            rate_limiter=my_limiter,
        ))
        
        # With token budget guard
        Agent(execution=ExecutionConfig(
            max_budget=0.50,              # Hard USD limit per agent run
            on_budget_exceeded="stop",    # "stop" | "warn" | callable
        ))
    """
    # Iteration limits
    max_iter: int = 20

    # Unified multi-step tool budget (loop steps). When set, this is the single
    # knob honoured identically by BOTH tool-execution loops (OpenAI-native and
    # LiteLLM/custom) instead of the divergent max_iter/max_tool_calls_per_turn
    # defaults. None = fall back to max_iter (backward compatible).
    max_steps: Optional[int] = None
    
    # Rate limiting
    # When set (positive int) and ``rate_limiter`` is omitted, the Agent
    # auto-creates ``RateLimiter(requests_per_minute=max_rpm)``. Provide
    # ``rate_limiter`` explicitly for burst/TPM control (it takes precedence).
    max_rpm: Optional[int] = None
    
    # Time limits: per-turn wall-clock seconds for the loop guard.
    # None = loop-guard default (600s); 0 = no time limit.
    max_execution_time: Optional[int] = None
    
    # Retry settings
    max_retry_limit: int = 2
    retry_initial_delay: float = 1.0  # seconds
    retry_backoff_factor: float = 2.0
    retry_jitter: float = 0.1  # fraction of computed delay
    
    # Tool-call budget; see resolved_max_tool_calls for provider and resume limits.
    max_tool_calls_per_turn: int = 10
    
    # Code execution (consolidated from allow_code_execution + code_execution_mode)
    code_execution: bool = False
    code_mode: str = "safe"  # "safe", "unsafe" or "isolated"
    
    # Code-execution-with-tools (code mode): when True, model-generated code may
    # call the agent's registered tools directly via injected proxies, enabling
    # multi-step tool pipelines in a single turn (intermediate results stay out
    # of context). Opt-in and gated by code_tools_allow + the approval framework.
    code_tools: bool = False

    # Explicit per-run allow-list of tool names callable from code when
    # code_tools is enabled. None/empty = no tools exposed (safe default).
    code_tools_allow: Optional[List[str]] = None
    
    # Rate limiter instance (consolidated from standalone rate_limiter param)
    rate_limiter: Optional[Any] = None

    # Context compaction: automatically compact chat_history when approaching token limit.
    # DEFAULT CHANGED: Previously False, now True (with deprecation warning period).
    # Usage: Agent(execution=ExecutionConfig(context_compaction=False))  # to disable
    # Or: Agent(execution=ExecutionConfig(context_compaction=my_policy))  # custom policy
    context_compaction: Union[bool, "ContextCompactionPolicy"] = False  # Keep False during deprecation period

    # Optional best-effort memory extraction immediately before compaction.
    # False preserves existing latency/cost and performs no extra LLM call.
    pre_compaction_memory_flush: Union[bool, PreCompactionMemoryFlushConfig] = False

    # Token limit before compaction triggers. None = auto-detect from model metadata.
    max_context_tokens: Optional[int] = None
    
    # Compaction strategy to use when context_compaction is enabled.
    # Defaults to TRUNCATE for backward compatibility.
    compaction_strategy: Optional["CompactionStrategy"] = None

    # Proactive, cache-aware background compaction (Issue #9104).
    # Opt-in (False by default) to preserve existing compaction thresholds and
    # avoid background summarization calls unless explicitly requested.
    proactive_compaction: Union[bool, "CompactionConfig"] = False

    # Token budget guard — hard dollar limit per agent run.
    # None = disabled (zero overhead). Float = max USD spend.
    max_budget: Optional[float] = None

    # Action when budget exceeded: "stop" (default) raises BudgetExceededError,
    # "warn" logs warning but continues, or callable(total_cost, max_budget).
    on_budget_exceeded: Any = "stop"
    
    # Parallel tool execution (Gap 2): Enable parallel execution of batched LLM tool calls
    # When True, multiple tool calls from LLM are executed concurrently instead of sequentially
    # Default False preserves existing behavior for backward compatibility.
    # This is the single source of truth; ToolConfig.parallel is a deprecated alias.
    # None is accepted only as an internal "not set" sentinel (normalised to False
    # in __post_init__) so the Agent can tell an explicit False from an omitted one
    # and reject a conflicting ToolConfig(parallel=True) instead of silently winning.
    parallel_tool_calls: Optional[bool] = None

    # Auto-continue a final answer cut off by the output-token limit
    # (finish_reason="length"): True = up to 3 continuations (default),
    # False/0 = disabled (surface ``length_truncated`` immediately), int = cap.
    output_continuation: Union[bool, int] = True

    # Durable tool-loop replay. Default-off keeps the execution hot path free
    # of journal construction and SQLite writes.
    durable: bool = False
    journal_path: Optional[str] = None
    resume_run_id: Optional[str] = None

    def __post_init__(self) -> None:
        """Post-initialization processing with deprecation warnings and validation."""
        # parallel_tool_calls uses None as an internal "not set" sentinel so the
        # Agent can distinguish an explicit False from an omitted default. Record
        # explicitness, then normalise to a plain bool for every downstream reader.
        self._parallel_tool_calls_explicit = self.parallel_tool_calls is not None
        self.parallel_tool_calls = bool(self.parallel_tool_calls)
        # Validate the unified step budget early (before any early returns below).
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError("ExecutionConfig.max_steps must be >= 1 when set.")
        # code_mode is a security-shaped switch: "safe" (subprocess, no tools),
        # "unsafe" (same-process + tools, timeout not enforced), or "isolated"
        # (subprocess + tools bridged back to the parent under the approval
        # gate). Reject typos loudly rather than silently degrading isolation.
        if self.code_mode not in ("safe", "unsafe", "isolated"):
            raise ValueError(
                "ExecutionConfig.code_mode must be 'safe', 'unsafe' or "
                f"'isolated'; got {self.code_mode!r}."
            )
        # Handle context_compaction serialization round-trip
        if isinstance(self.context_compaction, dict):
            from ..context.policy import ContextCompactionPolicy
            self.context_compaction = ContextCompactionPolicy.from_dict(
                self.context_compaction
            )
        if isinstance(self.pre_compaction_memory_flush, dict):
            self.pre_compaction_memory_flush = PreCompactionMemoryFlushConfig(
                **self.pre_compaction_memory_flush
            )
        if isinstance(self.proactive_compaction, dict):
            from ..compaction.config import CompactionConfig
            self.proactive_compaction = CompactionConfig(
                **self.proactive_compaction
            )
        
        # Emit deprecation warning once per process for default behavior change.
        # Walk the stack once — dataclass __init__ uses caller filename "<string>".
        if self.context_compaction is False:
            if getattr(ExecutionConfig, '_context_compaction_internal', False):
                return
            if getattr(ExecutionConfig, '_context_compaction_warned', False):
                return
            import warnings
            import inspect
            _INTERNAL = ('praisonaiagents', 'test_', '__pycache__')
            frame = inspect.currentframe()
            try:
                caller = frame.f_back if frame else None
                is_internal = False
                while caller is not None:
                    if any(p in caller.f_code.co_filename for p in _INTERNAL):
                        is_internal = True
                        break
                    caller = caller.f_back
                if is_internal:
                    ExecutionConfig._context_compaction_internal = True
                    return
                warnings.warn(
                    "ExecutionConfig.context_compaction will default to True in the next "
                    "release for proactive context overflow protection. To disable, explicitly "
                    "set context_compaction=False. To use the new default early, set "
                    "context_compaction=True.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                ExecutionConfig._context_compaction_warned = True
            finally:
                del frame
        
        # Validate retry configuration parameters
        if self.retry_initial_delay <= 0:
            raise ValueError("ExecutionConfig.retry_initial_delay must be positive.")
        if self.retry_backoff_factor < 1.0:
            raise ValueError("ExecutionConfig.retry_backoff_factor must be >= 1.0.")
        if self.retry_jitter < 0:
            raise ValueError("ExecutionConfig.retry_jitter must be non-negative.")

    def resolved_max_steps(self) -> int:
        """Single, unified step budget honoured by both tool-execution loops.

        Returns max_steps when explicitly set, otherwise falls back to max_iter
        so existing defaults keep working (backward compatible).
        """
        if self.max_steps is not None:
            return self.max_steps
        return self.max_iter

    def resolved_max_tool_calls(self) -> int:
        """Return the configured tool-call budget.

        LiteLLM tool loops count calls across model responses, not just calls
        in one parallel batch. Their counter starts fresh on durable resume,
        so an interrupted and resumed turn may exceed the configured budget
        in total. The native OpenAI tool loop enforces the same budget.
        ``max_steps`` separately bounds loop iterations rather than tool calls,
        since one model response can request multiple tools.
        """
        return self.max_tool_calls_per_turn

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "max_iter": self.max_iter,
            "max_steps": self.max_steps,
            "max_tool_calls_per_turn": self.max_tool_calls_per_turn,
            "max_rpm": self.max_rpm,
            "max_execution_time": self.max_execution_time,
            "max_retry_limit": self.max_retry_limit,
            "retry_initial_delay": self.retry_initial_delay,
            "retry_backoff_factor": self.retry_backoff_factor,
            "retry_jitter": self.retry_jitter,
            "code_execution": self.code_execution,
            "code_mode": self.code_mode,
            "code_tools": self.code_tools,
            "code_tools_allow": self.code_tools_allow,
            "context_compaction": (
                self.context_compaction.to_dict() 
                if hasattr(self.context_compaction, 'to_dict') 
                else self.context_compaction
            ),
            "pre_compaction_memory_flush": (
                self.pre_compaction_memory_flush.to_dict()
                if hasattr(self.pre_compaction_memory_flush, "to_dict")
                else self.pre_compaction_memory_flush
            ),
            "max_context_tokens": self.max_context_tokens,
            "compaction_strategy": self.compaction_strategy.value if self.compaction_strategy and hasattr(self.compaction_strategy, 'value') else (str(self.compaction_strategy) if self.compaction_strategy else None),
            "proactive_compaction": (
                asdict(self.proactive_compaction)
                if not isinstance(self.proactive_compaction, bool)
                and hasattr(self.proactive_compaction, "proactive_precompute")
                else self.proactive_compaction
            ),
            "max_budget": self.max_budget,
            "parallel_tool_calls": self.parallel_tool_calls,
            "output_continuation": self.output_continuation,
            "durable": self.durable,
            "journal_path": self.journal_path,
            "resume_run_id": self.resume_run_id,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExecutionConfig":
        """Create ExecutionConfig from dictionary."""
        # Handle context_compaction policy restoration
        context_compaction = data.get("context_compaction", False)
        if isinstance(context_compaction, dict):
            from ..context.policy import ContextCompactionPolicy
            context_compaction = ContextCompactionPolicy.from_dict(context_compaction)

        # Handle compaction_strategy restoration (serialised as a string value in to_dict)
        compaction_strategy = data.get("compaction_strategy")
        if isinstance(compaction_strategy, str):
            from ..compaction.strategy import CompactionStrategy
            try:
                compaction_strategy = CompactionStrategy(compaction_strategy)
            except ValueError:
                compaction_strategy = None

        return cls(
            max_iter=data.get("max_iter", 20),
            max_steps=data.get("max_steps", None),
            max_tool_calls_per_turn=data.get("max_tool_calls_per_turn", 10),
            max_rpm=data.get("max_rpm", None),
            max_execution_time=data.get("max_execution_time", None),
            max_retry_limit=data.get("max_retry_limit", 2),
            retry_initial_delay=data.get("retry_initial_delay", 1.0),
            retry_backoff_factor=data.get("retry_backoff_factor", 2.0),
            retry_jitter=data.get("retry_jitter", 0.1),
            code_execution=data.get("code_execution", False),
            code_mode=data.get("code_mode", "safe"),
            code_tools=data.get("code_tools", False),
            code_tools_allow=data.get("code_tools_allow", None),
            context_compaction=context_compaction,
            pre_compaction_memory_flush=data.get(
                "pre_compaction_memory_flush", False
            ),
            max_context_tokens=data.get("max_context_tokens", None),
            compaction_strategy=compaction_strategy,
            proactive_compaction=data.get("proactive_compaction", False),
            max_budget=data.get("max_budget", None),
            parallel_tool_calls=data.get("parallel_tool_calls", None),
            output_continuation=data.get("output_continuation", True),
            durable=data.get("durable", False),
            journal_path=data.get("journal_path", None),
            resume_run_id=data.get("resume_run_id", None),
        )


def _mask_profile_key(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Keep ``${ENV}`` and secret refs as written; mask a literal key like AuthProfile.to_dict."""
    profile = dict(profile)
    key = profile.get("api_key")
    if isinstance(key, str) and key and not (key.startswith("${") and key.endswith("}")):
        profile["api_key"] = "***" + key[-4:]
    return profile


@dataclass
class LLMConfig:
    """
    Configuration for LLM model settings.
    
    Groups all LLM-related parameters including model selection, 
    API settings, and fallback configuration.
    
    Usage:
        # With primary model only
        Agent(llm_config=LLMConfig(model="gpt-4o"))
        
        # With fallback chain
        Agent(llm_config=LLMConfig(
            model="gpt-4o",
            fallback_models=["claude-3-5-sonnet", "gpt-4o-mini"],
            base_url="https://api.example.com",
            api_key="sk-...",
        ))
        
        # With LiteLLM-style provider prefix
        Agent(llm_config=LLMConfig(
            model="anthropic/claude-3-5-sonnet",
            fallback_models=["openai/gpt-4o", "openai/gpt-4o-mini"],
        ))
    """
    # Primary model to use (required)
    model: str
    
    # Ordered fallback models for resilience (optional)
    fallback_models: Optional[List[str]] = None
    
    # API endpoint override (optional)
    base_url: Optional[str] = None
    
    # API key (optional, defaults to env vars)
    api_key: Optional[str] = None
    
    # Additional auth headers (optional)
    auth: Optional[Dict[str, str]] = None

    # Credential failover profiles: dicts of AuthProfile fields. api_key may be
    # plaintext, ${ENV} or a secret ref; to_dict() masks plaintext keys.
    auth_profiles: Optional[List[Dict[str, Any]]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model": self.model,
            "fallback_models": list(self.fallback_models) if self.fallback_models else None,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "auth": dict(self.auth) if self.auth else None,
            "auth_profiles": [_mask_profile_key(p) for p in self.auth_profiles] if self.auth_profiles is not None else None,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LLMConfig":
        """Create LLMConfig from dictionary."""
        return cls(
            model=data["model"],
            fallback_models=list(data["fallback_models"]) if data.get("fallback_models") else None,
            base_url=data.get("base_url"),
            api_key=data.get("api_key"),
            auth=dict(data["auth"]) if data.get("auth") else None,
            auth_profiles=[dict(p) for p in data["auth_profiles"]] if data.get("auth_profiles") is not None else None,
        )


@dataclass  
class ToolConfig:
    """
    Configuration for tool execution behavior.
    
    Configuration for tool execution behavior including timeout, retry policy, parallel execution,
    and artifact storage for large outputs.
    
    Usage:
        # Simple enable with defaults
        Agent(tool_config=ToolConfig())
        
        # With custom settings
        Agent(tool_config=ToolConfig(
            timeout=60,
            retry_policy=RetryPolicy(max_attempts=5),
            parallel=True,
        ))
        
        # With artifact storage for large outputs
        Agent(tool_config=ToolConfig(
            output_limit=32000,
            enable_artifacts=True,
            artifact_retention_days=14,
        ))
    """
    # Tool execution timeout in seconds  
    timeout: Optional[int] = None
    
    # Retry policy for tool execution with exponential backoff
    retry_policy: Optional[Any] = None  # RetryPolicy, or a dict of its fields
    
    # DEPRECATED ALIAS for ExecutionConfig.parallel_tool_calls, which is the
    # single source of truth for "run batched LLM tool calls in parallel".
    # None (the default) means "not set here" -- the value is taken from
    # execution=ExecutionConfig(parallel_tool_calls=...). An explicit True/False
    # feeds that field instead; a value that contradicts an explicit
    # ExecutionConfig(parallel_tool_calls=True) raises TypeError at Agent().
    parallel: Optional[bool] = None
    
    # Tool output handling and artifact storage
    output_limit: int = DEFAULT_TOOL_OUTPUT_LIMIT  # Maximum bytes before spilling to artifact store
    output_max_lines: Optional[int] = None  # Maximum lines before spilling
    output_direction: str = "both"  # Truncation direction: "head", "tail", or "both"
    enable_artifacts: bool = False  # Whether to enable artifact storage (default False for backward compat)
    artifact_retention_days: int = 7  # Days to retain artifacts before garbage collection
    artifact_store: Optional[Any] = None  # Custom artifact store instance
    redact_secrets: bool = True  # Whether to redact secrets from artifacts

    # Allow resolving tool calls via the process-global @tool registry when a
    # tool name is not in this agent's declared tools=[...]. Default False so an
    # agent is scoped strictly to its own tools (safe by default); opt in for
    # plugin-host style dynamic dispatch.
    allow_global_tools: bool = False

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        if isinstance(self.retry_policy, dict):
            from ..tools.retry import RetryPolicy
            self.retry_policy = RetryPolicy.from_dict(self.retry_policy)
        if self.output_limit <= 0:
            raise ValueError("tool_config.output_limit must be > 0")
        if self.output_max_lines is not None and self.output_max_lines <= 0:
            raise ValueError("tool_config.output_max_lines must be > 0 when provided")
        if self.output_direction not in {"head", "tail", "both"}:
            raise ValueError("tool_config.output_direction must be one of: 'head', 'tail', 'both'")
        if self.artifact_retention_days < 0:
            raise ValueError("tool_config.artifact_retention_days must be >= 0")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timeout": self.timeout,
            "retry_policy": (
                self.retry_policy.to_dict()
                if hasattr(self.retry_policy, 'to_dict')
                else self.retry_policy
            ),
            "parallel": self.parallel,
            "output_limit": self.output_limit,
            "output_max_lines": self.output_max_lines,
            "output_direction": self.output_direction,
            "enable_artifacts": self.enable_artifacts,
            "artifact_retention_days": self.artifact_retention_days,
            "artifact_store": self.artifact_store,
            "redact_secrets": self.redact_secrets,
            "allow_global_tools": self.allow_global_tools,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ToolConfig":
        """Create ToolConfig from dictionary; an unknown key raises TypeError."""
        valid = list(cls.__dataclass_fields__)
        unknown = [key for key in data if key not in valid]
        if unknown:
            raise TypeError(
                f"Unknown keys for tool_config: {unknown}. Valid keys: {valid}."
            )
        return cls(**data)


@dataclass
class TemplateConfig:
    """
    Configuration for prompt templates.
    
    The system template replaces the default persona. Other system context,
    such as rules and memory, is still included when use_system_prompt is true.
    The prompt template substitutes literal {input} or prefixes the input if
    that placeholder is absent. The response template adds a format instruction
    to the model request.
    
    Usage:
        Agent(templates=TemplateConfig(
            system="You are a helpful assistant...",
            prompt="User query: {input}",
            response="Response format...",
            use_system_prompt=True,
        ))
    """
    # Templates
    system: Optional[str] = None
    prompt: Optional[str] = None
    response: Optional[str] = None
    
    # System prompt behavior
    use_system_prompt: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "system": self.system,
            "prompt": self.prompt,
            "response": self.response,
            "use_system_prompt": self.use_system_prompt,
        }


@dataclass
class CachingConfig:
    """
    Configuration for caching behavior.
    
    Consolidates: cache, prompt_caching
    
    Usage:
        # Simple enable
        Agent(caching=True)
        
        # With config
        Agent(caching=CachingConfig(
            enabled=True,
            prompt_caching=True,
        ))
    """
    # Response caching
    enabled: bool = True
    
    # Prompt caching (provider-specific)
    prompt_caching: Optional[bool] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "prompt_caching": self.prompt_caching,
        }


@dataclass
class HooksConfig:
    """
    Configuration for agent hooks/callbacks.
    
    Consolidates: hooks, step_callback
    
    Usage:
        Agent(hooks=HooksConfig(
            on_step=my_step_callback,
            on_tool_call=my_tool_callback,
            middleware=[my_middleware],
        ))
    """
    # Step callback: invoked once per agent step (one model call) with the
    # ``ModelResponse`` for that step. Routed onto the ``after_model``
    # middleware slot; the return value is ignored.
    on_step: Optional[Callable] = None
    
    # Tool call callback: invoked before every tool the agent executes with the
    # ``ToolRequest`` (``.tool_name`` / ``.arguments``). Routed onto the
    # ``before_tool`` middleware slot; the return value is ignored.
    on_tool_call: Optional[Callable] = None
    
    # Middleware list
    middleware: List[Any] = field(default_factory=list)

    # Optional per-agent HookRegistry for event-based hooks (BEFORE_TOOL,
    # AFTER_AGENT, ...). When None the agent uses the process-wide default
    # registry (so plugins bridged into it still fire). Set this to a private
    # ``HookRegistry()`` to keep event hooks registered for THIS agent from
    # firing on unrelated agents that share the default registry.
    registry: Optional[Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "on_step": str(self.on_step) if self.on_step else None,
            "on_tool_call": str(self.on_tool_call) if self.on_tool_call else None,
            "middleware": [str(m) for m in self.middleware],
            "registry": type(self.registry).__name__ if self.registry is not None else None,
        }


@dataclass
class SkillsConfig:
    """
    Configuration for agent skills.
    
    Consolidates: skills, skills_dirs
    
    Usage:
        # Simple list
        Agent(skills=["./my-skill", "code-review"])
        
        # With config
        Agent(skills=SkillsConfig(
            paths=["./my-skill"],
            dirs=["~/.praisonai/skills/"],
            auto_discover=True,
        ))
    """
    # Direct skill paths
    paths: List[str] = field(default_factory=list)
    
    # Directories to scan for skills
    dirs: List[str] = field(default_factory=list)
    
    # Auto-discover from default locations
    auto_discover: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "paths": self.paths,
            "dirs": self.dirs,
            "auto_discover": self.auto_discover,
        }


@dataclass
class MultiAgentHooksConfig:
    """
    Configuration for multi-agent orchestration hooks/callbacks.
    
    Consolidates: completion_checker, on_task_start, on_task_complete
    
    Usage:
        AgentManager(
            agents=[...],
            hooks=MultiAgentHooksConfig(
                on_task_start=my_start_callback,
                on_task_complete=my_complete_callback,
                completion_checker=my_checker,
            )
        )
    """
    # Task lifecycle callbacks
    on_task_start: Optional[Callable] = None
    on_task_complete: Optional[Callable] = None
    
    # Custom completion checker
    completion_checker: Optional[Callable] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "on_task_start": str(self.on_task_start) if self.on_task_start else None,
            "on_task_complete": str(self.on_task_complete) if self.on_task_complete else None,
            "completion_checker": str(self.completion_checker) if self.completion_checker else None,
        }


@dataclass
class MultiAgentOutputConfig:
    """
    Configuration for multi-agent output behavior.
    
    Consolidates: verbose, stream
    
    Usage:
        # Simple preset
        AgentManager(agents=[...], output="verbose")
        
        # With config
        AgentManager(
            agents=[...],
            output=MultiAgentOutputConfig(verbose=2, stream=True)
        )
    """
    # Verbosity level (0=silent, 1=minimal, 2+=verbose)
    verbose: int = 0
    
    # Streaming output - False by default for sync multi-agent compatibility
    stream: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "verbose": self.verbose,
            "stream": self.stream,
        }


@dataclass
class MultiAgentExecutionConfig:
    """
    Configuration for multi-agent execution limits.
    
    Consolidates: max_iter, max_retries
    
    Usage:
        AgentManager(
            agents=[...],
            execution=MultiAgentExecutionConfig(max_iter=20, max_retries=5)
        )
    """
    # Maximum iterations per task
    max_iter: int = 10
    
    # Maximum retries on failure
    max_retries: int = 5
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "max_iter": self.max_iter,
            "max_retries": self.max_retries,
        }


@dataclass
class MultiAgentPlanningConfig:
    """
    Configuration for multi-agent planning mode.
    
    Consolidates: planning, planning_llm, auto_approve_plan, planning_tools, planning_reasoning
    
    Usage:
        # Simple enable
        AgentManager(agents=[...], planning=True)
        
        # With config
        AgentManager(
            agents=[...],
            planning=MultiAgentPlanningConfig(
                llm="gpt-4o",
                auto_approve=True,
                reasoning=True,
            )
        )
    """
    # Planning LLM model
    llm: Optional[str] = None
    
    # Auto-approve generated plans
    auto_approve: bool = False
    
    # Planning tools
    tools: Optional[List[Any]] = None
    
    # Enable reasoning in planning
    reasoning: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "llm": self.llm,
            "auto_approve": self.auto_approve,
            "tools": self.tools,
            "reasoning": self.reasoning,
        }


@dataclass
class MultiAgentMemoryConfig:
    """
    Configuration for multi-agent shared memory.
    
    Consolidates: memory, memory_config, embedder, user_id
    
    Usage:
        # Simple enable
        AgentManager(agents=[...], memory=True)
        
        # With config
        AgentManager(
            agents=[...],
            memory=MultiAgentMemoryConfig(
                user_id="user123",
                embedder={"provider": "openai"},
                config={"provider": "rag"},
            )
        )
    """
    # User identification
    user_id: Optional[str] = None
    
    # Embedder configuration
    embedder: Optional[Any] = None
    
    # Memory provider config
    config: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "user_id": self.user_id,
            "embedder": self.embedder,
            "config": self.config,
        }


# Resolve ToolSearchConfig from tools module to avoid duplication.
# Deferred via PEP 562 module-level __getattr__ so that `import Agent`
# does not eagerly initialise the whole tools subsystem (see issue #3191).
_TOOL_SEARCH_CONFIG_CACHE = None


def _resolve_tool_search_config():
    # Memoize so the resolved class (including the ImportError fallback) is a
    # single stable object. Without this, the fallback path would define a new
    # dataclass per call, breaking isinstance() checks across invocations.
    global _TOOL_SEARCH_CONFIG_CACHE
    if _TOOL_SEARCH_CONFIG_CACHE is not None:
        return _TOOL_SEARCH_CONFIG_CACHE
    try:
        from ..tools.tool_search import ToolSearchConfig as _ToolSearchConfig
        _TOOL_SEARCH_CONFIG_CACHE = _ToolSearchConfig
    except ImportError:
        # Fallback minimal config if tools module not available
        @dataclass
        class FallbackToolSearchConfig:
            enabled: Union[bool, str] = "auto"
            threshold_pct: float = 10.0
            search_default_limit: int = 5
            max_search_limit: int = 20
            core_tools: Optional[FrozenSet[str]] = None
        _TOOL_SEARCH_CONFIG_CACHE = FallbackToolSearchConfig
    return _TOOL_SEARCH_CONFIG_CACHE


class AutonomyLevel(str, Enum):
    """Autonomy levels for agent behavior."""
    SUGGEST = "suggest"
    AUTO_EDIT = "auto_edit"
    FULL_AUTO = "full_auto"

# Type aliases for Union types used in Agent.__init__
MemoryParam = Union[bool, MemoryConfig, Any]  # Any = MemoryManager instance
KnowledgeParam = Union[bool, List[str], KnowledgeConfig, Any]  # Any = KnowledgeBase instance
PlanningParam = Union[bool, PlanningConfig]
ReflectionParam = Union[bool, ReflectionConfig]
GuardrailParam = Union[bool, Callable[..., Tuple[bool, Any]], GuardrailConfig, Any]  # Any = GuardrailEngine
WebParam = Union[bool, WebConfig]
OutputParam = Union[str, OutputConfig]  # str = preset name
ExecutionParam = Union[str, ExecutionConfig]  # str = preset name
TemplateParam = TemplateConfig
CachingParam = Union[bool, CachingConfig]
HooksParam = Union[List[Any], HooksConfig]
SkillsParam = Union[List[str], SkillsConfig]
AutonomyParam = Union[bool, Dict[str, Any], "AutonomyConfig"]
ToolSearchParam = Union[bool, str, Dict[str, Any], "ToolSearchConfig"]
ToolParam = Union[bool, ToolConfig]  # bool = defaults, ToolConfig = custom


# =============================================================================
# PRECEDENCE LADDER RESOLVERS
# =============================================================================
# Precedence: Instance > Config > Array > Dict > String > Bool > Default
#
# These resolvers normalize various input types into the canonical Config form.
# This allows users to pass simplified inputs while maintaining type safety.


def resolve_memory(value: MemoryParam) -> Optional[MemoryConfig]:
    """
    Resolve memory= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py with
    special handling for backward compatibility.
    
    Args:
        value: Memory parameter in any supported form
        
    Returns:
        MemoryConfig if enabled, None if disabled
    """
    from .param_resolver import resolve_memory as _resolve
    
    # Special case: handle string backends not in MEMORY_PRESETS
    if isinstance(value, str):
        try:
            # Try to resolve with canonical resolver first
            return _resolve(value, MemoryConfig)
        except ValueError:
            # Fall back to old behavior for custom/unknown backends
            try:
                backend = MemoryBackend(value.lower())
            except ValueError:
                backend = value  # Allow custom backend strings
            return MemoryConfig(backend=backend)
    
    # Special case: handle arbitrary instances with passthrough
    if not isinstance(value, (type(None), bool, dict, list, tuple, MemoryConfig)):
        # Try canonical resolver first
        result = _resolve(value, MemoryConfig)
        # If canonical resolver returns None for an instance, pass it through
        if result is None and hasattr(value, '__class__'):
            return value
        return result
    
    # Default: use canonical resolver
    return _resolve(value, MemoryConfig)


def resolve_knowledge(value: KnowledgeParam) -> Optional[KnowledgeConfig]:
    """
    Resolve knowledge= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py.
    Kept for backward compatibility with tests.
    
    Args:
        value: Knowledge parameter in any supported form
        
    Returns:
        KnowledgeConfig if enabled, None if disabled
    """
    from .param_resolver import resolve_knowledge as _resolve
    return _resolve(value, KnowledgeConfig)


def resolve_planning(value: PlanningParam) -> Optional[PlanningConfig]:
    """
    Resolve planning= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py.
    Kept for backward compatibility with tests.
    """
    from .param_resolver import resolve_planning as _resolve
    return _resolve(value, PlanningConfig)


def resolve_reflection(value: ReflectionParam) -> Optional[ReflectionConfig]:
    """
    Resolve reflection= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py.
    Kept for backward compatibility with tests.
    """
    from .param_resolver import resolve_reflection as _resolve
    return _resolve(value, ReflectionConfig)


def resolve_guardrails(value: GuardrailParam) -> Optional[GuardrailConfig]:
    """
    Resolve guardrails= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py with
    special handling for callable validators.
    """
    from .param_resolver import resolve_guardrails as _resolve
    
    # Special case: wrap callable in GuardrailConfig for backward compatibility
    if callable(value) and not isinstance(value, type):
        return GuardrailConfig(validator=value)
    
    # Default: use canonical resolver
    return _resolve(value, GuardrailConfig)


def resolve_web(value: WebParam) -> Optional[WebConfig]:
    """
    Resolve web= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py.
    Kept for backward compatibility with tests.
    """
    from .param_resolver import resolve_web as _resolve
    return _resolve(value, WebConfig)



def resolve_caching(value: CachingParam) -> Optional[CachingConfig]:
    """
    Resolve caching= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py.
    Kept for backward compatibility with tests.
    """
    from .param_resolver import resolve_caching as _resolve
    return _resolve(value, CachingConfig)


def resolve_autonomy(value: AutonomyParam) -> Optional["AutonomyConfig"]:
    """
    Resolve autonomy= parameter following precedence ladder.
    
    Delegates to the canonical resolver in param_resolver.py.
    Kept for backward compatibility with tests.
    """
    # Lazy: agent.autonomy (and, through it, escalation.types) is only needed
    # when a caller actually resolves an autonomy= value.
    from ..agent.autonomy import AutonomyConfig
    from .param_resolver import resolve_autonomy as _resolve
    return _resolve(value, AutonomyConfig)


def resolve_tools(value: ToolParam) -> Optional[ToolConfig]:
    """Resolve tools= parameter following precedence ladder."""
    if value is None or value is False:
        return None
    if value is True:
        return ToolConfig()
    if isinstance(value, dict):
        return ToolConfig.from_dict(value)
    if isinstance(value, ToolConfig):
        return value
    return value


@dataclass
class RuntimeConfig:
    """
    Configuration for agent runtime capabilities and requirements.
    
    Used to declare what capabilities an agent requires and validate
    against runtime implementations at config/selection time.
    
    Usage:
        # Agent that requires native hooks and streaming
        Agent(
            instructions="...",
            runtime=RuntimeConfig(
                required_capabilities={"native_hooks", "streaming_deltas"}
            )
        )
        
        # Agent with runtime preference  
        Agent(
            runtime=RuntimeConfig(
                preferred_runtime="native",
                required_capabilities={"tool_loop", "mcp_tools"},
                fallback_allowed=True
            )
        )
    """
    # Required capabilities for this agent (capability names or enum values)
    required_capabilities: Optional[Union[List[str], FrozenSet[str], List[Any], FrozenSet[Any]]] = None
    
    # Preferred runtime implementation name
    preferred_runtime: Optional[str] = None
    
    # Whether to allow fallback to other runtimes if preferred is unavailable
    fallback_allowed: bool = True
    
    # Fail fast validation (validate at agent creation vs first execution) 
    validate_on_creation: bool = True
    
    # Additional runtime metadata/hints
    metadata: Optional[Dict[str, Any]] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        """Normalize required_capabilities to a list."""
        if self.required_capabilities is not None:
            if isinstance(self.required_capabilities, str):
                self.required_capabilities = [self.required_capabilities]
            else:
                try:
                    self.required_capabilities = list(self.required_capabilities)
                except TypeError:
                    self.required_capabilities = [self.required_capabilities]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        req_caps = None
        if self.required_capabilities:
            req_caps = [
                cap.name.lower() if hasattr(cap, "name") else str(cap)
                for cap in self.required_capabilities
            ]
        return {
            "required_capabilities": req_caps,
            "preferred_runtime": self.preferred_runtime,
            "fallback_allowed": self.fallback_allowed,
            "validate_on_creation": self.validate_on_creation,
            "metadata": self.metadata,
        }


# Type aliases for runtime parameters
RuntimeParam = Union[bool, str, Dict[str, Any], RuntimeConfig, None]


# Known runtime names, keyed by their canonical spelling. Every alias maps to
# the runtime whose capability matrix the agent will actually use, so a name
# that resolves here can never silently drop capabilities downstream.
RUNTIME_ALIASES: Dict[str, str] = {
    "native": "native",
    "plugin_harness": "plugin-harness",
    "plugin-harness": "plugin-harness",
    "harness": "plugin-harness",
    "plugin": "plugin-harness",
    "reduced": "plugin-harness",
}


def canonical_runtime_name(value: str) -> str:
    """Normalise a runtime name; reject typos but allow genuine plugin names.

    Matching is case-insensitive, ignores surrounding whitespace, and treats
    ``-``/``_`` as interchangeable, mirroring the other preset resolvers.

    A value that names a known runtime resolves to its canonical spelling, so
    ``NATIVE``/`` native `` all map to ``native`` and pick up the full matrix
    instead of silently dropping capabilities. A value that is a close typo of
    a known runtime (e.g. ``nativ``) raises with a suggestion rather than
    degrading silently. A genuinely unknown name (e.g. a third-party plugin
    runtime registered later) is returned as-is so it can fall back to the
    reduced harness — matching the runtime registry, not a closed literal.
    """
    from .parse_utils import canonical_preset_key, make_preset_error, suggest_similar

    key = canonical_preset_key(value)
    if key in RUNTIME_ALIASES:
        return RUNTIME_ALIASES[key]
    known = sorted(set(RUNTIME_ALIASES))
    if suggest_similar(key, known):
        # Close enough to a known runtime that it is almost certainly a typo.
        # Pass the full alias set so the error can suggest the matched name
        # (e.g. "reducd" -> "reduced") rather than only canonical spellings.
        raise make_preset_error("runtime", value, known)
    # Unrecognised but not a near-miss: treat as an opaque plugin runtime name.
    return value


def resolve_runtime(value: RuntimeParam) -> Optional[RuntimeConfig]:
    """Resolve runtime= parameter following precedence ladder."""
    if value is None or value is False:
        return None
    if value is True:
        return RuntimeConfig()
    if isinstance(value, str):
        return RuntimeConfig(preferred_runtime=canonical_runtime_name(value))
    if isinstance(value, (list, set, tuple, frozenset)):
        return RuntimeConfig(required_capabilities=list(value))
    if isinstance(value, dict):
        config = RuntimeConfig(**value)
        if config.preferred_runtime is not None:
            config.preferred_runtime = canonical_runtime_name(config.preferred_runtime)
        return config
    if isinstance(value, RuntimeConfig):
        if value.preferred_runtime is None:
            return value
        # Return a normalised copy rather than mutating the caller's object,
        # so a config reused/compared after agent construction is unchanged.
        from dataclasses import replace
        return replace(
            value,
            preferred_runtime=canonical_runtime_name(value.preferred_runtime),
        )
    raise TypeError(
        f"Invalid runtime parameter type: {type(value).__name__}. "
        "Expected None/False, True, str, list, set, dict, or RuntimeConfig."
    )


__all__ = [
    # Enums
    "MemoryBackend",
    "LearnScope",
    "ChunkingStrategy",
    "GuardrailAction",
    "WebSearchProvider",
    "OutputPreset",
    "ExecutionPreset",
    "AutonomyLevel",
    # Config classes (Agent)
    "LearnConfig",
    "MemoryConfig",
    "KnowledgeConfig",
    "PlanningConfig",
    "ReflectionConfig",
    "RulesConfig",
    "GuardrailConfig",
    "WebConfig",
    "OutputConfig",
    "ExecutionConfig",
    "ToolConfig",
    "TemplateConfig",
    "CachingConfig",
    "HooksConfig",
    "SkillsConfig",
    "AutonomyConfig",
    "ToolSearchConfig",
    "RuntimeConfig",
    # Config classes (Multi-Agent)
    "MultiAgentHooksConfig",
    "MultiAgentOutputConfig",
    "MultiAgentExecutionConfig",
    "MultiAgentPlanningConfig",
    "MultiAgentMemoryConfig",
    # Type aliases
    "MemoryParam",
    "KnowledgeParam",
    "PlanningParam",
    "ReflectionParam",
    "GuardrailParam",
    "WebParam",
    "OutputParam",
    "ExecutionParam",
    "TemplateParam",
    "CachingParam",
    "HooksParam",
    "SkillsParam",
    "AutonomyParam",
    "ToolSearchParam", 
    "ToolParam",
    "RuntimeParam",
    # Precedence ladder resolvers
    "resolve_memory",
    "resolve_knowledge",
    "resolve_planning",
    "resolve_reflection",
    "resolve_guardrails",
    "resolve_web",
    "resolve_caching",
    "resolve_autonomy",
    "resolve_tools",
    "resolve_runtime",
    "canonical_runtime_name",
]


def __getattr__(name):
    """PEP 562 lazy attribute access.

    ``ToolSearchConfig`` is resolved (and the tools subsystem imported) only on
    first access, so ``from praisonaiagents import Agent`` does not eagerly load
    the entire tools package (issue #3191). ``AutonomyConfig`` follows the same
    pattern (issue #5056).
    """
    if name == "ToolSearchConfig":
        cfg = _resolve_tool_search_config()
        globals()["ToolSearchConfig"] = cfg  # cache for subsequent access
        return cfg
    if name == "AutonomyConfig":
        # Same idea for AutonomyConfig: keep the historical import path
        # (``from ...feature_configs import AutonomyConfig``) working without
        # loading agent.autonomy / escalation.types at module import (#5056).
        from ..agent.autonomy import AutonomyConfig
        globals()["AutonomyConfig"] = AutonomyConfig
        return AutonomyConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
