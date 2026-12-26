"""
PraisonAIDB adapter - implements the DbAdapter protocol from praisonaiagents.

This is the single owner of the "agent lifecycle -> conversation/state/knowledge
store" hooks for the wrapper. It is the live path core routes to via
``MemoryConfig(db=PraisonAIDB(...))`` (see ``praisonaiagents/db/__init__.py``).

``PersistenceOrchestrator`` (``persistence/orchestrator.py``) is a thin,
higher-level façade that delegates its message-write and session-end hooks to an
instance of this adapter (built through :meth:`PraisonAIDB._from_stores`) so the
store-write logic lives here in one place instead of being duplicated.
"""

import asyncio
import inspect
import time
import logging
import threading
import weakref
import concurrent.futures
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class PraisonAIDB:
    """
    Universal database adapter for PraisonAI agents.
    
    Automatically selects backends based on URL or explicit configuration.
    Implements the DbAdapter protocol expected by praisonaiagents.Agent.
    
    Example:
        from praisonaiagents import Agent, MemoryConfig
        from praisonai.db import PraisonAIDB

        # Simple usage with PostgreSQL
        db = PraisonAIDB(database_url="postgresql://localhost/mydb")
        agent = Agent(
            name="Assistant",
            memory=MemoryConfig(db=db, session_id="my-session"),
        )
        agent.chat("Hello!")
        
        # With multiple backends
        db = PraisonAIDB(
            database_url="postgresql://localhost/mydb",
            state_url="redis://localhost:6379"
        )
    """
    
    def __init__(
        self,
        database_url: Optional[str] = None,
        state_url: Optional[str] = None,
        knowledge_url: Optional[str] = None,
        *,
        conversation_options: Optional[Dict[str, Any]] = None,
        state_options: Optional[Dict[str, Any]] = None,
        knowledge_options: Optional[Dict[str, Any]] = None,
        database_backend: Optional[str] = None,
        state_backend: Optional[str] = None,
        knowledge_backend: Optional[str] = None,
        **options
    ):
        """
        Initialize PraisonDB adapter.

        Args:
            database_url: URL for conversation storage (postgres, mysql, sqlite)
            state_url: URL for state storage (redis, etc.)
            knowledge_url: URL for knowledge/vector storage (qdrant, etc.)
            conversation_options: Backend-specific kwargs for the conversation store
            state_options: Backend-specific kwargs for the state store
            knowledge_options: Backend-specific kwargs for the knowledge store
            database_backend: Explicit conversation backend name. Wins over URL
                scheme detection — use it to reach a registered backend whose URL
                scheme is not auto-inferable (e.g. a custom driver).
            state_backend: Explicit state backend name (e.g. ``"mongodb"``,
                ``"dynamodb"``, ``"firestore"``, ``"gcs"``, ``"memory"``). Wins
                over URL scheme detection.
            knowledge_backend: Explicit knowledge/vector backend name (e.g.
                ``"chroma"``, ``"pinecone"``, ``"lancedb"``, ``"pgvector"``).
                Wins over URL scheme detection.
            **options: Deprecated. Backend-specific options broadcast to EVERY
                configured store. This corrupts multi-backend setups because one
                backend's kwarg (e.g. Postgres ``ssl_mode``) is also handed to an
                unrelated store (e.g. Redis). Prefer the per-store dicts above.
        """
        self._database_url = database_url
        self._state_url = state_url
        self._knowledge_url = knowledge_url
        self._database_backend = database_backend
        self._state_backend = state_backend
        self._knowledge_backend = knowledge_backend
        # Pop adapter-level options before forwarding the rest to the backend
        # store factories, so they are never passed through as backend kwargs.
        init_retry_cooldown = options.pop("init_retry_cooldown", 30.0)

        # Per-store options keep backend-specific kwargs from colliding across
        # unrelated stores (mirrors persistence.config.PersistenceConfig).
        self._conversation_options: Dict[str, Any] = dict(conversation_options or {})
        self._state_options: Dict[str, Any] = dict(state_options or {})
        self._knowledge_options: Dict[str, Any] = dict(knowledge_options or {})

        if options:
            # Legacy broadcast path: kept for back-compat but warns, because
            # sharing one dict across three factories cross-contaminates backends.
            import warnings
            warnings.warn(
                "PraisonAIDB(**options) applies the same kwargs to every backend, "
                "which corrupts multi-backend setups. Pass per-store dicts instead: "
                "conversation_options=..., state_options=..., knowledge_options=...",
                DeprecationWarning,
                stacklevel=2,
            )
            for key, value in options.items():
                self._conversation_options.setdefault(key, value)
                self._state_options.setdefault(key, value)
                self._knowledge_options.setdefault(key, value)

        # Retained for back-compat with any external references to ._options.
        self._options = options
        
        # Lazy-loaded stores
        self._conversation_store = None
        self._state_store = None
        self._knowledge_store = None
        self._initialized = False
        self._init_lock = threading.Lock()          # guards the sync init path
        # Async callers do NOT cache an asyncio.Lock on the instance: such a lock
        # binds to the loop that created it and raises when awaited from another
        # (e.g. per-session scoped_bridge loops sharing one adapter). Instead the
        # blocking store construction runs off-loop via asyncio.to_thread, where
        # the sync _init_lock already serialises init. Kept as None for backward
        # compatibility with any external references.
        self._ainit_lock: Optional["asyncio.Lock"] = None
        # Remember the last init failure so a soft error (bad config / missing
        # dep / cloud auth failure) is surfaced cleanly instead of being re-tried
        # — and re-raised — on every subsequent callback. The failure is NOT
        # permanent: after a short cool-down a later callback re-attempts
        # construction, so persistence transparently recovers once a transient
        # DB/network outage clears, while a down backend is not hammered on
        # every call in between. Failures are tracked PER STORE (kind ->
        # (exception, monotonic time)) so an outage of one backend (e.g. the
        # knowledge store) does not block hooks that only use a healthy one.
        self._store_init_failures: Dict[str, Tuple[Exception, float]] = {}
        # Seconds to suppress retries after an init failure before re-attempting.
        self._init_retry_cooldown: float = float(init_retry_cooldown)
        # Per-instance fire-and-forget write tracking so a tenant's close()
        # flushes only ITS OWN in-flight writes: a process-global set would make
        # one tenant's close() wait on (and spend its flush budget on) another
        # tenant's stuck writes. A WeakSet lets completed futures be GC'd.
        self._bg_writes: "weakref.WeakSet[concurrent.futures.Future]" = weakref.WeakSet()
        self._bg_writes_lock = threading.Lock()

    @classmethod
    def _from_stores(
        cls,
        conversation_store: Any = None,
        state_store: Any = None,
        knowledge_store: Any = None,
    ) -> "PraisonAIDB":
        """Build an adapter around already-constructed store instances.

        Used by :class:`~praisonai.persistence.orchestrator.PersistenceOrchestrator`
        so it can reuse this adapter's lifecycle-hook + dispatch logic without
        re-parsing URLs or re-building stores. The stores are treated as fully
        initialised, so the lazy URL-based construction path is bypassed.
        """
        self = cls.__new__(cls)
        self._database_url = None
        self._state_url = None
        self._knowledge_url = None
        self._database_backend = None
        self._state_backend = None
        self._knowledge_backend = None
        self._options = {}
        self._conversation_options = {}
        self._state_options = {}
        self._knowledge_options = {}
        self._conversation_store = conversation_store
        self._state_store = state_store
        self._knowledge_store = knowledge_store
        self._initialized = True
        self._init_lock = threading.Lock()
        self._ainit_lock = None
        self._store_init_failures = {}
        self._init_retry_cooldown = 30.0
        self._bg_writes = weakref.WeakSet()
        self._bg_writes_lock = threading.Lock()
        return self

    # kind -> (url attr, backend-override attr, options attr, store attr, factory)
    _STORE_SPECS = {
        "conversation": (
            "_database_url", "_database_backend", "_conversation_options",
            "_conversation_store", "create_conversation_store",
        ),
        "state": (
            "_state_url", "_state_backend", "_state_options",
            "_state_store", "create_state_store",
        ),
        "knowledge": (
            "_knowledge_url", "_knowledge_backend", "_knowledge_options",
            "_knowledge_store", "create_knowledge_store",
        ),
    }
    _STORE_KINDS = ("conversation", "state", "knowledge")

    def _store_configured(self, kind: str) -> bool:
        url_attr, backend_attr, _, _, _ = self._STORE_SPECS[kind]
        return bool(getattr(self, url_attr, None) or getattr(self, backend_attr, None))

    def _store_ready(self, kind: str) -> bool:
        """True when ``kind`` is either not configured or already built."""
        store_attr = self._STORE_SPECS[kind][3]
        return getattr(self, store_attr, None) is not None or not self._store_configured(kind)

    def _build_store(self, kind: str) -> None:
        """Construct ONE backing store if configured and not yet built.

        An explicit *_backend override always wins over URL-scheme detection so
        callers can reach a registered backend whose scheme isn't
        auto-inferable. A backend is also built when only the override is given
        (no URL): URL-less stores (e.g. ``memory``, ``dynamodb``, ``firestore``)
        read their config from ``**options``, so gating solely on the URL would
        make the override unreachable. Caller handles locking.
        """
        if self._store_ready(kind):
            return
        from ..persistence import factory

        url_attr, backend_attr, options_attr, store_attr, factory_name = self._STORE_SPECS[kind]
        url = getattr(self, url_attr, None)
        backend = getattr(self, backend_attr, None) or self._detect_backend(url, kind=kind)
        setattr(
            self,
            store_attr,
            getattr(factory, factory_name)(
                backend,
                url=self._normalize_store_url(url, backend),
                **getattr(self, options_attr),
            ),
        )

    def _build_stores(self):
        """Construct all configured backing stores (blocking I/O). Caller handles locking."""
        for kind in self._STORE_KINDS:
            self._build_store(kind)

    # DBAPI/driver exception class names that indicate a *transient* connection
    # or availability failure (network down, backend unreachable, pool
    # exhausted) rather than a fatal misconfiguration. These drivers (psycopg2,
    # pymysql, redis, etc.) are optional deps, so we match by class name across
    # the MRO instead of importing them here — keeping the optional-dependency
    # boundary intact while still memoizing genuine outages for the cool-down.
    _TRANSIENT_INIT_ERROR_NAMES = frozenset(
        {
            "OperationalError",
            "InterfaceError",
            "ConnectionError",
            "PoolError",
            "PoolTimeout",
            "TimeoutError",
        }
    )

    @classmethod
    def _is_transient_init_error(cls, exc: BaseException) -> bool:
        """Return True if ``exc`` is a transient (retryable) init failure.

        Built-in transient errors are matched by type; driver-specific DBAPI
        errors (e.g. ``psycopg2.OperationalError``) are matched by class name
        across the exception's MRO so optional drivers need not be imported.

        ``PermissionError`` is deliberately excluded: it is an ``OSError``
        subclass but represents a fatal misconfiguration (bad credentials, wrong
        file mode) that must surface immediately on every call rather than being
        suppressed for the whole cooldown window.
        """
        if isinstance(exc, PermissionError):
            return False
        if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
            return True
        for klass in type(exc).__mro__:
            if klass.__name__ in cls._TRANSIENT_INIT_ERROR_NAMES:
                return True
        return False

    def _init_failure_active(self, kinds: Optional[Tuple[str, ...]] = None) -> Optional[Exception]:
        """Return a cached init failure for ``kinds`` still within the cool-down.

        An expired failure allows another construction attempt. The caller
        updates the cache under the initialization lock. ``kinds=None`` checks
        every store.
        """
        failures = self._store_init_failures
        for kind in kinds or self._STORE_KINDS:
            entry = failures.get(kind)
            if entry is None:
                continue
            exc, failed_at = entry
            if time.monotonic() - failed_at < self._init_retry_cooldown:
                return exc
        return None

    def _init_stores(self, *kinds: str):
        """Lazily initialize stores on first use (sync path).

        ``kinds`` names the stores the caller needs (``"conversation"``,
        ``"state"``, ``"knowledge"``); with no arguments every configured store
        is required. Stores are built and their failures cooled down
        independently, so an outage of one backend only fails callers that
        need that backend.
        """
        if self._initialized:
            return
        wanted = kinds or self._STORE_KINDS
        cached = self._init_failure_active(wanted)
        if cached is not None:
            raise cached
        if all(self._store_ready(kind) for kind in wanted):
            return

        with self._init_lock:
            if self._initialized:  # Double-check inside lock
                return
            cached = self._init_failure_active(wanted)
            if cached is not None:
                raise cached
            first_error: Optional[Exception] = None
            for kind in wanted:
                try:
                    self._build_store(kind)
                    self._store_init_failures.pop(kind, None)
                except Exception as e:
                    # Only *transient* backend/network errors are memoized
                    # (per store) for a bounded cool-down window so a down
                    # backend is not hammered on every callback, while
                    # recovery is still possible (see _init_failure_active).
                    # This includes driver-specific DBAPI errors such as
                    # psycopg2.OperationalError (see _is_transient_init_error).
                    #
                    # Fatal misconfiguration (permission/typo/programming
                    # errors) is NOT memoized so it surfaces immediately on the
                    # next call. KeyboardInterrupt/SystemExit and other
                    # BaseExceptions (e.g. CancelledError surfacing through
                    # to_thread) bypass this handler and never poison the cache.
                    if self._is_transient_init_error(e):
                        self._store_init_failures[kind] = (e, time.monotonic())
                    if first_error is None:
                        first_error = e
            if all(self._store_ready(kind) for kind in self._STORE_KINDS):
                self._initialized = True
            if first_error is not None:
                raise first_error

    async def _ainit_stores(self, *kinds: str):
        """Lazily initialize stores on first use (async path).

        Never holds a threading.Lock on the event-loop thread. The blocking
        store construction is delegated to the same locked sync initializer
        (``_init_stores``) via :func:`asyncio.to_thread`, so the sync and async
        paths share a single ``_init_lock`` and can never construct stores
        concurrently on the same adapter instance.
        """
        if self._initialized:
            return
        wanted = kinds or self._STORE_KINDS
        cached = self._init_failure_active(wanted)
        if cached is not None:
            raise cached
        if all(self._store_ready(kind) for kind in wanted):
            return

        # Do not cache an asyncio.Lock on the instance: a lock created on one
        # loop raises RuntimeError when awaited from another (e.g. per-session
        # scoped_bridge loops sharing one PraisonAIDB). Blocking store
        # construction is already serialised on the sync _init_lock inside
        # _init_stores, which runs off the loop via asyncio.to_thread, so async
        # callers on any loop can never construct stores concurrently.
        await asyncio.to_thread(self._init_stores, *kinds)

    # Per-kind URL scheme -> registered backend name. These map the schemes a
    # user naturally writes for a state/knowledge URL onto the names the
    # persistence registry actually registers, so PraisonAIDB(state_url=...) /
    # PraisonAIDB(knowledge_url=...) can reach backends beyond the handful the
    # generic http(s) sniffing covered. An explicit *_backend override still
    # wins over this table (see _build_store).
    #
    # Only schemes whose backend factory can actually construct a working store
    # from the URL alone are listed. Backends that need out-of-band config the
    # URL cannot carry — GCS (``bucket_name``), Cosmos DB (``connection_string``
    # + database/collection) — are intentionally omitted: they raise a helpful
    # error pointing the caller at the explicit ``state_backend=``/
    # ``knowledge_backend=`` override (plus options) instead of failing with an
    # opaque TypeError/ValueError deep inside the driver.
    _STATE_URL_SCHEMES = {
        "redis": "redis",
        "rediss": "redis",
        "valkey": "valkey",
        "dynamodb": "dynamodb",
        "firestore": "firestore",
        "mongodb": "mongodb",
        "mongodb+srv": "mongodb",
        "upstash": "upstash",
        "memory": "memory",
    }
    _KNOWLEDGE_URL_SCHEMES = {
        "chroma": "chroma",
        "chromadb": "chroma",
        "qdrant": "qdrant",
        "weaviate": "weaviate",
        "lancedb": "lancedb",
        "milvus": "milvus",
        "pgvector": "pgvector",
        "surrealdb": "surrealdb_vector",
        "redis": "redis",
        "valkey": "valkey",
    }
    # A handful of backends consume the connection URL directly (their factory
    # forwards ``url=`` to a driver), so the friendly scheme a user writes must be
    # rewritten to the driver's expected scheme before the URL is forwarded.
    # pgvector runs over PostgreSQL: ``pgvector://host/db`` -> ``postgresql://…``
    # so psycopg2's connection pool accepts it. Backends that ignore ``url`` (the
    # SDK factory pops it) are unaffected.
    _URL_SCHEME_REWRITE = {
        "pgvector": "postgresql",
    }

    def _normalize_store_url(self, url: Optional[str], backend: str) -> Optional[str]:
        """Rewrite a friendly scheme to the driver scheme the backend expects.

        Only applies when the backend's factory forwards ``url=`` to a driver
        that would reject the friendly scheme (see ``_URL_SCHEME_REWRITE``);
        every other URL is returned unchanged.
        """
        if not url or "://" not in url:
            return url
        scheme, rest = url.split("://", 1)
        target = self._URL_SCHEME_REWRITE.get(scheme.lower())
        if target is not None:
            return f"{target}://{rest}"
        return url

    def _detect_backend(self, url: str, *, kind: Optional[str] = None) -> str:
        """Detect backend type from URL, optionally scoped to a store ``kind``.

        ``kind`` is one of ``"conversation"``, ``"state"`` or ``"knowledge"``.
        When given a state/knowledge URL, kind-specific schemes (e.g.
        ``mongodb://`` for state, ``chroma://`` for knowledge) are matched so the
        URL resolves to a backend that store kind actually registers. ``kind``
        defaults to ``None`` (conversation-style detection) for backward compat.

        Supports cloud-native serverless providers:
        - Neon (*.neon.tech) -> postgres
        - CockroachDB (*.cockroachlabs.cloud) -> postgres
        - Xata (*.xata.sh) -> postgres
        - Supabase direct Postgres (*.supabase.com port 5432/6543) -> postgres
        - Supabase REST (*.supabase.co via HTTPS) -> supabase
        - Turso/libSQL (libsql://) -> turso
        """
        url_lower = url.lower()
        scheme = url_lower.split("://", 1)[0] if "://" in url_lower else ""

        # Kind-specific schemes take priority so e.g. state_url="mongodb://…"
        # resolves to a state backend rather than falling through the generic
        # http(s) path or raising.
        if kind == "state" and scheme in self._STATE_URL_SCHEMES:
            return self._STATE_URL_SCHEMES[scheme]
        if kind == "knowledge" and scheme in self._KNOWLEDGE_URL_SCHEMES:
            return self._KNOWLEDGE_URL_SCHEMES[scheme]

        # Turso/libSQL — unique scheme
        if url_lower.startswith("libsql://"):
            return "turso"
        
        # PostgreSQL-compatible (including cloud providers)
        if url_lower.startswith("postgresql://") or url_lower.startswith("postgres://"):
            return "postgres"
        elif url_lower.startswith("mysql://"):
            return "mysql"
        elif url_lower.startswith("sqlite://") or url_lower.endswith(".db"):
            return "sqlite"
        elif url_lower.startswith("redis://"):
            return "redis"
        elif url_lower.startswith("http://") or url_lower.startswith("https://"):
            # Supabase REST API
            if ".supabase.co" in url_lower or ".supabase.com" in url_lower:
                return "supabase"
            # Could be Qdrant, Weaviate, etc.
            if "qdrant" in url_lower or ":6333" in url_lower:
                return "qdrant"
            elif "weaviate" in url_lower:
                return "weaviate"
            # Unable to infer - must fail loudly
            raise ValueError(
                f"Unable to infer DB backend from URL {url!r}; "
                "use a recognised scheme (sqlite://, postgres://, redis://, etc.)"
                + (
                    "; or pass an explicit "
                    f"{kind}_backend= to select a registered {kind} backend"
                    if kind in ("state", "knowledge")
                    else ""
                )
            )
        
        # Unknown scheme - fail loudly
        raise ValueError(
            f"Unable to infer DB backend from URL {url!r}; "
            "supported schemes: postgres://, mysql://, sqlite://, redis://, libsql://, http(s)://"
            + (
                "; or pass an explicit "
                f"{kind}_backend= to select a registered {kind} backend"
                if kind in ("state", "knowledge")
                else ""
            )
        )
    
    def on_agent_start(
        self,
        agent_name: str,
        session_id: str,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List:
        """Called when agent starts - returns previous messages for resume."""
        self._init_stores("conversation")

        if not self._conversation_store:
            return []
        
        from ..persistence.conversation.base import ConversationSession
        from ..persistence.conversation._ops import resume_or_create_session
        
        store = self._conversation_store
        existing = self._call_store(
            store, "get_session", "async_get_session", session_id
        )
        messages = resume_or_create_session(
            store,
            existing,
            session_id,
            build_session=lambda: ConversationSession(
                session_id=session_id,
                user_id=user_id or "default",
                agent_id=agent_name,
                name=f"Session {session_id}",
                metadata=metadata or {},
            ),
            create_session=lambda s: self._call_store(
                store, "create_session", "async_create_session", s
            ),
            get_messages=lambda: self._call_store(
                store, "get_messages", "async_get_messages", session_id
            ),
        )
        
        if messages is None:
            return []
        
        # Convert to DbMessage format. Carry the structured tool fields so a
        # resumed tool-using session rebuilds the same transcript the model saw
        # before (Issue #5075 — parity with the JSON store fix in #3089).
        from praisonaiagents.db.protocol import DbMessage
        return [
            DbMessage(
                role=msg.role,
                content=msg.content,
                metadata=msg.metadata or {},
                timestamp=msg.created_at or time.time(),
                id=msg.id,
                tool_calls=getattr(msg, "tool_calls", None),
                tool_call_id=getattr(msg, "tool_call_id", None),
            )
            for msg in messages
        ]
    
    def on_user_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when user sends a message."""
        self._init_stores("conversation")
        if not self._conversation_store:
            return
        
        from ..persistence.conversation.base import ConversationMessage
        import uuid
        
        msg = ConversationMessage(
            id=f"msg-{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            role="user",
            content=content,
            metadata=metadata or {},
            created_at=time.time()
        )
        self._call_store(
            self._conversation_store,
            "add_message",
            "async_add_message",
            session_id,
            msg,
        )
    
    def on_agent_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when agent produces a response."""
        self._init_stores("conversation")
        if not self._conversation_store:
            return
        
        from ..persistence.conversation.base import ConversationMessage
        import uuid
        
        msg = ConversationMessage(
            id=f"msg-{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            role="assistant",
            content=content,
            metadata=metadata or {},
            created_at=time.time()
        )
        self._call_store(
            self._conversation_store,
            "add_message",
            "async_add_message",
            session_id,
            msg,
        )
    
    def on_assistant_message(
        self,
        session_id: str,
        content: str,
        tool_calls: Optional[List[Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist an assistant turn that requested tools (Issue #5075).

        Keeps the structured ``tool_calls`` and their IDs for session replay.
        Credential values are redacted in the stored arguments. Falls back to a plain assistant
        message when no tool calls are present.
        """
        self._init_stores("conversation")
        if not self._conversation_store:
            return

        from ..persistence.conversation.base import ConversationMessage
        import uuid

        msg = ConversationMessage(
            id=f"msg-{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            role="assistant",
            content=content,
            tool_calls=self._redact_tool_calls(tool_calls),
            metadata=self._redact_tool_value(metadata or {}),
            created_at=time.time(),
        )
        self._call_store(
            self._conversation_store,
            "add_message",
            "async_add_message",
            session_id,
            msg,
        )

    def on_tool_message(
        self,
        session_id: str,
        content: str,
        tool_call_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Persist a tool result turn linked to its call id (Issue #5075).

        Keeps the ``role="tool"`` result and its ``tool_call_id`` so the
        resumed message list interleaves results in order, matching the JSON
        store behaviour from #3089.
        """
        self._init_stores("conversation")
        if not self._conversation_store:
            return

        from ..persistence.conversation.base import ConversationMessage
        import uuid

        msg = ConversationMessage(
            id=f"tool-{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            role="tool",
            content=self._redact_tool_value(content),
            tool_call_id=tool_call_id,
            metadata=self._redact_tool_value(metadata or {}),
            created_at=time.time(),
        )
        self._call_store(
            self._conversation_store,
            "add_message",
            "async_add_message",
            session_id,
            msg,
        )

    @staticmethod
    def _redact_tool_value(value: Any) -> Any:
        import json

        from praisonaiagents.secrets import redact_outbound

        from ..security.audit import _DEFAULT_SENSITIVE_KEYS, _REDACTED, _default_redactor

        # ``tokens`` is often data here (words of a text, usage by kind), which a resumed
        # conversation needs. Known key formats in it are still removed by redact_outbound.
        sensitive = _DEFAULT_SENSITIVE_KEYS - {"tokens"}
        if not isinstance(value, str):
            return _default_redactor(value, sensitive, redact_text=redact_outbound)
        if value.lstrip().startswith(("{", "[")):
            try:
                decoded = json.loads(value)
            except RecursionError:
                return _REDACTED
            except ValueError:
                # The streaming path can pass str(dict) instead of JSON.
                from ast import literal_eval

                if len(value) > 65536:
                    return redact_outbound(value)
                try:
                    decoded = literal_eval(value.strip())
                except RecursionError:
                    return _REDACTED
                except (SyntaxError, ValueError):
                    return redact_outbound(value)
                render = str
            else:
                render = json.dumps
            redacted = _default_redactor(decoded, sensitive, redact_text=redact_outbound)
            return render(redacted) if redacted != decoded else value
        return redact_outbound(value)

    @classmethod
    def _redact_tool_calls(cls, tool_calls: Optional[List[Any]]) -> Optional[List[Any]]:
        if not tool_calls:
            return tool_calls
        calls = []
        for call in tool_calls:
            function = call.get("function") if isinstance(call, dict) else None
            if isinstance(function, dict) and "arguments" in function:
                function = {**function, "arguments": cls._redact_tool_value(function["arguments"])}
                call = {**call, "function": function}
            calls.append(call)
        return calls

    @classmethod
    def _serialize_tool_call(cls, tool_name: str, args: Any, result: Any) -> str:
        """Preserve the legacy payload format while redacting stored tool data."""
        import json

        result = cls._redact_tool_value(result)
        if not isinstance(result, str):
            result = cls._redact_tool_value(str(result))
        return json.dumps({
            "tool": tool_name,
            "args": cls._redact_tool_value(args),
            "result": result,
        }, default=str)

    def on_tool_call(
        self,
        session_id: str,
        tool_name: str,
        args: Dict[str, Any],
        result: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when a tool is executed."""
        self._init_stores("conversation")
        if not self._conversation_store:
            return
        
        from ..persistence.conversation.base import ConversationMessage
        import uuid
        
        tool_content = self._serialize_tool_call(tool_name, args, result)
        
        msg = ConversationMessage(
            id=f"tool-{uuid.uuid4().hex[:12]}",
            session_id=session_id,
            role="tool",
            content=tool_content,
            metadata={"tool_name": tool_name, **self._redact_tool_value(metadata or {})},
            created_at=time.time()
        )
        self._call_store(
            self._conversation_store,
            "add_message",
            "async_add_message",
            session_id,
            msg,
        )
    
    def on_agent_end(
        self,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when agent session ends."""
        self._init_stores("conversation")
        if not self._conversation_store:
            return

        store = self._conversation_store

        # Read-modify-write the session's ``ended_at`` as one coroutine so the
        # ``get_session`` read never has to cross the loop boundary (which raises
        # from inside a running loop and would silently drop the update). See
        # #4945 — same failure mode as the state-store completion hooks.
        async def _do():
            session = await self._dispatch_async(
                store, "get_session", "async_get_session", session_id
            )
            if not session:
                return None
            session.metadata = {**(session.metadata or {}), "ended_at": time.time()}
            await self._dispatch_async(
                store, "update_session", "async_update_session", session
            )
            return session

        from .._async_bridge import DispatchKind, dispatch_maybe_awaitable

        dispatch_maybe_awaitable(
            _do(),
            kind=DispatchKind.WRITE,
            tracker=self._bg_writes,
            tracker_lock=self._bg_writes_lock,
            op_name="on_agent_end",
        )
    
    def on_run_start(
        self,
        session_id: str,
        run_id: str,
        input_content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when a new run (turn) starts."""
        self._init_stores("state")
        # Store run start in state if available (even without conversation store)
        if self._state_store:
            run_key = f"run:{session_id}:{run_id}"
            self._call_store(self._state_store, "set", "async_set", run_key, {
                "run_id": run_id,
                "session_id": session_id,
                "started_at": time.time(),
                "input_content": input_content,
                "status": "running",
                "metadata": metadata or {}
            })
    
    def on_run_end(
        self,
        session_id: str,
        run_id: str,
        output_content: Optional[str] = None,
        status: str = "completed",
        metrics: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when a run (turn) ends."""
        self._init_stores("state")
        if self._state_store:
            run_key = f"run:{session_id}:{run_id}"
            self._merge_and_set(self._state_store, run_key, {
                "ended_at": time.time(),
                "output_content": output_content,
                "status": status,
                "metrics": metrics or {},
                "metadata": metadata or {},
            })
    
    def get_runs(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> List:
        """Return persisted runs for a session, newest first."""
        self._init_stores("state")
        if not self._state_store:
            logger.warning("get_runs() called but no state_url configured; returning []")
            return []

        prefix = f"run:{session_id}:"
        # State stores expose scan_prefix() per the protocol; fall back to keys() for legacy.
        if hasattr(self._state_store, "scan_prefix"):
            keys = self._state_store.scan_prefix(prefix)
        else:
            keys = [k for k in self._state_store.keys() if k.startswith(prefix)]
        
        runs = []
        for k in keys:
            try:
                run_data = self._state_store.get(k)
            except Exception as exc:
                logger.warning("Failed to load run key '%s': %s", k, exc)
                continue
            if isinstance(run_data, dict):
                runs.append(run_data)
        
        runs.sort(key=lambda r: r.get("started_at", 0), reverse=True)
        if limit is not None:
            return runs[: max(limit, 0)]
        return runs
    
    @staticmethod
    def _session_to_dict(session: Any, messages: Any) -> Dict[str, Any]:
        """Serialise a conversation session + its messages to a plain dict."""
        return {
            "session_id": session.session_id,
            "user_id": session.user_id,
            "agent_id": session.agent_id,
            "name": session.name,
            "metadata": session.metadata,
            "created_at": session.created_at,
            "messages": [
                {
                    "id": msg.id,
                    "role": msg.role,
                    "content": msg.content,
                    "metadata": msg.metadata,
                    "created_at": msg.created_at,
                    **{
                        field: value
                        for field in ("tool_calls", "tool_call_id")
                        if (value := getattr(msg, field, None)) is not None
                    },
                }
                for msg in (messages or [])
            ]
        }

    def _build_import(self, data: Dict[str, Any]):
        """Build the session + messages to import; returns (session_id, session, messages)."""
        from ..persistence.conversation.base import ConversationSession, ConversationMessage
        import uuid

        session_id = data.get("session_id") or f"imported-{uuid.uuid4().hex[:8]}"
        session = ConversationSession(
            session_id=session_id,
            user_id=data.get("user_id", "default"),
            agent_id=data.get("agent_id", "imported"),
            name=data.get("name", f"Imported Session {session_id}"),
            metadata=data.get("metadata", {})
        )
        messages = [
            ConversationMessage(
                id=f"msg-{uuid.uuid4().hex[:12]}",  # Always generate new ID
                session_id=session_id,
                role=msg_data.get("role", "user"),
                content=msg_data.get("content", ""),
                tool_calls=self._redact_tool_calls(msg_data.get("tool_calls")),
                tool_call_id=msg_data.get("tool_call_id"),
                metadata=msg_data.get("metadata", {}),
                created_at=msg_data.get("created_at", time.time())
            )
            for msg_data in data.get("messages", [])
        ]
        return session_id, session, messages

    def export_session(
        self,
        session_id: str,
    ) -> Dict[str, Any]:
        """Export a session as a dictionary.

        Routes through :meth:`_call_store` so it works on async conversation
        stores (``mode="async"``) from a sync caller instead of leaking
        un-awaited coroutines.
        """
        self._init_stores("conversation")
        store = self._conversation_store
        if not store:
            return {}

        session = self._call_store(store, "get_session", "async_get_session", session_id)
        if not session:
            return {}

        messages = self._call_store(store, "get_messages", "async_get_messages", session_id)
        return self._session_to_dict(session, messages)

    async def aexport_session(
        self,
        session_id: str,
    ) -> Dict[str, Any]:
        """Async: export a session as a dictionary."""
        await self._ainit_stores("conversation")
        store = self._conversation_store
        if not store:
            return {}

        session = await self._dispatch_async(
            store, "get_session", "async_get_session", session_id
        )
        if not session:
            return {}

        messages = await self._dispatch_async(
            store, "get_messages", "async_get_messages", session_id
        )
        return self._session_to_dict(session, messages)

    def import_session(
        self,
        data: Dict[str, Any],
    ) -> str:
        """Import a session from a dictionary."""
        self._init_stores("conversation")
        store = self._conversation_store
        if not store:
            raise ValueError("No conversation store configured")

        session_id, session, messages = self._build_import(data)
        self._call_store(store, "create_session", "async_create_session", session)
        for msg in messages:
            self._call_store(store, "add_message", "async_add_message", session_id, msg)
        return session_id

    async def aimport_session(
        self,
        data: Dict[str, Any],
    ) -> str:
        """Async: import a session from a dictionary."""
        await self._ainit_stores("conversation")
        store = self._conversation_store
        if not store:
            raise ValueError("No conversation store configured")

        session_id, session, messages = self._build_import(data)
        await self._dispatch_async(store, "create_session", "async_create_session", session)
        for msg in messages:
            await self._dispatch_async(store, "add_message", "async_add_message", session_id, msg)
        return session_id
    
    # --- Tracing/Observability ---
    
    def on_trace_start(
        self,
        trace_id: str,
        session_id: Optional[str] = None,
        run_id: Optional[str] = None,
        agent_name: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when a new trace starts."""
        self._init_stores("state")
        if self._state_store:
            trace_key = f"trace:{trace_id}"
            self._call_store(self._state_store, "set", "async_set", trace_key, {
                "trace_id": trace_id,
                "session_id": session_id,
                "run_id": run_id,
                "agent_name": agent_name,
                "user_id": user_id,
                "started_at": time.time(),
                "status": "running",
                "spans": [],
                "metadata": metadata or {}
            })
    
    def on_trace_end(
        self,
        trace_id: str,
        status: str = "ok",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when a trace ends."""
        self._init_stores("state")
        if self._state_store:
            trace_key = f"trace:{trace_id}"
            self._merge_and_set(self._state_store, trace_key, {
                "ended_at": time.time(),
                "status": status,
                "metadata": metadata or {},
            })
    
    def on_span_start(
        self,
        span_id: str,
        trace_id: str,
        name: str,
        parent_span_id: Optional[str] = None,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when a new span starts."""
        self._init_stores("state")
        if self._state_store:
            span_key = f"span:{span_id}"
            self._call_store(self._state_store, "set", "async_set", span_key, {
                "span_id": span_id,
                "trace_id": trace_id,
                "name": name,
                "parent_span_id": parent_span_id,
                "started_at": time.time(),
                "status": "running",
                "attributes": attributes or {},
                "events": []
            })
    
    def on_span_end(
        self,
        span_id: str,
        status: str = "ok",
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Called when a span ends."""
        self._init_stores("state")
        if self._state_store:
            span_key = f"span:{span_id}"
            self._merge_and_set(self._state_store, span_key, {
                "ended_at": time.time(),
                "status": status,
                "attributes": attributes or {},
            }, merge_keys=("attributes",))
    
    def get_traces(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List:
        """Return persisted traces, optionally filtered by session/user."""
        self._init_stores("state")
        if not self._state_store:
            logger.warning("get_traces() called but no state_url configured; returning []")
            return []

        prefix = "trace:"
        if hasattr(self._state_store, "scan_prefix"):
            keys = self._state_store.scan_prefix(prefix)
        else:
            keys = [k for k in self._state_store.keys() if k.startswith(prefix)]
        
        traces = []
        for k in keys:
            try:
                trace_data = self._state_store.get(k)
            except Exception as exc:
                logger.warning("Failed to load trace key '%s': %s", k, exc)
                continue
            if isinstance(trace_data, dict):
                traces.append(trace_data)
        
        if session_id is not None:
            traces = [t for t in traces if t.get("session_id") == session_id]
        if user_id is not None:
            traces = [t for t in traces if t.get("user_id") == user_id]
        traces.sort(key=lambda t: t.get("started_at", 0), reverse=True)
        if limit is not None:
            return traces[: max(limit, 0)]
        return traces
    
    # ========================================================================
    # Async Surface for async-safe agents
    # ========================================================================

    @staticmethod
    def _store_callable(store, sync_name, async_name):
        """Select a real async method when declared, else the sync surface.

        ``Mock`` and some dynamic proxies fabricate arbitrary attributes from
        ``getattr``. Static inspection prevents a fabricated ``async_*`` method
        from shadowing the store's actual sync protocol method.
        """
        try:
            inspect.getattr_static(store, async_name)
        except AttributeError:
            async_fn = None
        else:
            async_fn = getattr(store, async_name, None)
        return async_fn or getattr(store, sync_name, None)

    #: Store ops whose result the caller *reads back* before writing again.
    #: These MUST return their real value — fire-and-forget would silently drop
    #: the read: a resumed session would look empty (``get_session`` /
    #: ``get_messages`` / ``list_sessions``), and the run/trace/span completion
    #: hooks — which read-modify-write state via ``get`` then ``set`` — would
    #: merge into an empty ``{}`` and overwrite the persisted record, losing
    #: identifiers, start timestamps, input, spans, and events. Everything else
    #: is a write, which is uuid-keyed and idempotent and safe to defer.
    _READ_OPS = frozenset({"get", "get_session", "get_messages", "list_sessions"})

    def _merge_and_set(self, store, key, patch, merge_keys=("metadata",)):
        """Atomic read-modify-write of a state-store record from a sync hook.

        The completion hooks (``on_run_end``/``on_agent_end``/``on_trace_end``/
        ``on_span_end``) previously did ``get`` then ``set`` through two separate
        :meth:`_call_store` calls. Inside a running event loop the ``get`` half
        hits ``_READ_OPS`` and raises (``run_sync_or_offload`` refuses to block a
        loop), the exception is swallowed by the core caller, and the ``set``
        never runs — the record stays ``status="running"`` forever. See #4945.

        Running the whole get+merge+set as ONE coroutine keeps the read off the
        loop boundary, so the write half always executes. The merge is uuid-keyed
        and idempotent, so deferring it as a tracked fire-and-forget write inside
        a loop is safe by construction — identical to every other completion
        write in :meth:`_call_store`.
        """

        async def _do():
            current = await self._dispatch_async(store, "get", "async_get", key) or {}
            merged = dict(current)
            for mk in merge_keys:
                if mk in patch:
                    merged[mk] = {**(current.get(mk) or {}), **(patch[mk] or {})}
            for pk, pv in patch.items():
                if pk in merge_keys:
                    continue
                merged[pk] = pv
            await self._dispatch_async(store, "set", "async_set", key, merged)
            return merged

        from .._async_bridge import DispatchKind, dispatch_maybe_awaitable

        return dispatch_maybe_awaitable(
            _do(),
            kind=DispatchKind.WRITE,
            tracker=self._bg_writes,
            tracker_lock=self._bg_writes_lock,
            op_name=f"merge_and_set:{key}",
        )

    def _call_store(self, store, sync_name, async_name, *args, **kwargs):
        """Call a store from a sync hook without ever blocking or losing data.

        A sync hook can be reached from a plain sync caller *or* from inside a
        running event loop (several async chat paths still route through the
        sync ``_persist_message``). When the resolved store method returns a
        coroutine we must handle both:

        - No running loop: block on the shared bridge via ``run_sync``.
        - Running loop:

          * **Writes** (default): submitting-then-blocking would park the loop
            (the pathology ``run_sync_or_offload`` forbids), so we submit to the
            shared bridge as tracked fire-and-forget. Store writes are uuid-keyed
            and idempotent per message, so completing them slightly later is safe
            by construction and strictly better than losing them.
          * **Reads** (``get``/``get_session``/``get_messages``/…): the caller
            consumes the return value — either directly (session/message loads)
            or as the base of a read-modify-write (the run/trace/span completion
            hooks ``get`` then ``set``). Fire-and-forget would silently drop the
            read: a resumed session would look empty, and a completion hook would
            merge into ``{}`` and overwrite the persisted record. We route these
            through ``run_sync_or_offload``, which returns the value on a sync
            path and, inside a running loop, fails loudly (steering callers to
            the ``aon_*`` hooks) instead of corrupting state with a silent
            ``None``.
        """
        fn = PraisonAIDB._store_callable(store, sync_name, async_name)
        if fn is None:
            return None

        from .._async_bridge import DispatchKind, dispatch_maybe_awaitable

        kind = (
            DispatchKind.READ
            if sync_name in PraisonAIDB._READ_OPS
            else DispatchKind.WRITE
        )
        return dispatch_maybe_awaitable(
            fn(*args, **kwargs),
            kind=kind,
            tracker=self._bg_writes,
            tracker_lock=self._bg_writes_lock,
            op_name=sync_name,
        )

    def flush_pending_writes(self, timeout: Optional[float] = 5.0) -> None:
        """Give this adapter's in-flight fire-and-forget writes a chance to complete.

        Called from :meth:`close`/:meth:`aclose` so a shutting-down worker does
        not exit mid-write. Tracking is per-instance, so one tenant's close()
        waits only on ITS OWN writes and never spends its flush budget on
        another tenant's stuck future. Best-effort: never raises on a
        slow/failed write.
        """
        with self._bg_writes_lock:
            pending = [f for f in self._bg_writes if not f.done()]
        if not pending:
            return
        try:
            concurrent.futures.wait(pending, timeout=timeout)
        except Exception:  # pragma: no cover - defensive
            logger.debug("flush_pending_writes wait interrupted", exc_info=True)

    @staticmethod
    async def _dispatch_async(store, sync_name, async_name, *args, **kwargs):
        """Dispatch a store call in an async-safe way.

        Prefers a dedicated async method (``async_name``). Falls back to the
        sync method (``sync_name``): if it is actually a coroutine function it
        is awaited directly, otherwise it is off-loaded to a thread so the event
        loop is never blocked. Returns ``None`` when neither method exists.
        """
        fn = PraisonAIDB._store_callable(store, sync_name, async_name)
        if fn is None:
            return None
        if inspect.iscoroutinefunction(fn):
            return await fn(*args, **kwargs)
        return await asyncio.to_thread(fn, *args, **kwargs)

    async def _ainit_agent_lifecycle_stores(self) -> None:
        """Keep conversation hooks usable during transient state startup failures."""
        await self._ainit_stores("conversation")
        try:
            await self._ainit_stores("state")
        except Exception as exc:
            if self._conversation_store is None or not self._is_transient_init_error(exc):
                raise
            logger.warning("State store temporarily unavailable during agent lifecycle (%s)", type(exc).__name__)

    async def aon_agent_start(
        self,
        agent_name: str,
        session_id: str,
        user_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List:
        """Async version of on_agent_start - returns previous messages for resume.

        Signature matches ``AsyncDbAdapter.on_agent_start`` so the async surface
        stays protocol-aligned and ``user_id`` is persisted rather than dropped.
        """
        await self._ainit_agent_lifecycle_stores()

        messages: List = []

        if self._conversation_store:
            from ..persistence.conversation.base import ConversationSession
            from ..persistence.conversation._ops import aresume_or_create_session

            store = self._conversation_store
            session = await self._dispatch_async(
                store, "get_session", "async_get_session", session_id
            )

            raw = await aresume_or_create_session(
                store,
                session,
                session_id,
                build_session=lambda: ConversationSession(
                    session_id=session_id,
                    user_id=user_id or "default",
                    agent_id=agent_name,
                    name=f"Session {session_id}",
                    metadata=metadata or {},
                ),
                create_session=lambda s: self._dispatch_async(
                    store, "create_session", "async_create_session", s
                ),
                get_messages=lambda: self._dispatch_async(
                    store, "get_messages", "async_get_messages", session_id
                ),
            )

            if raw is not None:
                from praisonaiagents.db.protocol import DbMessage

                messages = [
                    DbMessage(
                        role=m.role,
                        content=m.content,
                        metadata=m.metadata or {},
                        timestamp=m.created_at or time.time(),
                        id=m.id,
                        tool_calls=getattr(m, "tool_calls", None),
                        tool_call_id=getattr(m, "tool_call_id", None),
                    )
                    for m in (raw or [])
                ]

        if self._state_store:
            # Keyed by session only (not agent_name) so aon_agent_end — whose
            # protocol signature carries just session_id — updates the SAME
            # lifecycle record instead of leaving this one stuck at "started".
            await self._dispatch_async(
                self._state_store,
                "set",
                "async_set",
                f"agent:{session_id}",
                {
                    "agent_name": agent_name,
                    "status": "started",
                    "metadata": metadata or {},
                },
            )

        return messages

    async def aon_user_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Async version of on_user_message."""
        await self._ainit_stores("conversation")

        if self._conversation_store:
            from ..persistence.conversation.base import ConversationMessage
            import uuid
            msg = ConversationMessage(
                id=f"msg-{uuid.uuid4().hex[:12]}",
                session_id=session_id,
                role="user",
                content=content,
                metadata=metadata or {},
                created_at=time.time(),
            )

            await self._dispatch_async(
                self._conversation_store,
                "add_message",
                "async_add_message",
                session_id,
                msg,
            )

    async def aon_agent_message(
        self,
        session_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Async version of on_agent_message."""
        await self._ainit_stores("conversation")

        if self._conversation_store:
            from ..persistence.conversation.base import ConversationMessage
            import uuid
            msg = ConversationMessage(
                id=f"msg-{uuid.uuid4().hex[:12]}",
                session_id=session_id,
                role="assistant",
                content=content,
                metadata=metadata or {},
                created_at=time.time(),
            )

            await self._dispatch_async(
                self._conversation_store,
                "add_message",
                "async_add_message",
                session_id,
                msg,
            )

    async def aon_tool_call(
        self,
        session_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        result: Any = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """Async version of on_tool_call."""
        await self._ainit_stores("conversation")

        if self._conversation_store:
            if hasattr(self._conversation_store, "async_add_tool_call") or hasattr(
                self._conversation_store, "add_tool_call"
            ):
                await self._dispatch_async(
                    self._conversation_store,
                    "add_tool_call",
                    "async_add_tool_call",
                    session_id,
                    tool_name,
                    self._redact_tool_value(arguments),
                    self._redact_tool_value(result),
                    self._redact_tool_value(metadata),
                )
            else:
                # Fall back to persisting the tool call as a message so the
                # async path matches the sync on_tool_call behaviour.
                from ..persistence.conversation.base import ConversationMessage
                import uuid

                tool_content = self._serialize_tool_call(tool_name, arguments, result)
                msg = ConversationMessage(
                    id=f"tool-{uuid.uuid4().hex[:12]}",
                    session_id=session_id,
                    role="tool",
                    content=tool_content,
                    metadata={"tool_name": tool_name, **self._redact_tool_value(metadata or {})},
                    created_at=time.time(),
                )
                await self._dispatch_async(
                    self._conversation_store,
                    "add_message",
                    "async_add_message",
                    session_id,
                    msg,
                )

    async def aon_agent_end(
        self,
        session_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Async version of on_agent_end.

        Signature matches ``AsyncDbAdapter.on_agent_end``.
        """
        await self._ainit_agent_lifecycle_stores()

        if self._conversation_store:
            session = await self._dispatch_async(
                self._conversation_store,
                "get_session",
                "async_get_session",
                session_id,
            )
            if session:
                session.metadata = {**(session.metadata or {}), "ended_at": time.time()}
                await self._dispatch_async(
                    self._conversation_store,
                    "update_session",
                    "async_update_session",
                    session,
                )

        if self._state_store:
            # Update the record aon_agent_start wrote under the same key so the
            # completion transition preserves agent_name/started_at context
            # instead of overwriting it with a disconnected "ended" record.
            agent_key = f"agent:{session_id}"
            agent_data = await self._dispatch_async(
                self._state_store, "get", "async_get", agent_key
            ) or {}
            agent_data.update({
                "status": "ended",
                "ended_at": time.time(),
                "metadata": {**agent_data.get("metadata", {}), **(metadata or {})},
            })
            await self._dispatch_async(
                self._state_store, "set", "async_set", agent_key, agent_data
            )

    async def aon_run_start(
        self,
        session_id: str,
        run_id: str,
        input_content: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Async version of on_run_start - persists run/turn tracking."""
        await self._ainit_stores("state")

        if self._state_store:
            run_key = f"run:{session_id}:{run_id}"
            await self._dispatch_async(
                self._state_store,
                "set",
                "async_set",
                run_key,
                {
                    "run_id": run_id,
                    "session_id": session_id,
                    "started_at": time.time(),
                    "input_content": input_content,
                    "status": "running",
                    "metadata": metadata or {},
                },
            )

    async def aon_run_end(
        self,
        session_id: str,
        run_id: str,
        output_content: Optional[str] = None,
        status: str = "completed",
        metrics: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Async version of on_run_end - persists run/turn tracking."""
        await self._ainit_stores("state")

        if self._state_store:
            run_key = f"run:{session_id}:{run_id}"
            run_data = await self._dispatch_async(
                self._state_store, "get", "async_get", run_key
            ) or {}
            run_data.update({
                "ended_at": time.time(),
                "output_content": output_content,
                "status": status,
                "metrics": metrics or {},
                "metadata": {**run_data.get("metadata", {}), **(metadata or {})},
            })
            await self._dispatch_async(
                self._state_store, "set", "async_set", run_key, run_data
            )

    async def aclose(self) -> None:
        """Async version of close; idempotent and lock-safe.

        Resets lifecycle state under the shared sync ``_init_lock`` (off the
        event loop) so init/close can never race and leave a half-closed adapter
        that reports ``_initialized`` while its stores are shut. No instance-
        cached asyncio.Lock is used, so a shared adapter is safe to close from a
        different loop than the one that initialised it (e.g. scoped_bridge).
        """
        # Flush any fire-and-forget writes submitted from a running loop before
        # tearing stores down, so a shutting-down worker does not drop in-flight
        # persistence. Runs off the event loop to avoid blocking it.
        await asyncio.to_thread(self.flush_pending_writes)

        def _snapshot_and_reset():
            with self._init_lock:
                snapshot = (
                    self._conversation_store,
                    self._state_store,
                    self._knowledge_store,
                )
                self._conversation_store = None
                self._state_store = None
                self._knowledge_store = None
                self._initialized = False
                self._store_init_failures = {}
                return snapshot

        stores = await asyncio.to_thread(_snapshot_and_reset)

        for store in stores:
            if store is None:
                continue
            if hasattr(store, "async_close"):
                try:
                    await store.async_close()
                except Exception:
                    logger.exception("Error async-closing store %r", store)
            else:
                try:
                    await asyncio.to_thread(store.close)
                except Exception:
                    logger.exception("Error closing store %r", store)

    async def __aenter__(self):
        """Async context manager entry."""
        await self._ainit_stores()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.aclose()

    def __enter__(self):
        """Sync context manager entry."""
        self._init_stores()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Sync context manager exit."""
        self.close()
    
    def close(self) -> None:
        """Close all database connections; idempotent and lock-safe.

        Resets lifecycle state under ``_init_lock`` so a subsequent hook (or a
        reused ``with db: ...`` block) triggers a clean re-initialisation via
        ``_init_stores()`` instead of dispatching to a closed store.
        """
        # Flush fire-and-forget writes submitted from a running loop before
        # tearing stores down so shutdown does not drop in-flight persistence.
        self.flush_pending_writes()
        with self._init_lock:
            stores = (
                self._conversation_store,
                self._state_store,
                self._knowledge_store,
            )
            self._conversation_store = None
            self._state_store = None
            self._knowledge_store = None
            self._initialized = False
            self._store_init_failures = {}
        for store in stores:
            if store is None:
                continue
            try:
                store.close()
            except Exception:
                logger.exception("Error closing store %r", store)


class PostgresDB(PraisonAIDB):
    """PostgreSQL-specific database adapter."""
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 5432,
        database: str = "praisonai",
        user: str = "postgres",
        password: str = "",
        **options
    ):
        from urllib.parse import quote_plus
        url = (
            f"postgresql://{quote_plus(user)}:{quote_plus(password)}"
            f"@{host}:{port}/{database}"
        )
        super().__init__(database_url=url, **options)


class SQLiteDB(PraisonAIDB):
    """SQLite-specific database adapter."""
    
    def __init__(self, path: str = "praisonai.db", database_url: str = None, **options):
        # Allow either path or database_url
        url = database_url or path
        super().__init__(database_url=url, **options)
    
    def _detect_backend(self, url: str, *, kind: Optional[str] = None) -> str:
        return "sqlite"


class RedisDB(PraisonAIDB):
    """Redis-specific database adapter (for state only)."""
    
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        **options
    ):
        url = f"redis://{host}:{port}"
        super().__init__(state_url=url, **options)


class NeonDB(PraisonAIDB):
    """Neon serverless PostgreSQL adapter.
    
    Auto-configures SSL, retry logic, and connection timeout for Neon's
    scale-to-zero architecture.
    
    Example:
        db = NeonDB(database_url="postgresql://user:pass@ep-xxx.neon.tech/mydb")
    """
    
    def __init__(self, database_url: Optional[str] = None, **options):
        import os
        url = database_url or os.getenv("NEON_DATABASE_URL")
        if not url:
            raise ValueError(
                "Neon database URL required. Provide database_url or set NEON_DATABASE_URL."
            )
        super().__init__(database_url=url, **options)


class CockroachDB(PraisonAIDB):
    """CockroachDB Serverless adapter.
    
    Auto-configures SSL, retry logic (including serialization error 40001),
    and connection timeout.
    
    Example:
        db = CockroachDB(database_url="postgresql://user:pass@xxx.cockroachlabs.cloud:26257/mydb")
    """
    
    def __init__(self, database_url: Optional[str] = None, **options):
        import os
        url = database_url or os.getenv("COCKROACHDB_URL")
        if not url:
            raise ValueError(
                "CockroachDB URL required. Provide database_url or set COCKROACHDB_URL."
            )
        super().__init__(database_url=url, **options)


class XataDB(PraisonAIDB):
    """Xata serverless PostgreSQL adapter.
    
    Example:
        db = XataDB(database_url="postgresql://user:pass@xxx.xata.sh:5432/mydb")
    """
    
    def __init__(self, database_url: Optional[str] = None, **options):
        import os
        url = database_url or os.getenv("XATA_DATABASE_URL")
        if not url:
            raise ValueError(
                "Xata database URL required. Provide database_url or set XATA_DATABASE_URL."
            )
        super().__init__(database_url=url, **options)


class TursoDB(PraisonAIDB):
    """Turso/libSQL database adapter.
    
    Uses the libsql Python driver for Turso's SQLite-compatible edge database.
    
    Example:
        db = TursoDB(
            database_url="libsql://mydb-user.turso.io",
            turso_auth_token="eyJ..."
        )
    """
    
    def __init__(
        self,
        database_url: Optional[str] = None,
        turso_auth_token: Optional[str] = None,
        **options
    ):
        import os
        url = database_url or os.getenv("TURSO_DATABASE_URL")
        token = turso_auth_token or os.getenv("TURSO_AUTH_TOKEN")
        if not url:
            raise ValueError(
                "Turso database URL required. Provide database_url or set TURSO_DATABASE_URL."
            )
        # Scope the auth token to the conversation store only. Stuffing it into
        # the shared **options bag would leak it into an unrelated state/knowledge
        # store factory as an unexpected kwarg.
        conversation_options = dict(options.pop("conversation_options", None) or {})
        # Only override when we actually resolved a token, and never clobber a
        # token the caller already placed in conversation_options — otherwise a
        # None from the (turso_auth_token / TURSO_AUTH_TOKEN) lookup would wipe
        # an explicitly-supplied credential.
        if token is not None:
            conversation_options["auth_token"] = token
        super().__init__(
            database_url=url,
            conversation_options=conversation_options,
            **options,
        )


# Backward-compatible aliases
PraisonDB = PraisonAIDB
DB = PraisonAIDB
