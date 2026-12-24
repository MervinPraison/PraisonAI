"""
PraisonAI Database - Ultra-simple persistence for agents.

RECOMMENDED (simplified import):
    from praisonaiagents import Agent, db, MemoryConfig

    agent = Agent(
        name="Assistant",
        memory=MemoryConfig(
            db=db(database_url="postgresql://localhost/mydb"),
            session_id="my-session",
        ),
    )
    agent.chat("Hello!")  # auto-persists + can resume

DEPRECATED (will be removed in a future major release):
    from praisonai.db import PraisonDB  # Use db(...) instead

Supported backends:
- PostgreSQL, MySQL, SQLite (conversation)
- Qdrant, ChromaDB, Pinecone (knowledge/vector)
- Redis, Memory (state)
"""

import warnings

__all__ = [
    "DB",  # recommended short name
    "PraisonAIDB",
    "PraisonDB",  # backward-compatible alias
    "PostgresDB", 
    "SQLiteDB",
    "RedisDB",
    "NeonDB",
    "CockroachDB",
    "XataDB",
    "TursoDB",
]

# Deprecation warning message
_DEPRECATION_MSG = (
    "Importing from 'praisonai.db' is deprecated and will be removed in a "
    "future major release. "
    "Use the simplified import instead:\n"
    "  from praisonaiagents import Agent, db\n"
    "Then use: db=db(database_url='...')"
)

# Lazy imports to avoid loading heavy dependencies. Every public name on this
# deprecated path warns the same way; the classes themselves are unchanged and
# remain importable silently via ``praisonaiagents.db``.
def __getattr__(name: str):
    if name in __all__:
        warnings.warn(_DEPRECATION_MSG, DeprecationWarning, stacklevel=2)
        from . import adapter
        return getattr(adapter, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
