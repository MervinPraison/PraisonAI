"""
SurrealDB implementation of ConversationStore.

Requires: surrealdb
Install: pip install "surrealdb>=1.0.8,<4"
"""

import logging
from typing import Any, Dict, List, Optional

from .. import _surrealdb
from .base import ConversationStore, ConversationSession, ConversationMessage, validate_identifier

logger = logging.getLogger(__name__)


class SurrealDBConversationStore(ConversationStore):
    """
    SurrealDB-based conversation store.
    
    SurrealDB is a multi-model database supporting SQL-like queries.
    
    Example:
        store = SurrealDBConversationStore(
            url="ws://localhost:8000/rpc",
            namespace="praisonai",
            database="conversations"
        )
    """
    
    SCHEMA_VERSION = "1.0.0"
    
    def __init__(
        self,
        url: str = "ws://localhost:8000/rpc",
        namespace: str = "praisonai",
        database: str = "conversations",
        username: Optional[str] = None,
        password: Optional[str] = None,
        table_prefix: str = "praison_",
        auto_create_tables: bool = True,
    ):
        try:
            import surrealdb  # noqa: F401
        except ImportError:
            raise ImportError(
                f"surrealdb is required for SurrealDB support. {_surrealdb.INSTALL_HINT}"
            )
        
        self.url = url
        self.namespace = namespace
        self.database = database
        self.username = username
        self.password = password
        validate_identifier(table_prefix, "table_prefix")
        self.table_prefix = table_prefix
        self.sessions_table = f"{table_prefix}sessions"
        self.messages_table = f"{table_prefix}messages"
        self._client = _surrealdb.connect(url, namespace, database, username, password)
        if auto_create_tables:
            self._create_tables()
    
    def _create_tables(self) -> None:
        """SurrealDB 3 refuses to read a table that nothing was written to yet."""
        for table in (self.sessions_table, self.messages_table):
            try:
                self._query(f"DEFINE TABLE IF NOT EXISTS {table} SCHEMALESS")
            except Exception as e:  # an old server, or a user who may not define tables
                logger.warning(f"Table {table} was not defined: {e}")
    
    def _query(self, statement: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Run one statement and return its rows."""
        return _surrealdb.plain_rows(_surrealdb.run(self._client, statement, params))
    
    def create_session(self, session: ConversationSession) -> ConversationSession:
        self._query(f"CREATE {self.sessions_table} CONTENT $data", {"data": session.to_dict()})
        return session
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        rows = self._query(
            f"SELECT * FROM {self.sessions_table} WHERE session_id = $sid", {"sid": session_id}
        )
        return ConversationSession.from_dict(rows[0]) if rows else None
    
    def update_session(self, session: ConversationSession) -> ConversationSession:
        self._query(
            f"""UPDATE {self.sessions_table} SET 
                user_id = $user_id, agent_id = $agent_id, name = $name,
                state = $state, metadata = $metadata, updated_at = $updated_at
                WHERE session_id = $session_id""",
            {
                "session_id": session.session_id,
                "user_id": session.user_id,
                "agent_id": session.agent_id,
                "name": session.name,
                "state": session.state,
                "metadata": session.metadata,
                "updated_at": session.updated_at,
            }
        )
        return session
    
    def delete_session(self, session_id: str) -> bool:
        self.delete_messages(session_id)
        return bool(self._query(
            f"DELETE FROM {self.sessions_table} WHERE session_id = $sid RETURN BEFORE", {"sid": session_id}
        ))
    
    def list_sessions(
        self,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> List[ConversationSession]:
        conditions = []
        params = {"limit": limit, "offset": offset}
        
        if user_id:
            conditions.append("user_id = $user_id")
            params["user_id"] = user_id
        if agent_id:
            conditions.append("agent_id = $agent_id")
            params["agent_id"] = agent_id
        
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        
        rows = self._query(
            f"SELECT * FROM {self.sessions_table} {where} ORDER BY updated_at DESC LIMIT $limit START $offset",
            params
        )
        return [ConversationSession.from_dict(row) for row in rows]
    
    def add_message(self, session_id: str, message: ConversationMessage) -> ConversationMessage:
        message.session_id = session_id
        self._query(f"CREATE {self.messages_table} CONTENT $data", {"data": message.to_dict()})
        return message
    
    def get_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
        before: Optional[float] = None,
        after: Optional[float] = None
    ) -> List[ConversationMessage]:
        conditions = ["session_id = $session_id"]
        params = {"session_id": session_id}
        
        if before:
            conditions.append("created_at < $before")
            params["before"] = before
        if after:
            conditions.append("created_at > $after")
            params["after"] = after
        
        where = "WHERE " + " AND ".join(conditions)
        limit_clause = f"LIMIT {limit}" if limit else ""
        
        rows = self._query(
            f"SELECT * FROM {self.messages_table} {where} ORDER BY created_at ASC {limit_clause}",
            params
        )
        return [ConversationMessage.from_dict(row) for row in rows]
    
    def delete_messages(self, session_id: str, message_ids: Optional[List[str]] = None) -> int:
        if message_ids is not None and not message_ids:
            return 0
        where, params = "session_id = $sid", {"sid": session_id}
        if message_ids:
            where += " AND id IN $ids"
            params["ids"] = [_surrealdb.record_id(self.messages_table, i) for i in message_ids]
        return len(self._query(f"DELETE FROM {self.messages_table} WHERE {where} RETURN BEFORE", params))
    
    def close(self) -> None:
        if self._client:
            _surrealdb.close(self._client)
            self._client = None
