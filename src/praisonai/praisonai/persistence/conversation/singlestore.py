"""
SingleStore implementation using the shared SQL conversation store base template.

Requires: singlestoredb
Install: pip install singlestoredb
"""

import logging
from typing import Any

from ._sql_base import _SQLConversationStoreBase

logger = logging.getLogger(__name__)


class SingleStoreConversationStore(_SQLConversationStoreBase):
    """
    SingleStore-based conversation store using the unified SQL template.

    SingleStore is MySQL-compatible with additional vector capabilities.

    Example:
        store = SingleStoreConversationStore(
            url="singlestoredb://user:password@host:3306/database"
        )
    """

    # Dialect-specific settings
    _json_type = "JSON"
    _float_type = "DOUBLE"
    _param = "%s"

    def __init__(
        self,
        url: str | None = None,
        host: str = "localhost",
        port: int = 3306,
        database: str = "praisonai",
        user: str = "root",
        password: str = "",
        table_prefix: str = "praison_",
        auto_create_tables: bool = True,
        max_retries: int = 3,
        retry_delay: float = 0.5,
    ):
        try:
            import singlestoredb as s2
        except ImportError:
            raise ImportError(
                "singlestoredb is required for SingleStore support. "
                "Install with: pip install singlestoredb"
            )

        self._s2 = s2
        self.url = url
        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password
        self._conn: Any = None

        super().__init__(
            table_prefix=table_prefix,
            auto_create_tables=auto_create_tables,
            max_retries=max_retries,
            retry_delay=retry_delay,
            url=url,
        )

    @property
    def _transient_errors(self) -> tuple:
        """SingleStore connection errors that should trigger retry."""
        errors = []
        for attr in ("OperationalError", "InterfaceError"):
            err = getattr(self._s2, attr, None)
            if isinstance(err, type) and issubclass(err, Exception):
                errors.append(err)
        return tuple(errors)

    @property
    def _sessions_ddl(self) -> str:
        """SingleStore sessions table DDL with inline KEY indexes."""
        return f"""
            CREATE TABLE IF NOT EXISTS {self.sessions_table} (
                session_id {self._id_type} PRIMARY KEY,
                user_id {self._id_type},
                agent_id {self._id_type},
                name {self._id_type},
                state {self._json_type},
                metadata {self._json_type},
                created_at {self._float_type},
                updated_at {self._float_type},
                KEY idx_user (user_id),
                KEY idx_agent (agent_id)
            )
        """

    @property
    def _messages_ddl(self) -> str:
        """SingleStore messages table DDL (inline KEY indexes, no FK cascade)."""
        return f"""
            CREATE TABLE IF NOT EXISTS {self.messages_table} (
                id {self._id_type} PRIMARY KEY,
                session_id {self._id_type} NOT NULL,
                role VARCHAR(50) NOT NULL,
                content TEXT,
                tool_calls {self._json_type},
                tool_call_id {self._id_type},
                metadata {self._json_type},
                created_at {self._float_type},
                KEY idx_session (session_id),
                KEY idx_created (session_id, created_at)
            )
        """

    @property
    def _session_indexes(self) -> list[str]:
        """Indexes are declared inline in SingleStore CREATE TABLE DDL."""
        return []

    @property
    def _message_indexes(self) -> list[str]:
        """Indexes are declared inline in SingleStore CREATE TABLE DDL."""
        return []

    def _connect(self) -> Any:
        """Establish SingleStore connection."""
        if self.url:
            self._conn = self._s2.connect(self.url)
        else:
            self._conn = self._s2.connect(
                host=self.host,
                port=self.port,
                database=self.database,
                user=self.user,
                password=self.password,
            )
        return self._conn

    def _get_conn(self) -> Any:
        """Return the persistent connection, reconnecting if closed."""
        if self._conn is None:
            self._connect()
        return self._conn

    def _put_conn(self, conn: Any, close: bool = False) -> None:
        """Close the persistent connection only when marked broken."""
        if close and conn is not None:
            try:
                conn.close()
            finally:
                if conn is self._conn:
                    self._conn = None

    def _execute(self, conn: Any, sql: str, params: tuple = ()) -> Any:
        """Execute SQL statement."""
        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            if sql.strip().upper().startswith(("INSERT", "UPDATE", "DELETE")):
                return cur.rowcount
            return None
        finally:
            cur.close()

    def _fetchone(self, conn: Any, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        """Execute SELECT and return one row as dict."""
        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            row = cur.fetchone()
            if not row:
                return None
            if isinstance(row, dict):
                return dict(row)
            cols = [d[0] for d in cur.description]
            return dict(zip(cols, row))
        finally:
            cur.close()

    def _fetchall(self, conn: Any, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        """Execute SELECT and return all rows as list of dicts."""
        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            rows = cur.fetchall()
            if not rows:
                return []
            if isinstance(rows[0], dict):
                return [dict(r) for r in rows]
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in rows]
        finally:
            cur.close()

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and its child messages explicitly (no FK CASCADE in SingleStore)."""
        def delete_session_and_messages(conn):
            self._execute(
                conn,
                f"DELETE FROM {self.messages_table} WHERE session_id = {self._param}",
                (session_id,),
            )
            return self._execute(
                conn,
                f"DELETE FROM {self.sessions_table} WHERE session_id = {self._param}",
                (session_id,),
            )

        result = self._execute_with_retry(self._run_with_conn, delete_session_and_messages)
        return bool(result and (result > 0 if isinstance(result, int) else True))

    def close(self) -> None:
        """Close the SingleStore connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
