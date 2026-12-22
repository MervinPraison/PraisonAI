"""
MySQL implementation using the shared SQL conversation store base template.

Requires: mysql-connector-python or pymysql
Install: pip install mysql-connector-python
"""

import logging
from typing import Any
from urllib.parse import urlparse

from ._sql_base import _SQLConversationStoreBase

logger = logging.getLogger(__name__)


class MySQLConversationStore(_SQLConversationStoreBase):
    """
    MySQL-based conversation store using the unified SQL template.

    Example:
        store = MySQLConversationStore(
            url="mysql://user:password@localhost:3306/praisonai"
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
        pool_size: int = 5,
        max_retries: int = 3,
        retry_delay: float = 0.5,
    ):
        """
        Initialize MySQL conversation store.

        Args:
            url: Full connection URL (overrides individual params)
            host: Database host
            port: Database port
            database: Database name
            user: Database user
            password: Database password
            table_prefix: Prefix for table names
            auto_create_tables: Create tables if they don't exist
            pool_size: Connection pool size
            max_retries: Max retries on transient connection errors
            retry_delay: Base delay between retries in seconds
        """
        try:
            import mysql.connector
            from mysql.connector import pooling
        except ImportError:
            raise ImportError(
                "mysql-connector-python is required for MySQL support. "
                "Install with: pip install mysql-connector-python"
            )

        self._mysql = mysql.connector
        self._pooling = pooling
        self.url = url
        self.pool_size = pool_size

        # Parse URL if provided (mysql://user:pass@host:port/database)
        if url:
            parsed = urlparse(url)
            host = parsed.hostname or host
            port = parsed.port or port
            database = parsed.path.lstrip("/") or database
            user = parsed.username or user
            password = parsed.password or password

        self.host = host
        self.port = port
        self.database = database
        self.user = user
        self.password = password

        super().__init__(
            table_prefix=table_prefix,
            auto_create_tables=auto_create_tables,
            max_retries=max_retries,
            retry_delay=retry_delay,
            url=url,
        )

    @property
    def _transient_errors(self) -> tuple:
        """MySQL connection errors that should trigger retry."""
        errors = []
        for attr in ("OperationalError", "InterfaceError"):
            err = getattr(self._mysql, attr, None)
            if isinstance(err, type) and issubclass(err, Exception):
                errors.append(err)
        return tuple(errors)

    @property
    def _sessions_ddl(self) -> str:
        """MySQL sessions table DDL with InnoDB engine and inline indexes."""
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
                INDEX idx_user (user_id),
                INDEX idx_agent (agent_id),
                INDEX idx_updated (updated_at DESC)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """

    @property
    def _messages_ddl(self) -> str:
        """MySQL messages table DDL with InnoDB engine, inline indexes, and FK cascade."""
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
                INDEX idx_session (session_id),
                INDEX idx_created (session_id, created_at),
                FOREIGN KEY (session_id) REFERENCES {self.sessions_table}(session_id) ON DELETE CASCADE
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """

    @property
    def _session_indexes(self) -> list[str]:
        """Indexes are declared inline in MySQL CREATE TABLE DDL."""
        return []

    @property
    def _message_indexes(self) -> list[str]:
        """Indexes are declared inline in MySQL CREATE TABLE DDL."""
        return []

    def _connect(self) -> Any:
        """Establish MySQL connection pool."""
        self._pool = self._pooling.MySQLConnectionPool(
            pool_name="praison_mysql_pool",
            pool_size=self.pool_size,
            host=self.host,
            port=self.port,
            database=self.database,
            user=self.user,
            password=self.password,
        )
        return self._pool

    def _get_conn(self) -> Any:
        """Get a connection from the pool."""
        return self._pool.get_connection()

    def _put_conn(self, conn: Any, close: bool = False) -> None:
        """Return a connection to the pool (closing releases it back to the pool)."""
        conn.close()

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
        cur = conn.cursor(dictionary=True)
        try:
            cur.execute(sql, params)
            row = cur.fetchone()
            return dict(row) if row else None
        finally:
            cur.close()

    def _fetchall(self, conn: Any, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        """Execute SELECT and return all rows as list of dicts."""
        cur = conn.cursor(dictionary=True)
        try:
            cur.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]
        finally:
            cur.close()

    def close(self) -> None:
        """Close the store."""
        # Pool handles cleanup
