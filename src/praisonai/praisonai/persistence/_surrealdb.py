"""Connection and queries shared by the SurrealDB conversation and knowledge stores.

Works with the blocking client of surrealdb 1.0.8 and later, 2.x and 3.x.
"""

import contextlib
from typing import Any, Dict, List, Optional

INSTALL_HINT = 'Install with: pip install "surrealdb>=1.0.8,<4"'


def connect(
    url: str, namespace: str, database: str, username: Optional[str] = None, password: Optional[str] = None
) -> Any:
    """Open a connection. The client itself guards it with a lock, so threads may share it."""
    from surrealdb import Surreal

    client = Surreal(url)
    try:
        if username and password:
            client.signin({"username": username, "password": password})
        client.use(namespace, database)
    except Exception:
        with contextlib.suppress(Exception):  # the first error is the one to report
            close(client)
        raise
    return client


def run(client: Any, statement: str, params: Optional[Dict[str, Any]] = None) -> Any:
    """Run one statement and return its result: a list of rows, or a dict for ``INFO``."""
    result = client.query(statement, params) if params else client.query(statement)
    if hasattr(result, "execute"):  # client 3.x returns a builder, and one result per statement
        result = result.execute()[0]
    if isinstance(result, str):  # client 1.x returns the error of a statement as its result
        raise RuntimeError(result)
    return result


def close(client: Any) -> None:
    try:
        client.close()
    except NotImplementedError:  # the HTTP client before 3.0 holds no connection
        pass


def record_id(table: str, key: str) -> Any:
    """The ID of a record as the database knows it. A plain text never equals it."""
    from surrealdb import RecordID

    return RecordID(table, key)


def plain_rows(rows: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Rows with the record ID as plain text, as the caller wrote it."""
    return [{**row, "id": str(getattr(row.get("id"), "id", row.get("id")))} for row in rows or []]
