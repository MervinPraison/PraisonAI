"""User and password in a MySQL address are percent-encoded. No server is contacted."""

import sys
import types
from urllib.parse import quote

import pytest

from praisonai.persistence.conversation.async_mysql import AsyncMySQLConversationStore

# Made-up text with the characters that an address has to encode. Neither is a credential.
NAME, WORD = "app@team", "@:/%41"
# Passed as arguments, not in an address: used as they are.
AS_WRITTEN = "a%40b"
SEPARATE = {"user": AS_WRITTEN, "password": AS_WRITTEN}
URL = f"mysql://{quote(NAME, safe='')}:{quote(WORD, safe='')}@db.example:3307/mydb"


@pytest.fixture
def connect(monkeypatch):
    """Create a sync store with a stand-in driver and return the arguments of the connection pool."""
    pool_kwargs = {}
    connector = types.ModuleType("mysql.connector")
    connector.pooling = types.ModuleType("mysql.connector.pooling")
    connector.pooling.MySQLConnectionPool = lambda **kwargs: pool_kwargs.update(kwargs)
    mysql = types.ModuleType("mysql")
    mysql.connector = connector
    monkeypatch.setitem(sys.modules, "mysql", mysql)
    monkeypatch.setitem(sys.modules, "mysql.connector", connector)
    monkeypatch.setitem(sys.modules, "mysql.connector.pooling", connector.pooling)

    def create(**kwargs):
        from praisonai.persistence.conversation.mysql import MySQLConversationStore

        MySQLConversationStore(auto_create_tables=False, **kwargs)
        return pool_kwargs

    return create


def test_sync_store_decodes_the_credentials_of_the_address(connect):
    options = connect(url=URL)
    assert (options["user"], options["password"]) == (NAME, WORD)
    assert (options["host"], options["port"], options["database"]) == ("db.example", 3307, "mydb")


def test_async_store_decodes_the_credentials_of_the_address():
    store = AsyncMySQLConversationStore(url=URL)
    assert (store.user, store.password) == (NAME, WORD)
    assert (store.host, store.port, store.database) == ("db.example", 3307, "mydb")


def test_separate_arguments_are_used_as_they_are(connect):
    for url in (None, "mysql://db.example/mydb"):
        options = connect(url=url, **SEPARATE)
        assert {key: options[key] for key in SEPARATE} == SEPARATE
    store = AsyncMySQLConversationStore(**SEPARATE)
    assert (store.user, store.password) == (SEPARATE["user"], SEPARATE["password"])


def test_async_store_keeps_its_defaults_without_credentials():
    store = AsyncMySQLConversationStore(url="mysql://db.example/mydb")
    assert (store.user, store.password) == ("root", "")
