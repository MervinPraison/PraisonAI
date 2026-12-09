"""Verify Redis connection parameters without contacting a server."""

import logging
from urllib.parse import quote

import pytest

pytest.importorskip("redis")

from praisonai.persistence.state.redis import RedisStateStore


@pytest.mark.parametrize("separator", ["#", "/", "?", "@", "%41", ""])
def test_password_reaches_redis_unchanged(separator, caplog):
    password = f"example{separator}value"
    with caplog.at_level(logging.INFO):
        store = RedisStateStore(host="redis.example", port=6380, db=2, password=password)

    options = store._client.connection_pool.connection_kwargs
    assert options["password"] == password
    assert options["host"] == "redis.example"
    assert options["port"] == 6380
    assert options["db"] == 2
    assert password not in caplog.text


def test_url_credentials_keep_precedence_and_stay_out_of_logs(caplog):
    url_password = "example" + "@" + "value"
    encoded = quote(url_password, safe="")
    url = f"redis://example:{encoded}@redis.example:6381/3"
    with caplog.at_level(logging.INFO):
        store = RedisStateStore(url=url, password="unused")

    options = store._client.connection_pool.connection_kwargs
    assert options["username"] == "example"
    assert options["password"] == url_password
    assert options["port"] == 6381
    assert options["db"] == 3
    assert url_password not in caplog.text
    assert encoded not in caplog.text
