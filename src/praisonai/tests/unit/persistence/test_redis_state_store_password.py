"""RedisStateStore must percent-encode the password when it builds the URL."""

import logging

import pytest

pytest.importorskip("redis")

from praisonai.persistence.state.redis import RedisStateStore


@pytest.mark.parametrize(
    "password", ["ab#cd", "ab/cd", "ab?cd", "ab@cd", "ab%41cd", "plain"]
)
def test_password_reaches_client_unchanged(password, caplog):
    with caplog.at_level(logging.INFO):
        store = RedisStateStore(
            host="redis.example", port=6380, db=2, password=password
        )

    kwargs = store._client.connection_pool.connection_kwargs
    assert kwargs["password"] == password
    assert kwargs["host"] == "redis.example"
    assert kwargs["port"] == 6380
    assert kwargs["db"] == 2
    assert "redis://:****@redis.example:6380/2" in caplog.text
