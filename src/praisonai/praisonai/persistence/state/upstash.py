"""
Upstash implementation of StateStore.

Requires: upstash-redis
Install: pip install upstash-redis
"""

import json
import logging
import os
from typing import Any, Iterable, Optional

from ._redis_base import _RedisStateStoreBase

logger = logging.getLogger(__name__)


class UpstashStateStore(_RedisStateStoreBase):
    """
    Upstash-based state store (serverless Redis).
    
    Example:
        store = UpstashStateStore(
            url="https://xxx.upstash.io",
            token="your-token"
        )
    """
    
    def __init__(
        self,
        url: Optional[str] = None,
        token: Optional[str] = None,
        prefix: str = "praison:",
    ):
        try:
            from upstash_redis import Redis
        except ImportError:
            raise ImportError(
                "upstash-redis is required for Upstash support. "
                "Install with: pip install upstash-redis"
            )
        
        url = url or os.getenv("UPSTASH_REDIS_URL")
        token = token or os.getenv("UPSTASH_REDIS_TOKEN")
        
        if not url or not token:
            raise ValueError("Upstash URL and token are required")
        
        self._client = Redis(url=url, token=token)
        self.prefix = prefix
        
        logger.info(f"Connected to Upstash Redis")
    
    def get(self, key: str) -> Optional[Any]:
        """Get a value by key."""
        value = self._client.get(self._key(key))
        if value is None:
            return None
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None
    ) -> None:
        """Set a value with optional TTL."""
        if not isinstance(value, str):
            value = json.dumps(value)
        
        if ttl:
            self._client.setex(self._key(key), ttl, value)
        else:
            self._client.set(self._key(key), value)
    
    def delete(self, key: str) -> bool:
        """Delete a key."""
        return self._client.delete(self._key(key)) > 0
    
    def _scan(self, match: str, count: int) -> Iterable[Any]:
        cursor: Any = 0
        while True:
            cursor, chunk = self._client.scan(cursor, match=match, count=count)
            yield from chunk or []
            if str(cursor) == "0":
                break
    
    def close(self) -> None:
        """Close the store."""
        pass  # Upstash is stateless HTTP
