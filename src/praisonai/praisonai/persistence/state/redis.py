"""
Redis implementation of StateStore.

Requires: redis
Install: pip install redis
"""

import json
import logging
from typing import Any, Iterable, Optional

from ._redis_base import _RedisStateStoreBase
from ...storage import RedisStorageAdapter

logger = logging.getLogger(__name__)


class RedisStateStore(_RedisStateStoreBase):
    """
    Redis-based state store for fast key-value operations.
    
    This is now a thin wrapper around RedisStorageAdapter to avoid duplication.
    
    Example:
        store = RedisStateStore(
            url="redis://localhost:6379"
        )
    """
    
    def __init__(
        self,
        url: Optional[str] = None,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        prefix: str = "praison:",
        decode_responses: bool = True,
        socket_timeout: int = 5,
        max_connections: int = 10,
    ):
        """
        Initialize Redis state store.
        
        Args:
            url: Full Redis URL (overrides host/port/db/password)
            host: Redis host
            port: Redis port
            db: Redis database number
            password: Redis password
            prefix: Key prefix for namespacing
            decode_responses: Decode bytes to strings (for compatibility, not used)
            socket_timeout: Socket timeout in seconds
            max_connections: Max connections in pool (for compatibility, not used)
        """
        # Pass the password separately so URL parsing cannot alter it.
        if not url:
            url = f"redis://{host}:{port}/{db}"
        
        # Use the canonical storage adapter
        self._adapter = RedisStorageAdapter(
            url=url,
            prefix=prefix,
            db=db,
            password=password,
            socket_timeout=float(socket_timeout),
        )
        
        # Store for compatibility
        self.prefix = prefix
        
        # Keep reference to redis client for advanced operations
        self._client = self._adapter._get_client()
        
        logger.info("Redis state store initialized")
    
    def get(self, key: str) -> Optional[Any]:
        """Get a value by key."""
        data = self._adapter.load(key)
        if data is None:
            return None
        # Unwrap value if it was wrapped for dict storage (check for marker)
        if isinstance(data, dict) and "__wrapped__" in data and "value" in data:
            return data["value"]
        return data
    
    def set(
        self,
        key: str,
        value: Any,
        ttl: Optional[int] = None
    ) -> None:
        """Set a value with optional TTL."""
        # Wrap non-dict values for adapter (expects dict)
        if not isinstance(value, dict):
            value = {"value": value, "__wrapped__": True}
        
        # Store with TTL if needed
        if ttl:
            # Use the existing client with setex for TTL
            full_key = self._key(key)
            json_data = json.dumps(value, default=str, ensure_ascii=False)
            self._client.setex(full_key, ttl, json_data)
        else:
            self._adapter.save(key, value)
    
    def delete(self, key: str) -> bool:
        """Delete a key."""
        return self._adapter.delete(key)
    
    def _scan(self, match: str, count: int) -> Iterable[Any]:
        return self._client.scan_iter(match=match, count=count)
    
    def incr(self, key: str, amount: int = 1) -> int:
        """Increment a counter."""
        return self._client.incrby(self._key(key), amount)
    
    def decr(self, key: str, amount: int = 1) -> int:
        """Decrement a counter."""
        return self._client.decrby(self._key(key), amount)
    
    def close(self) -> None:
        """Close the store."""
        if self._client:
            self._client.close()
            self._client = None
