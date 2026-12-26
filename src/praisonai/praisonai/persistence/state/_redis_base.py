"""
Key and hash commands that the Redis and Upstash state stores share.

Subclasses set ``_client`` and ``prefix``, and own ``get``, ``set`` and
``delete``, because the stored format differs.
"""

import json
from abc import abstractmethod
from typing import Any, Dict, Iterable, List, Optional

from .base import StateStore


class _RedisStateStoreBase(StateStore):
    """Base class for state stores on a Redis client."""
    
    @abstractmethod
    def _scan(self, match: str, count: int) -> Iterable[Any]:
        """Yield the raw keys that match, read with a cursor SCAN."""
        raise NotImplementedError
    
    def _key(self, key: str) -> str:
        """Add prefix to key."""
        return f"{self.prefix}{key}"
    
    def exists(self, key: str) -> bool:
        """Check if a key exists."""
        return self._client.exists(self._key(key)) > 0
    
    def keys(self, pattern: str = "*") -> List[str]:
        """List keys matching pattern.

        Uses a non-blocking cursor SCAN instead of the O(N) ``KEYS`` command so
        a single read never stalls other clients on the single-threaded server.
        """
        return self._names(self._key(pattern), 500)
    
    def scan_prefix(self, prefix: str, batch: int = 500) -> List[str]:
        """Return keys under ``prefix``, reading ``batch`` keys per SCAN step."""
        return self._names(f"{self._key(prefix)}*", batch)
    
    def _names(self, match: str, count: int) -> List[str]:
        """Return the matching keys as text without the store prefix."""
        names = []
        for k in self._scan(match, count):
            if isinstance(k, bytes):
                k = k.decode("utf-8", "replace")
            names.append(k.removeprefix(self.prefix))
        return names
    
    def ttl(self, key: str) -> Optional[int]:
        """Get remaining TTL in seconds."""
        result = self._client.ttl(self._key(key))
        if result < 0:  # -1 = no TTL, -2 = key doesn't exist
            return None
        return result
    
    def expire(self, key: str, ttl: int) -> bool:
        """Set TTL on existing key."""
        return self._client.expire(self._key(key), ttl)
    
    def hget(self, key: str, field: str) -> Optional[Any]:
        """Get a field from a hash."""
        value = self._client.hget(self._key(key), field)
        if value is None:
            return None
        try:
            return json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return value
    
    def hset(self, key: str, field: str, value: Any) -> None:
        """Set a field in a hash."""
        if not isinstance(value, str):
            value = json.dumps(value)
        self._client.hset(self._key(key), field, value)
    
    def hgetall(self, key: str) -> Dict[str, Any]:
        """Get all fields from a hash."""
        data = self._client.hgetall(self._key(key))
        result = {}
        for k, v in data.items():
            # Handle bytes keys
            field_key = k.decode('utf-8') if isinstance(k, bytes) else k
            # Handle bytes values
            field_val = v
            if isinstance(field_val, bytes):
                try:
                    field_val = json.loads(field_val.decode('utf-8'))
                except (json.JSONDecodeError, ValueError):
                    field_val = field_val.decode('utf-8')
            else:
                try:
                    field_val = json.loads(field_val)
                except (json.JSONDecodeError, TypeError):
                    pass
            result[field_key] = field_val
        return result
    
    def hdel(self, key: str, *fields: str) -> int:
        """Delete fields from a hash."""
        if not fields:
            return 0
        return self._client.hdel(self._key(key), *fields)
