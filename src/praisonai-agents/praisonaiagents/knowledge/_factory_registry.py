"""Registry of named factories, the base of the knowledge registries."""

import threading
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

T = TypeVar("T")


class FactoryRegistry(Generic[T]):
    """Thread-safe map of names to factories. Subclasses name what they make and give their logger."""

    _kind: str
    _logger: Any
    _lock = threading.Lock()

    def __new__(cls):
        registry = super().__new__(cls)
        registry._factories: Dict[str, Callable[..., T]] = {}
        return registry

    def register(self, name: str, factory: Callable[..., T]) -> None:
        """Register a factory."""
        with self._lock:
            self._factories[name] = factory

    def get(self, name: str, **kwargs) -> Optional[T]:
        """Create the named object, or return None if it is unknown or cannot be created."""
        with self._lock:
            factory = self._factories.get(name)
        if factory is None:
            return None
        try:
            return factory(**kwargs)
        except Exception as e:
            self._logger.warning(f"Failed to initialize {self._kind} '{name}': {e}")
            return None

    def _names(self) -> List[str]:
        with self._lock:
            return list(self._factories.keys())

    def clear(self) -> None:
        """Remove all registered factories."""
        with self._lock:
            self._factories.clear()


class SingletonFactoryRegistry(FactoryRegistry[T]):
    """A FactoryRegistry of which each subclass has one instance."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking for multi-agent safety
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
