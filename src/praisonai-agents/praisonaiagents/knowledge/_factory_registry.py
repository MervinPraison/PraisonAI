"""Registry of named factories, the base of the knowledge registries."""

import threading
from typing import Any, Callable, Dict, Generic, List, Optional, TypeVar

T = TypeVar("T")


class FactoryRegistry(Generic[T]):
    """Thread-safe map of names to factories. Subclasses name what they make and give their logger."""

    _kind: str
    _logger: Any
    # Reentrant: the registries share it, and dropping a factory may run a __del__
    # that uses a registry again.
    _lock = threading.RLock()

    def __init__(self):
        self._factories: Dict[str, Callable[..., T]] = {}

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
    """A FactoryRegistry with one instance per class.

    A subclass of a registry whose instance already exists shares that instance.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                # Double-checked locking for multi-agent safety
                if cls._instance is None:
                    instance = super().__new__(cls)
                    FactoryRegistry.__init__(instance)
                    cls._instance = instance
        return cls._instance

    def __init__(self):
        """Keep the entries: Python calls this each time the one instance is asked for."""
