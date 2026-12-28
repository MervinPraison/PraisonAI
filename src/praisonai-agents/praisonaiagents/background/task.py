"""
Background Task for PraisonAI Agents.

Represents a task running in the background.
"""

import uuid
import asyncio
import threading
from praisonaiagents._logging import get_logger
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional, Any, Callable, Dict
from datetime import datetime

logger = get_logger(__name__)


def _new_task_id() -> str:
    return uuid.uuid4().hex[:8]


class TaskStatus(str, Enum):
    """Status of a background task."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

@dataclass
class BackgroundTask:
    """
    Represents a background task.
    
    Tracks the status, progress, and result of a task running
    in the background.
    """
    id: str = field(default_factory=_new_task_id)
    name: str = ""
    status: TaskStatus = TaskStatus.PENDING
    progress: float = 0.0  # 0.0 to 1.0
    result: Any = None
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # Internal
    _future: Optional[asyncio.Future] = field(default=None, repr=False)
    _cancel_event: Optional[asyncio.Event] = field(default=None, repr=False)
    
    def __post_init__(self):
        # submit_sync runs transitions on a different thread from readers.
        self._state_lock = threading.Lock()
        # Lazily create asyncio.Event() to avoid Python 3.9 event loop issues
        self._cancel_event = None
        # Simple flag for sync cancellation check (doesn't require event loop)
        self._cancelled = False
        self._execution_cancel_requested = False

    def _cancel_execution_once(self) -> None:
        """Run on the owning loop so repeated waits cannot interrupt cleanup."""
        if not self._execution_cancel_requested and self._future is not None:
            self._execution_cancel_requested = self._future.cancel()
    
    def __getstate__(self) -> Dict[str, Any]:
        # The lock coordinates live readers and writers and is not task data.
        with self._state_lock:
            state = self.__dict__.copy()
        del state["_state_lock"]
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._state_lock = threading.Lock()

    def _get_cancel_event(self) -> asyncio.Event:
        """Get or create the cancel event lazily (Python 3.9 compatible)."""
        if self._cancel_event is None:
            self._cancel_event = asyncio.Event()
        return self._cancel_event
    
    @property
    def is_running(self) -> bool:
        """Check if task is currently running."""
        return self.status == TaskStatus.RUNNING
    
    @property
    def is_completed(self) -> bool:
        """Check if task has completed (success or failure)."""
        return self.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED)
    
    @property
    def is_successful(self) -> bool:
        """Check if task completed successfully."""
        return self.status == TaskStatus.COMPLETED
    
    @property
    def duration_seconds(self) -> Optional[float]:
        """Get task duration in seconds."""
        if self.started_at is None:
            return None
        end_time = self.completed_at or datetime.now()
        return (end_time - self.started_at).total_seconds()
    
    def start(self):
        """Mark task as started."""
        with self._state_lock:
            self.status = TaskStatus.RUNNING
            self.started_at = datetime.now()
    
    def complete(self, result: Any = None):
        """Mark task as completed."""
        with self._state_lock:
            self.status = TaskStatus.COMPLETED
            self.result = result
            self.progress = 1.0
            self.completed_at = datetime.now()
    
    def fail(self, error: str):
        """Mark task as failed."""
        with self._state_lock:
            self.status = TaskStatus.FAILED
            self.error = error
            self.completed_at = datetime.now()
    
    def cancel(self):
        """Request task cancellation."""
        with self._state_lock:
            # Set simple flag (works without event loop)
            self._cancelled = True
            # Also set the event if it exists (for async waiters)
            if self._cancel_event is not None:
                self._cancel_event.set()
            self.status = TaskStatus.CANCELLED
            self.completed_at = datetime.now()
    
    def update_progress(self, progress: float, message: Optional[str] = None):
        """Update task progress."""
        with self._state_lock:
            self.progress = min(max(progress, 0.0), 1.0)
            if message:
                self.metadata["last_message"] = message
    
    async def wait(self, timeout: Optional[float] = None) -> Any:
        """
        Wait for task completion.
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            Task result
            
        Raises:
            asyncio.TimeoutError: If timeout exceeded
            RuntimeError: If task failed
        """
        if self._future is None:
            if self.is_completed:
                if self.status == TaskStatus.FAILED:
                    raise RuntimeError(self.error)
                return self.result
            raise RuntimeError("Task has no associated future")
        
        try:
            result = await asyncio.wait_for(self._future, timeout=timeout)
        except asyncio.TimeoutError:
            raise
        except Exception as e:
            raise RuntimeError(str(e))
        # The runner records failures on the task and resolves the future
        # to None, so surface the documented RuntimeError here.
        if self.status == TaskStatus.FAILED:
            raise RuntimeError(self.error)
        return result
    
    def should_cancel(self) -> bool:
        """Check if cancellation was requested."""
        # Check simple flag first (works without event loop)
        if self._cancelled:
            return True
        # Also check event if it exists
        return self._cancel_event is not None and self._cancel_event.is_set()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        data = self.snapshot()
        result = data["result"]
        data["result"] = str(result) if result else None
        return data

    def snapshot(self) -> Dict[str, Any]:
        """Copy task status and metadata, retaining the original result by reference."""
        with self._state_lock:
            return {
                "id": self.id,
                "name": self.name,
                "status": self.status.value,
                "progress": self.progress,
                "result": self.result,
                "error": self.error,
                "created_at": self.created_at.isoformat(),
                "started_at": self.started_at.isoformat() if self.started_at else None,
                "completed_at": self.completed_at.isoformat() if self.completed_at else None,
                "duration_seconds": self.duration_seconds,
                "metadata": self.metadata.copy()
            }
