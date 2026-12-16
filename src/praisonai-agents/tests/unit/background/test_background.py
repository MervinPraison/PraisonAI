"""
Unit tests for the Background module.

Tests cover:
- BackgroundTask creation and status management
- BackgroundRunner task submission
- Task cancellation and timeout
- Concurrent execution
"""

import pytest
import asyncio
from datetime import datetime

from praisonaiagents.background.task import BackgroundTask, TaskStatus
from praisonaiagents.background.config import BackgroundConfig
from praisonaiagents.background.runner import BackgroundRunner


# =============================================================================
# BackgroundTask Tests
# =============================================================================

class TestBackgroundTask:
    """Tests for BackgroundTask class."""
    
    def test_task_creation(self):
        """Test creating a task."""
        task = BackgroundTask(name="test_task")
        assert task.name == "test_task"
        assert task.status == TaskStatus.PENDING
        assert task.progress == 0.0
        assert not task.is_running
        assert not task.is_completed
    
    def test_detached_task_copy_and_pickle_keep_independent_state(self):
        import copy
        import pickle

        task = BackgroundTask(name="detached", metadata={"labels": ["original"]})
        task.start()
        task.complete({"rows": [1]})

        for restored in (copy.deepcopy(task), pickle.loads(pickle.dumps(task))):
            assert restored.snapshot() == task.snapshot()
            restored.result["rows"].append(2)
            restored.metadata["labels"].append("copied")
            assert task.snapshot()["result"] == {"rows": [1]}
            assert task.snapshot()["metadata"] == {"labels": ["original"]}

    def test_pickle_loads_detached_task_state_without_a_lock(self, monkeypatch):
        import pickle

        task = BackgroundTask(name="legacy", metadata={"source": "fixture"})
        task.complete("previous result")
        legacy = BackgroundTask.__new__(BackgroundTask)
        legacy.__dict__.update(task.__getstate__())
        with monkeypatch.context() as legacy_implementation:
            # A version without the lock used Python's default instance state.
            legacy_implementation.delattr(BackgroundTask, "__getstate__")
            saved = pickle.dumps(legacy)

        restored = pickle.loads(saved)
        assert restored.to_dict() == task.to_dict()
        restored.update_progress(1.0, "restored")
        assert restored.snapshot()["metadata"]["last_message"] == "restored"

    @pytest.mark.asyncio
    async def test_task_state_keeps_the_existing_future_and_event(self):
        task = BackgroundTask()
        task._future = asyncio.get_running_loop().create_future()
        event = task._get_cancel_event()

        state = task.__getstate__()

        assert state["_future"] is task._future
        assert state["_cancel_event"] is event
        assert "_state_lock" not in state
        task._future.cancel()

    def test_task_start(self):
        """Test starting a task."""
        task = BackgroundTask(name="test")
        task.start()
        
        assert task.status == TaskStatus.RUNNING
        assert task.is_running
        assert task.started_at is not None
    
    def test_task_complete(self):
        """Test completing a task."""
        task = BackgroundTask(name="test")
        task.start()
        task.complete(result="success")
        
        assert task.status == TaskStatus.COMPLETED
        assert task.is_completed
        assert task.is_successful
        assert task.result == "success"
        assert task.progress == 1.0
        assert task.completed_at is not None
    
    def test_task_fail(self):
        """Test failing a task."""
        task = BackgroundTask(name="test")
        task.start()
        task.fail("Something went wrong")
        
        assert task.status == TaskStatus.FAILED
        assert task.is_completed
        assert not task.is_successful
        assert task.error == "Something went wrong"
    
    def test_task_cancel(self):
        """Test cancelling a task."""
        task = BackgroundTask(name="test")
        task.start()
        task.cancel()
        
        assert task.status == TaskStatus.CANCELLED
        assert task.is_completed
        assert task.should_cancel()
    
    def test_task_progress(self):
        """Test updating task progress."""
        task = BackgroundTask(name="test")
        task.start()
        
        task.update_progress(0.5, "Halfway done")
        
        assert task.progress == 0.5
        assert task.metadata.get("last_message") == "Halfway done"
    
    def test_task_progress_bounds(self):
        """Test that progress is bounded."""
        task = BackgroundTask(name="test")
        
        task.update_progress(-0.5)
        assert task.progress == 0.0
        
        task.update_progress(1.5)
        assert task.progress == 1.0
    
    def test_task_duration(self):
        """Test task duration calculation."""
        task = BackgroundTask(name="test")
        
        assert task.duration_seconds is None
        
        task.start()
        assert task.duration_seconds is not None
        assert task.duration_seconds >= 0
    
    def test_task_to_dict(self):
        """Test task serialization."""
        task = BackgroundTask(name="test")
        task.start()
        task.complete("result")
        
        data = task.to_dict()
        
        assert data["name"] == "test"
        assert data["status"] == "completed"
        assert data["result"] == "result"
        assert "created_at" in data
        assert "started_at" in data
        assert "completed_at" in data


# =============================================================================
# BackgroundConfig Tests
# =============================================================================

class TestBackgroundConfig:
    """Tests for BackgroundConfig class."""
    
    def test_config_defaults(self):
        """Test default configuration."""
        config = BackgroundConfig()
        
        assert config.max_concurrent_tasks == 5
        assert config.default_timeout is None
        assert config.auto_cleanup
        assert config.cleanup_delay == 300.0
    
    def test_config_custom(self):
        """Test custom configuration."""
        config = BackgroundConfig(
            max_concurrent_tasks=10,
            default_timeout=60.0,
            auto_cleanup=False
        )
        
        assert config.max_concurrent_tasks == 10
        assert config.default_timeout == 60.0
        assert not config.auto_cleanup


# =============================================================================
# BackgroundRunner Tests
# =============================================================================

class TestBackgroundRunner:
    """Tests for BackgroundRunner class."""
    
    @pytest.fixture
    def runner(self):
        """Create a test runner."""
        return BackgroundRunner()
    
    @pytest.mark.asyncio
    async def test_submit_sync_function(self, runner):
        """Test submitting a sync function."""
        def sync_func(x):
            return x * 2
        
        task = await runner.submit(func=sync_func, args=(5,), name="double")
        result = await task.wait(timeout=5.0)
        
        assert result == 10
        assert task.is_successful
    
    @pytest.mark.asyncio
    async def test_submit_async_function(self, runner):
        """Test submitting an async function."""
        async def async_func(x):
            await asyncio.sleep(0.1)
            return x * 3
        
        task = await runner.submit(func=async_func, args=(5,), name="triple")
        result = await task.wait(timeout=5.0)
        
        assert result == 15
        assert task.is_successful
    
    @pytest.mark.asyncio
    async def test_submit_with_kwargs(self, runner):
        """Test submitting with keyword arguments."""
        def func_with_kwargs(a, b=10):
            return a + b
        
        task = await runner.submit(
            func=func_with_kwargs,
            args=(5,),
            kwargs={"b": 20}
        )
        result = await task.wait(timeout=5.0)
        
        assert result == 25
    
    @pytest.mark.asyncio
    async def test_task_timeout(self, runner):
        """Test task timeout."""
        async def slow_func():
            await asyncio.sleep(10)
            return "done"
        
        task = await runner.submit(func=slow_func, timeout=0.1)
        
        await asyncio.sleep(0.3)
        
        assert task.status == TaskStatus.FAILED
        assert "timed out" in task.error
    
    @pytest.mark.asyncio
    async def test_task_failure(self, runner):
        """Test task that raises exception."""
        def failing_func():
            raise ValueError("Test error")
        
        task = await runner.submit(func=failing_func)
        
        await asyncio.sleep(0.1)
        
        assert task.status == TaskStatus.FAILED
        assert "Test error" in task.error
    
    @pytest.mark.asyncio
    async def test_cancel_task(self, runner):
        """Test cancelling a task."""
        async def long_running():
            await asyncio.sleep(10)
            return "done"
        
        task = await runner.submit(func=long_running)
        
        await asyncio.sleep(0.1)
        result = await runner.cancel_task(task.id)
        
        assert result
        assert task.status == TaskStatus.CANCELLED
    
    @pytest.mark.asyncio
    async def test_get_task(self, runner):
        """Test getting a task by ID."""
        task = await runner.submit(func=lambda: "test")
        
        retrieved = runner.get_task(task.id)
        
        assert retrieved is not None
        assert retrieved.id == task.id
    
    @pytest.mark.asyncio
    async def test_list_tasks(self, runner):
        """Test listing tasks."""
        await runner.submit(func=lambda: "a", name="task_a")
        await runner.submit(func=lambda: "b", name="task_b")
        
        await asyncio.sleep(0.2)
        
        tasks = runner.list_tasks()
        
        assert len(tasks) == 2
    
    @pytest.mark.asyncio
    async def test_list_tasks_by_status(self, runner):
        """Test listing tasks filtered by status."""
        await runner.submit(func=lambda: "a")
        await runner.submit(func=lambda: "b")
        
        await asyncio.sleep(0.2)
        
        completed = runner.list_tasks(status=TaskStatus.COMPLETED)
        
        assert len(completed) == 2
    
    @pytest.mark.asyncio
    async def test_clear_completed(self, runner):
        """Test clearing completed tasks."""
        await runner.submit(func=lambda: "a")
        await runner.submit(func=lambda: "b")
        
        await asyncio.sleep(0.2)
        
        assert len(runner.tasks) == 2
        
        runner.clear_completed()
        
        assert len(runner.tasks) == 0
    
    @pytest.mark.asyncio
    async def test_on_complete_callback(self, runner):
        """Test on_complete callback."""
        callback_called = []
        
        def on_complete(task):
            callback_called.append(task.id)
        
        task = await runner.submit(
            func=lambda: "result",
            on_complete=on_complete
        )
        
        await task.wait(timeout=5.0)
        
        assert task.id in callback_called
    
    @pytest.mark.asyncio
    async def test_on_complete_fires_on_queued_cancellation(self):
        """on_complete fires when a task is cancelled while queued on the semaphore."""
        config = BackgroundConfig(max_concurrent_tasks=1)
        runner = BackgroundRunner(config=config)

        callback_called = []

        def on_complete(task):
            callback_called.append((task.id, task.status))

        async def long_running():
            await asyncio.sleep(10)

        # Occupy the only slot.
        blocker = await runner.submit(func=long_running, name="blocker")
        await asyncio.sleep(0.05)

        # This task queues on the semaphore (never enters the try's body).
        queued = await runner.submit(
            func=long_running, name="queued", on_complete=on_complete
        )
        await asyncio.sleep(0.05)

        result = await runner.cancel_task(queued.id)
        await asyncio.sleep(0.05)

        assert result
        assert queued.status == TaskStatus.CANCELLED
        assert callback_called == [(queued.id, TaskStatus.CANCELLED)]

        await runner.cancel_task(blocker.id)

    @pytest.mark.asyncio
    async def test_concurrent_execution(self, runner):
        """Test concurrent task execution."""
        results = []
        
        async def task_func(n):
            await asyncio.sleep(0.1)
            results.append(n)
            return n
        
        tasks = []
        for i in range(3):
            task = await runner.submit(func=task_func, args=(i,))
            tasks.append(task)
        
        await runner.wait_all(timeout=5.0)
        
        assert len(results) == 3
        assert all(t.is_successful for t in tasks)
    
    @pytest.mark.asyncio
    async def test_max_concurrent_limit(self):
        """Test max concurrent tasks limit."""
        config = BackgroundConfig(max_concurrent_tasks=2)
        runner = BackgroundRunner(config=config)
        
        execution_times = []
        
        async def tracked_func(n):
            execution_times.append((n, "start", asyncio.get_event_loop().time()))
            await asyncio.sleep(0.2)
            execution_times.append((n, "end", asyncio.get_event_loop().time()))
            return n
        
        tasks = []
        for i in range(4):
            task = await runner.submit(func=tracked_func, args=(i,))
            tasks.append(task)
        
        await runner.wait_all(timeout=5.0)
        
        # All tasks should complete
        assert all(t.is_successful for t in tasks)
    
    @pytest.mark.asyncio
    async def test_wait_all(self, runner):
        """Test waiting for all tasks."""
        async def slow_func(n):
            await asyncio.sleep(0.1 * n)
            return n
        
        for i in range(1, 4):
            await runner.submit(func=slow_func, args=(i,))
        
        tasks = await runner.wait_all(timeout=5.0)
        
        assert len(tasks) == 3
        assert all(t.is_completed for t in tasks)
    
    @pytest.mark.asyncio
    async def test_wait_tasks_returns_selected_outcomes(self, runner):
        release = asyncio.Event()

        async def blocked():
            await release.wait()
            return "finished"

        async def fail():
            raise ValueError("cannot finish")

        other = await runner.submit(blocked)
        cancelled = await runner.submit(blocked)
        failed = await runner.submit(fail)
        await runner.cancel_task(cancelled.id)

        snapshots = await runner.wait_tasks([failed.id, cancelled.id, failed.id])

        assert [item["id"] for item in snapshots] == [failed.id, cancelled.id]
        assert [item["status"] for item in snapshots] == ["failed", "cancelled"]
        assert snapshots[0]["error"] == "cannot finish"
        assert snapshots[1]["completed_at"] is not None
        assert runner.list_tasks(TaskStatus.CANCELLED, task_ids=[other.id, cancelled.id]) == [
            snapshots[1]
        ]
        assert not other.is_completed
        release.set()
        assert await other.wait() == "finished"

    @pytest.mark.parametrize("cancel_with_timeout", [True, False])
    @pytest.mark.asyncio
    async def test_batch_reports_cancellation_before_execution(self, cancel_with_timeout):
        runner = BackgroundRunner(BackgroundConfig(max_concurrent_tasks=1))
        occupying_slot = asyncio.Event()
        release = asyncio.Event()
        completions = []
        queued_started = []

        async def occupy():
            occupying_slot.set()
            await release.wait()

        async def queued_work():
            queued_started.append(True)

        blocker = await runner.submit(occupy)
        await occupying_slot.wait()
        queued = await runner.submit(queued_work, on_complete=completions.append)
        try:
            if cancel_with_timeout:
                with pytest.raises(asyncio.TimeoutError):
                    await queued.wait(timeout=0)
            else:
                assert await runner.cancel_task(queued.id)
                with pytest.raises(asyncio.CancelledError):
                    await queued.wait()

            assert not queued_started
            assert not blocker.is_completed
            snapshots = await runner.wait_tasks([queued.id])
            assert snapshots[0]["status"] == "cancelled"
            assert snapshots[0]["started_at"] is None
            assert snapshots[0]["completed_at"] is not None
            assert snapshots[0]["result"] is None
            assert snapshots[0]["error"] is None
            assert runner.list_tasks(TaskStatus.CANCELLED, task_ids=[queued.id]) == snapshots
            assert completions == [queued]
        finally:
            release.set()
            await blocker.wait()

    @pytest.mark.asyncio
    async def test_wait_tasks_timeout_and_waiter_cancellation_leave_work_running(self, runner):
        release = asyncio.Event()
        started = asyncio.Event()

        async def blocked():
            started.set()
            await release.wait()
            return "finished"

        task = await runner.submit(blocked)
        await started.wait()
        snapshots = await runner.wait_tasks([task.id], timeout=0)

        assert snapshots[0]["status"] == "running"
        with pytest.raises(KeyError, match="unknown"):
            await runner.wait_tasks([task.id, "unknown"])
        with pytest.raises(KeyError, match="unknown"):
            runner.list_tasks(task_ids=["unknown"])
        assert await runner.wait_tasks([]) == runner.list_tasks(task_ids=[]) == []

        waiter = asyncio.create_task(runner.wait_tasks([task.id]))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        assert task.status == TaskStatus.RUNNING
        release.set()
        assert (await runner.wait_tasks([task.id]))[0]["result"] == "finished"
        assert snapshots[0]["status"] == "running"
        task.update_progress(1, "done")
        assert "last_message" not in snapshots[0]["metadata"]

    @pytest.mark.parametrize("auto_cleanup", [False, True])
    @pytest.mark.asyncio
    async def test_cleared_short_ids_still_return_siblings(self, monkeypatch, auto_cleanup):
        monkeypatch.setattr("praisonaiagents.background.runner._new_task_id", lambda: "fffffffe")
        runner = BackgroundRunner(BackgroundConfig(auto_cleanup=auto_cleanup, cleanup_delay=0))
        release = asyncio.Event()
        cleanup_finished = asyncio.Event()
        original_clear = runner.clear_completed

        def clear_and_notify():
            original_clear()
            cleanup_finished.set()

        monkeypatch.setattr(runner, "clear_completed", clear_and_notify)

        async def echo(value):
            return value

        first = await runner.submit(echo, args=("original",), name="original task")
        assert await first.wait() == "original"
        first.update_progress(1.0, "original metadata")
        assert first.id == "fffffffe"

        pending = await runner.submit(release.wait)
        third = await runner.submit(echo, args=(0,))
        assert [pending.id, third.id] == ["ffffffff", "00000000"]
        try:
            if auto_cleanup:
                await runner.start_cleanup_loop()
                await asyncio.wait_for(cleanup_finished.wait(), timeout=1)
            else:
                runner.clear_completed()
            assert runner.get_task(first.id) is None

            # Cleanup may remove the third task too. A still-running sibling
            # always retains its ordinary status, metadata and position.
            partial = await runner.wait_tasks([first.id, pending.id, first.id], timeout=0)
            cleared, sibling = partial
            assert cleared == {
                "id": first.id,
                "name": "",
                "status": "cleared",
                "progress": None,
                "result": None,
                "error": None,
                "created_at": None,
                "started_at": None,
                "completed_at": None,
                "duration_seconds": None,
                "metadata": {},
            }
            assert cleared.keys() == sibling.keys()
            assert sibling["id"] == pending.id
            assert sibling["status"] == "running"
            listed_cleared, listed_sibling = runner.list_tasks(task_ids=[first.id, pending.id])
            assert listed_cleared == cleared
            assert listed_sibling["id"] == sibling["id"]
            assert listed_sibling["status"] == sibling["status"]
            running = runner.list_tasks(TaskStatus.RUNNING, task_ids=[first.id, pending.id])
            assert [item["id"] for item in running] == [pending.id]
            assert all(item["id"] != first.id for item in runner.list_tasks())

            # Near numeric wrap, distinguish unissued IDs from cleared ones,
            # and reject noncanonical spellings of a known ID.
            for unknown in ("00000001", "FFFFFFFE", "+0000000"):
                with pytest.raises(KeyError) as wait_error:
                    await runner.wait_tasks([first.id, pending.id, unknown])
                assert wait_error.value.args == (unknown,)
                with pytest.raises(KeyError) as list_error:
                    runner.list_tasks(task_ids=[unknown, first.id, pending.id])
                assert list_error.value.args == (unknown,)
            assert not pending.is_completed
            release.set()
            snapshot = await runner.wait_tasks([pending.id, first.id])
            assert snapshot[0]["status"] == "completed"
            assert snapshot[0]["result"] is True
            assert snapshot[1] == cleared
        finally:
            release.set()
            await runner.stop()

    @pytest.mark.asyncio
    async def test_short_id_exhaustion_does_not_wrap_back_to_first_id(self, monkeypatch):
        from praisonaiagents.background.runner import _TASK_ID_SPACE
        from praisonaiagents.errors import PraisonAIError

        monkeypatch.setattr("praisonaiagents.background.runner._new_task_id", lambda: "00000001")
        runner = BackgroundRunner()
        runner._issued_task_ids = _TASK_ID_SPACE - 1
        task = await runner.submit(asyncio.sleep, args=(0,))
        assert task.id == "00000000"
        await task.wait()
        runner.clear_completed()

        with pytest.raises(PraisonAIError, match="Background task ID space exhausted"):
            await runner.submit(asyncio.sleep, args=(0,))
        assert not runner.tasks

    @pytest.mark.asyncio
    async def test_queued_batch_observes_pre_start_cancellation(self, runner):
        async def work():
            pytest.fail("Cancelled task should not start")

        callbacks = []
        task = await runner.submit(work, on_complete=callbacks.append)
        # Queue the reader ahead of the future's cancellation callback.
        batch = asyncio.create_task(runner.wait_tasks([task.id]))
        with pytest.raises(asyncio.TimeoutError):
            await task.wait(timeout=0)
        snapshot, = await batch
        assert snapshot["status"] == "cancelled"
        assert snapshot["completed_at"] is not None
        assert callbacks == [task]

    @pytest.mark.asyncio
    async def test_batch_does_not_render_results(self, runner):
        class Opaque:
            def __bool__(self):
                raise ValueError("no truth value")

            def __str__(self):
                raise ValueError("no text representation")

        async def echo(value):
            return value

        value = Opaque()
        tasks = [await runner.submit(echo, args=(item,)) for item in (value, 0, False)]
        ids = [task.id for task in tasks]
        snapshots = await runner.wait_tasks(ids)
        for batch in (snapshots, runner.list_tasks(task_ids=ids)):
            assert [s["status"] for s in batch] == ["completed"] * 3
            assert batch[0]["result"] is value
            assert type(batch[1]["result"]) is int and batch[1]["result"] == 0
            assert batch[2]["result"] is False

    @pytest.mark.asyncio
    async def test_wait_tasks_rejects_pending_task_from_another_loop(self, runner):
        release = asyncio.Event()

        async def blocked():
            await release.wait()

        task = await runner.submit(blocked)
        with pytest.raises(ValueError, match="current event loop"):
            await asyncio.to_thread(asyncio.run, runner.wait_tasks([task.id]))

        release.set()
        assert (await runner.wait_tasks([task.id]))[0]["status"] == "completed"

    @pytest.mark.asyncio
    async def test_cancel_all(self, runner):
        """Test cancelling all tasks."""
        async def long_func():
            await asyncio.sleep(10)
        
        for _ in range(3):
            await runner.submit(func=long_func)
        
        await asyncio.sleep(0.1)
        await runner.cancel_all()
        
        assert all(t.status == TaskStatus.CANCELLED for t in runner.tasks)
    
    @pytest.mark.asyncio
    async def test_stop_runner(self, runner):
        """Test stopping the runner."""
        async def long_func():
            await asyncio.sleep(10)
        
        await runner.submit(func=long_func)
        await asyncio.sleep(0.1)
        
        await runner.stop()
        
        assert all(t.status == TaskStatus.CANCELLED for t in runner.tasks)


# =============================================================================
# BackgroundRunner Sync-Wrapper Tests
# =============================================================================

class TestBackgroundRunnerSync:
    """Tests for submit_sync / submit_agent_sync methods."""

    @pytest.mark.parametrize("filtered", [False, True])
    def test_batch_snapshot_during_sync_completion(self, monkeypatch, filtered):
        from threading import Event, current_thread

        runner = BackgroundRunner()
        started, release, finished = Event(), Event(), Event()
        reader = current_thread()
        payload = object()

        def work():
            started.set()
            assert release.wait(5)
            return payload

        task = runner.submit_sync(work, on_complete=lambda _: finished.set())
        assert started.wait(5)
        lock = task._state_lock
        attempted = Event()
        blocked = []

        class ObservedLock:
            def __enter__(self):
                if current_thread() is reader:
                    lock.acquire()
                else:
                    acquired = lock.acquire(blocking=False)
                    blocked.append(not acquired)
                    attempted.set()
                    if not acquired:
                        lock.acquire()
                return self

            def __exit__(self, *exc):
                lock.release()

        monkeypatch.setattr(task, "_state_lock", ObservedLock())
        original_get = BackgroundTask.__getattribute__

        def read_field(self, name):
            value = original_get(self, name)
            if self is task and current_thread() is reader and name == "status" and not release.is_set():
                # Observe the writer's first attempt without waiting for completion.
                release.set()
                assert attempted.wait(5)
            return value

        monkeypatch.setattr(BackgroundTask, "__getattribute__", read_field)
        status = TaskStatus.RUNNING if filtered else None
        snapshot, = runner.list_tasks(status, task_ids=[task.id])
        assert finished.wait(5)
        assert blocked == [True]
        assert snapshot["status"] == "running"
        assert snapshot["result"] is None and snapshot["completed_at"] is None
        final, = runner.list_tasks(task_ids=[task.id])
        assert final["status"] == "completed" and final["result"] is payload
        assert runner.list_tasks(TaskStatus.RUNNING, task_ids=[task.id]) == []

    def test_submit_sync_function(self):
        """submit_sync runs a plain function and returns a trackable task."""
        runner = BackgroundRunner()

        def double(x):
            return x * 2

        task = runner.submit_sync(func=double, args=(7,), name="sync-double")
        assert task is not None
        assert task.name == "sync-double"

        # Wait for the result (polling).
        import time
        for _ in range(50):
            if task.is_completed:
                break
            time.sleep(0.1)

        assert task.is_successful
        assert task.result == 14

    def test_submit_agent_sync(self):
        """submit_agent_sync dispatches a mock agent start()."""
        runner = BackgroundRunner()

        class FakeAgent:
            name = "faker"
            def start(self, prompt):
                return f"echo: {prompt}"

        agent = FakeAgent()
        task = runner.submit_agent_sync(agent, "hello", name="sync-agent")
        assert task is not None

        import time
        for _ in range(50):
            if task.is_completed:
                break
            time.sleep(0.1)

        assert task.is_successful
        assert task.result == "echo: hello"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

