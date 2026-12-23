"""Offline reload checks for a gateway whose settings span several files."""

import asyncio
from contextlib import suppress

import pytest

from praisonai_bot.bots._config_compose import load_composed_yaml
from praisonai_bot.gateway.server import WebSocketGateway


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["event", "polling"])
async def test_watcher_reloads_current_include_graph(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    root = tmp_path / "gateway.yaml"
    base = tmp_path / "base.yaml"
    first = tmp_path / "shared" / "policy.yaml"
    second = tmp_path / "override" / "policy.yaml"
    first.parent.mkdir()
    second.parent.mkdir()
    root.write_text("$include: base.yaml\n", encoding="utf-8")
    base.write_text("$include: shared/policy.yaml\n", encoding="utf-8")
    first.write_text("gateway: {drain_timeout: 2}\n", encoding="utf-8")
    second.write_text("gateway: {drain_timeout: 7}\n", encoding="utf-8")

    gateway = WebSocketGateway()
    applied = 2
    attempts = asyncio.Queue()

    async def apply(path):
        nonlocal applied
        try:
            cfg = load_composed_yaml(path)
        except ValueError:
            attempts.put_nowait(("rejected", applied))
        else:
            applied = cfg["gateway"]["drain_timeout"]
            attempts.put_nowait(("applied", applied))

    monkeypatch.setattr(gateway, "reload_config", apply)

    if backend == "event":
        observers = pytest.importorskip("watchdog.observers")
        started = asyncio.Event()

        class ReadyObserver(observers.Observer):
            def start(self):
                super().start()
                started.set()

        monkeypatch.setattr(observers, "Observer", ReadyObserver)
        watch = asyncio.create_task(gateway._watch_config_event_driven(str(root), debounce=0.02))
    else:
        watch = asyncio.create_task(gateway._watch_config_polling(str(root), poll_interval=0.02, debounce=0.02))

    async def check(result, timeout):
        assert await asyncio.wait_for(attempts.get(), 2) == (result, timeout)

    try:
        if backend == "event":
            await asyncio.wait_for(started.wait(), 2)
        else:
            await asyncio.sleep(0)

        first.write_text("gateway: {drain_timeout: 4}\n", encoding="utf-8")
        await check("applied", 4)

        replacement = first.parent / "replace.yaml"
        replacement.write_text("gateway: {drain_timeout: 5}\n", encoding="utf-8")
        replacement.replace(first)
        await check("applied", 5)

        first.write_text("gateway: [\n", encoding="utf-8")
        await check("rejected", 5)
        first.write_text("gateway: {drain_timeout: 6}\n", encoding="utf-8")
        await check("applied", 6)

        first.unlink()
        await check("rejected", 6)
        first.write_text("gateway: {drain_timeout: 8}\n", encoding="utf-8")
        await check("applied", 8)

        base.write_text("$include: override/policy.yaml\n", encoding="utf-8")
        await check("applied", 7)
        first.write_text("gateway: {drain_timeout: 9}\n", encoding="utf-8")
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(attempts.get(), 0.15)

        second.write_text("gateway: {drain_timeout: 10}\n", encoding="utf-8")
        await check("applied", 10)

        # A newly referenced file may not exist yet. Creating it must re-arm
        # the rejected config even when the root and base haven't changed.
        missing = second.parent / "new.yaml"
        base.write_text("$include: override/new.yaml\n", encoding="utf-8")
        await check("rejected", 10)
        missing.write_text("gateway: {drain_timeout: 11}\n", encoding="utf-8")
        await check("applied", 11)

        root.write_text("gateway: {drain_timeout: 12}\n", encoding="utf-8")
        await check("applied", 12)
        missing.write_text("gateway: {drain_timeout: 13}\n", encoding="utf-8")
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(attempts.get(), 0.15)
    finally:
        watch.cancel()
        with suppress(asyncio.CancelledError):
            await watch


@pytest.mark.asyncio
async def test_actual_reload_preserves_previous_config_until_include_recovers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    root = tmp_path / "gateway.yaml"
    leaf = tmp_path / "runtime.yaml"
    root.write_text(
        "$include: runtime.yaml\n"
        "agents: {default: {model: gpt-4o-mini}}\n"
        "channels: {local: {platform: local}}\n",
        encoding="utf-8",
    )
    leaf.write_text("gateway: {drain_timeout: 2}\n", encoding="utf-8")

    gateway = WebSocketGateway()
    gateway._loaded_config = gateway.load_gateway_config(str(root))
    gateway._reload_drain_timeout = 2.0
    results = asyncio.Queue()
    record = gateway._record_reload_status

    def record_reload(result, **kwargs):
        record(result, **kwargs)
        results.put_nowait(result)

    monkeypatch.setattr(gateway, "_record_reload_status", record_reload)
    watch = asyncio.create_task(gateway._watch_config_polling(str(root), poll_interval=0.02, debounce=0.02))
    try:
        await asyncio.sleep(0)
        leaf.write_text("gateway: [\n", encoding="utf-8")
        assert await asyncio.wait_for(results.get(), 2) == "failed"
        assert gateway._reload_drain_timeout == 2.0
        assert gateway._loaded_config["gateway"]["drain_timeout"] == 2

        leaf.write_text("gateway: {drain_timeout: 9}\n", encoding="utf-8")
        assert await asyncio.wait_for(results.get(), 2) == "ok"
        assert gateway._reload_drain_timeout == 9.0
        assert gateway._loaded_config["gateway"]["drain_timeout"] == 9
    finally:
        watch.cancel()
        with suppress(asyncio.CancelledError):
            await watch


@pytest.mark.asyncio
async def test_event_watch_reconciles_replaced_dependency_directory(tmp_path, monkeypatch):
    observers = pytest.importorskip("watchdog.observers")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    root = tmp_path / "gateway.yaml"
    shared = tmp_path / "shared"
    shared.mkdir()
    leaf = shared / "runtime.yaml"
    leaf.write_text("gateway: {drain_timeout: 2}\n", encoding="utf-8")
    root.write_text("$include: shared/runtime.yaml\n", encoding="utf-8")
    gateway = WebSocketGateway()
    started = asyncio.Event()
    results = asyncio.Queue()

    class ReadyObserver(observers.Observer):
        def start(self):
            super().start()
            started.set()

    async def apply(path):
        try:
            cfg = load_composed_yaml(path)
        except ValueError:
            results.put_nowait("missing")
        else:
            results.put_nowait(cfg["gateway"]["drain_timeout"])

    monkeypatch.setattr(observers, "Observer", ReadyObserver)
    monkeypatch.setattr(gateway, "reload_config", apply)
    watch = asyncio.create_task(gateway._watch_config(str(root), poll_interval=0.02, debounce=0.02))
    try:
        await asyncio.wait_for(started.wait(), 2)
        leaf.unlink()
        shared.rmdir()
        assert await asyncio.wait_for(results.get(), 2) == "missing"

        shared.mkdir()
        leaf.write_text("gateway: {drain_timeout: 9}\n", encoding="utf-8")
        assert await asyncio.wait_for(results.get(), 2) == 9
    finally:
        watch.cancel()
        with suppress(asyncio.CancelledError):
            await watch


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["event", "polling"])
@pytest.mark.parametrize("indirect", [False, True])
async def test_watcher_detects_retargeted_include_alias(tmp_path, monkeypatch, backend, indirect):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    root = tmp_path / "gateway.yaml"
    old = tmp_path / "old.yaml"
    new = tmp_path / "new.yaml"
    alias = tmp_path / "alias.yaml"
    old.write_text("gateway: {drain_timeout: 2}\n", encoding="utf-8")
    new.write_text("gateway: {drain_timeout: 9}\n", encoding="utf-8")
    link = tmp_path / "current.yaml" if indirect else alias
    try:
        link.symlink_to(old.name)
        if indirect:
            alias.symlink_to(link.name)
    except OSError as exc:
        pytest.skip(f"creating symlinks is unavailable: {exc}")
    root.write_text("$include: alias.yaml\n", encoding="utf-8")

    gateway = WebSocketGateway()
    results = asyncio.Queue()

    async def apply(path):
        cfg = load_composed_yaml(path)
        results.put_nowait(cfg["gateway"]["drain_timeout"])

    monkeypatch.setattr(gateway, "reload_config", apply)
    if backend == "event":
        observers = pytest.importorskip("watchdog.observers")
        started = asyncio.Event()

        class ReadyObserver(observers.Observer):
            def start(self):
                super().start()
                started.set()

        monkeypatch.setattr(observers, "Observer", ReadyObserver)
        watch = asyncio.create_task(
            gateway._watch_config_event_driven(str(root), debounce=0.02, poll_interval=0.02),
        )
    else:
        watch = asyncio.create_task(gateway._watch_config_polling(str(root), poll_interval=0.02, debounce=0.02))

    try:
        if backend == "event":
            await asyncio.wait_for(started.wait(), 2)
        else:
            await asyncio.sleep(0)
        replacement = tmp_path / "replacement.yaml"
        replacement.symlink_to(new.name)
        replacement.replace(link)
        assert await asyncio.wait_for(results.get(), 2) == 9
    finally:
        watch.cancel()
        with suppress(asyncio.CancelledError):
            await watch


@pytest.mark.asyncio
async def test_watcher_records_operator_message_for_unexpected_reload_failure(tmp_path, monkeypatch):
    from praisonai_bot.gateway._config_watch import ConfigWatch

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    root = tmp_path / "gateway.yaml"
    root.write_text("gateway: {drain_timeout: 2}\n", encoding="utf-8")
    watch = ConfigWatch(str(root))
    gateway = WebSocketGateway()

    async def fail_reload(path):
        raise RuntimeError("validation service unavailable")

    monkeypatch.setattr(gateway, "reload_config", fail_reload)
    root.write_text("gateway: {drain_timeout: 40}\n", encoding="utf-8")
    await gateway._reload_watched_config(watch, debounce=0)
    assert gateway._reload_status.last_result == "failed"
    assert gateway._reload_status.error == "Config reload failed. See the gateway logs for details."
