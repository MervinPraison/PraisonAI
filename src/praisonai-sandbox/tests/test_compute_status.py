"""Status, listing and shutdown of the cloud compute providers."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonai_sandbox.compute.daytona import DaytonaCompute
from praisonai_sandbox.compute.e2b import E2BCompute
from praisonai_sandbox.compute.modal_compute import ModalCompute
from praisonai_sandbox.compute.tenki import TenkiCompute
from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus


class Unreachable:
    """A vendor object whose every question about itself fails."""

    def is_running(self):
        raise ConnectionError("vendor unreachable")

    @property
    def returncode(self):
        raise ConnectionError("vendor unreachable")


def e2b_sandbox(running):
    return SimpleNamespace(is_running=lambda: running)


def modal_sandbox(running):
    return SimpleNamespace(returncode=None if running else 0)


def daytona_sandbox(running):
    # Daytona is not asked: a tracked sandbox is reported as running.
    return SimpleNamespace()


def put(provider, instance_id, sandbox, created_at=123.0):
    info = {"sandbox": sandbox, "sandbox_id": f"vendor-{instance_id}"}
    if created_at is not None:
        info["created_at"] = created_at
    provider._sandboxes[instance_id] = info


def expected(name, instance_id, status, created_at=123.0):
    return InstanceInfo(
        instance_id=instance_id,
        status=status,
        endpoint=f"{name}://vendor-{instance_id}",
        provider=name,
        created_at=created_at,
    )


# provider class, sandbox factory, get_status when the question fails, listed then
CASES = [
    pytest.param(DaytonaCompute, daytona_sandbox, InstanceStatus.RUNNING, True, id="daytona"),
    pytest.param(E2BCompute, e2b_sandbox, InstanceStatus.STOPPED, False, id="e2b"),
    pytest.param(ModalCompute, modal_sandbox, InstanceStatus.RUNNING, False, id="modal"),
]


@pytest.mark.parametrize("cls, make, on_error, listed_on_error", CASES)
def test_status_and_list_of_a_running_sandbox(cls, make, on_error, listed_on_error):
    provider = cls()
    name = provider.provider_name
    put(provider, "up", make(True))
    put(provider, "new", make(True), created_at=None)

    assert asyncio.run(provider.get_status("up")) == expected(name, "up", InstanceStatus.RUNNING)
    assert asyncio.run(provider.get_status("new")) == expected(
        name, "new", InstanceStatus.RUNNING, created_at=0
    )
    assert asyncio.run(provider.list_instances()) == [
        expected(name, "up", InstanceStatus.RUNNING),
        expected(name, "new", InstanceStatus.RUNNING, created_at=0),
    ]


@pytest.mark.parametrize("cls, make", [(E2BCompute, e2b_sandbox), (ModalCompute, modal_sandbox)])
def test_status_and_list_of_a_stopped_sandbox(cls, make):
    provider = cls()
    name = provider.provider_name
    put(provider, "down", make(False))

    assert asyncio.run(provider.get_status("down")) == expected(name, "down", InstanceStatus.STOPPED)
    assert asyncio.run(provider.list_instances()) == []


@pytest.mark.parametrize("cls, make, on_error, listed_on_error", CASES)
def test_status_and_list_when_the_question_fails(cls, make, on_error, listed_on_error):
    provider = cls()
    name = provider.provider_name
    put(provider, "lost", Unreachable())

    assert asyncio.run(provider.get_status("lost")) == expected(name, "lost", on_error)
    assert asyncio.run(provider.list_instances()) == (
        [expected(name, "lost", InstanceStatus.RUNNING)] if listed_on_error else []
    )


@pytest.mark.parametrize("cls, make, on_error, listed_on_error", CASES)
def test_status_of_an_unknown_instance(cls, make, on_error, listed_on_error):
    provider = cls()

    assert asyncio.run(provider.get_status("nope")) == InstanceInfo(
        instance_id="nope",
        status=InstanceStatus.STOPPED,
        provider=provider.provider_name,
    )
    assert asyncio.run(provider.list_instances()) == []


# ── at interpreter exit ──────────────────────────────────────────────────────
async def _without_executor(call):
    """Await ``call()`` on a loop that refuses work as it does at exit."""

    def refuse(*_args, **_kwargs):
        raise RuntimeError("cannot schedule new futures after interpreter shutdown")

    asyncio.get_running_loop().run_in_executor = refuse
    return await call()


@pytest.mark.parametrize(
    "cls, release", [(DaytonaCompute, "delete"), (E2BCompute, "kill"), (ModalCompute, "terminate")]
)
def test_shutdown_releases_the_sandbox_at_exit(cls, release):
    provider = cls()
    sandbox = Mock()
    put(provider, "box", sandbox)

    asyncio.run(_without_executor(lambda: provider.shutdown("box")))

    getattr(sandbox, release).assert_called_once_with()
    assert provider._sandboxes == {}


def test_tenki_status_and_list_answer_at_exit():
    provider = TenkiCompute(api_key="test", workspace_id="workspace-test")
    put(provider, "box", Mock(state="RUNNING"))
    running = expected("tenki", "box", InstanceStatus.RUNNING)

    assert asyncio.run(_without_executor(lambda: provider.get_status("box"))) == running
    assert asyncio.run(_without_executor(provider.list_instances)) == [running]


# ── the event loop stays free ────────────────────────────────────────────────
@pytest.mark.parametrize("method, args", [("get_status", ("box",)), ("list_instances", ())])
def test_e2b_is_asked_off_the_event_loop(method, args):
    provider = E2BCompute()
    asked_on = []

    def is_running():
        asked_on.append(threading.get_ident())
        return True

    put(provider, "box", SimpleNamespace(is_running=is_running))

    async def drive():
        await getattr(provider, method)(*args)
        return threading.get_ident()

    loop_thread = asyncio.run(drive())

    assert len(asked_on) == 1
    assert asked_on[0] != loop_thread
