"""Async-over-sync plumbing, written once instead of once per vendor.

Every cloud SDK here is synchronous, and ``ComputeProviderProtocol`` is async.
So each provider grew the same five methods, whose entire body is "hand the
matching ``_*_sync`` call to a thread":

    async def provision(self, config):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._provision_sync, config)

Those five were byte-identical across e2b, daytona, modal, tenki and flyio --
about 210 lines of the same four statements. That was the largest genuinely
duplicated block in the project, larger than all four cross-stack vendor pairs
combined, and it was invisible because it sat *within* one stack rather than
between two.

A vendor now implements only the ``_*_sync`` half it actually differs in.
Anything a vendor genuinely needs to do differently it simply overrides, since
these are ordinary methods.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional


# Run ``$2`` under the image's ``timeout`` program for ``$1`` seconds when a
# usable ``timeout`` is present. GNU/BusyBox ``timeout`` places the shell in its
# own process group so SIGTERM (and SIGKILL after ``-k 5``) stops grandchildren
# as well as the direct ``sh`` child. An image without a usable ``timeout``
# falls back to running ``sh -c "$2"`` directly.
LIMIT_SCRIPT = (
    'if timeout -k 1 1 true >/dev/null 2>&1; then exec timeout -k 5 "$1" sh -c "$2"; fi; '
    'exec sh -c "$2"'
)
# Extra grace window for an outer host/API timeout so in-container ``timeout -k 5``
# can terminate the process group and flush output before the transport cuts off.
LIMIT_GRACE_S = 10
_TIMEOUT_EXIT_CODES = (124, 137, 143)


def limit_argv(command: str, limit: Optional[int]) -> List[str]:
    """Build an exec argv that stops ``command`` and its children after ``limit`` seconds."""
    if not limit:
        return ["sh", "-c", command]
    return ["sh", "-c", LIMIT_SCRIPT, "sh", str(limit), command]


def is_timeout_exit(exit_code: int, elapsed: float, limit: Optional[float]) -> bool:
    """Return True when ``exit_code`` looks like ``timeout`` ended the command.

    124 and 137 come from GNU ``timeout`` and 143 from BusyBox ``timeout``. A
    command can exit with those codes on its own, so ``limit`` seconds must have
    elapsed as well.
    """
    return bool(limit and exit_code in _TIMEOUT_EXIT_CODES and elapsed >= limit)


def timed_out(stdout: str = "", stderr: str = "") -> Dict[str, Any]:
    """The answer every provider gives when a command reaches its time limit."""
    return {"stdout": stdout, "stderr": f"{stderr.rstrip()}\nTimeout".lstrip(), "exit_code": -1}


class SyncComputeProvider:
    """Bridges synchronous vendor SDKs to the async compute protocol.

    Subclasses implement the ``_*_sync`` methods. Each is optional: a provider
    that cannot do something raises ``NotImplementedError`` from the base
    rather than silently returning a wrong answer.
    """

    async def _offload(self, fn, *args):
        """Run a blocking SDK call without stalling the event loop.

        Falls back to calling inline when the default executor is gone.
        Teardown often runs during interpreter shutdown -- a weakref finalizer
        reclaiming a sandbox as the process ends -- and by then
        concurrent.futures has already set its own atexit flag, so
        run_in_executor raises "cannot schedule new futures after interpreter
        shutdown". That failure was swallowed and logged as a successful
        release, so every run leaked its container while reporting otherwise.

        Blocking is fine on that path: there is no event loop left to starve.
        """
        try:
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(None, fn, *args)
        except RuntimeError as exc:
            if "interpreter shutdown" not in str(exc) and "no running event loop" not in str(exc):
                raise
            return fn(*args)

    # ── the protocol, in terms of the sync half ──────────────────────────────
    async def provision(self, config) -> Any:
        return await self._offload(self._provision_sync, config)

    async def execute(
        self, instance_id: str, command: str, timeout: int = 300
    ) -> Dict[str, Any]:
        return await self._offload(self._execute_sync, instance_id, command, timeout)

    async def shutdown(self, instance_id: str) -> None:
        return await self._offload(self._shutdown_sync, instance_id)

    async def get_status(self, instance_id: str) -> Any:
        return await self._offload(self._get_status_sync, instance_id)

    async def list_instances(self) -> List[Any]:
        return await self._offload(self._list_instances_sync)

    async def upload_file(
        self, instance_id: str, local_path: str, remote_path: str
    ) -> bool:
        return await self._offload(self._upload_sync, instance_id, local_path, remote_path)

    async def download_file(
        self, instance_id: str, remote_path: str, local_path: str
    ) -> bool:
        return await self._offload(self._download_sync, instance_id, remote_path, local_path)

    # ── the half each vendor actually writes ─────────────────────────────────
    def _provision_sync(self, config) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__} cannot provision an instance"
        )

    def _execute_sync(self, instance_id: str, command: str, timeout: int) -> Dict[str, Any]:
        raise NotImplementedError(
            f"{type(self).__name__} cannot execute a command"
        )

    def _shutdown_sync(self, instance_id: str) -> None:
        raise NotImplementedError(
            f"{type(self).__name__} cannot shut an instance down"
        )

    def _upload_sync(self, instance_id: str, local_path: str, remote_path: str) -> bool:
        raise NotImplementedError(
            f"{type(self).__name__} does not support uploading files"
        )

    def _download_sync(self, instance_id: str, remote_path: str, local_path: str) -> bool:
        raise NotImplementedError(
            f"{type(self).__name__} does not support downloading files"
        )

    # ── status, from the instances this provider keeps in ``_sandboxes`` ─────
    def _is_running(self, info: Dict[str, Any]) -> Optional[bool]:
        """Ask the vendor whether this sandbox runs; None when it cannot be told."""
        return True

    def _instance_info(self, instance_id: str, info: Dict[str, Any], running: bool) -> Any:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        return InstanceInfo(
            instance_id=instance_id,
            status=InstanceStatus.RUNNING if running else InstanceStatus.STOPPED,
            endpoint=f"{self.provider_name}://{info['sandbox_id']}",
            provider=self.provider_name,
            created_at=info.get("created_at", 0),
        )

    def _get_status_sync(self, instance_id: str) -> Any:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        info = self._sandboxes.get(instance_id)
        if not info:
            return InstanceInfo(
                instance_id=instance_id,
                status=InstanceStatus.STOPPED,
                provider=self.provider_name,
            )
        # Unknown counts as running: a sandbox that may still cost money is not
        # reported as gone.
        return self._instance_info(instance_id, info, self._is_running(info) is not False)

    def _list_instances_sync(self) -> List[Any]:
        # A copy: this runs in a thread, and provision or shutdown may change the dict.
        return [
            self._instance_info(instance_id, info, True)
            for instance_id, info in list(self._sandboxes.items())
            if self._is_running(info) is True
        ]
