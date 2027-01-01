"""
Fly.io Compute Provider — Machines-based compute for managed agents.

Uses Fly.io Machines API to provision containers with fast start/stop
and per-second billing. Ideal for auto-shutdown after work completes.

Requires: ``FLY_API_TOKEN`` environment variable.

Fly.io Machines API:
- Start in <3s, stop instantly
- Pay only while running (per-second billing)
- GPU support available
- Built-in regions worldwide
"""

from ._sync_base import (
    LIMIT_GRACE_S,
    SyncComputeProvider,
    is_timeout_exit,
    limit_argv,
    timed_out,
)
from ._upload import SMALL_PIECE, shell_path, upload_commands
import asyncio
import contextvars
import logging
import math
import os
import time
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_attempt_started_var: contextvars.ContextVar[Optional[list]] = contextvars.ContextVar(
    "_flyio_attempt_started", default=None
)

FLY_API_BASE = "https://api.machines.dev/v1"

# The API runs a command for at most this many seconds, and for 10 when not told.
_MAX_EXEC_S = 600
# It takes about one request a second for a machine, so 400 pieces need about 7 minutes.
_MAX_UPLOAD = 400 * SMALL_PIECE


class FlyioCompute(SyncComputeProvider):
    """Fly.io Machines-based compute provider.

    Satisfies ``ComputeProviderProtocol`` (Core SDK).
    Uses the Fly.io Machines REST API for container management.

    Environment variables:
    - ``FLY_API_TOKEN`` — Fly.io API token (required)
    - ``FLY_APP_NAME`` — Fly.io app name (optional, defaults to auto-create)

    Example::

        from praisonaiagents.managed import ComputeConfig
        from praisonai_sandbox.compute.flyio import FlyioCompute

        compute = FlyioCompute()
        config = ComputeConfig(
            image="python:3.12-slim",
            cpu=2,
            memory_mb=2048,
            packages={"pip": ["pandas"]},
            auto_shutdown=True,
            idle_timeout_s=300,
        )
        info = await compute.provision(config)
        result = await compute.execute(info.instance_id, "python -c 'print(1+1)'")
        await compute.shutdown(info.instance_id)
    """

    def __init__(
        self,
        api_token: str = "",
        app_name: str = "",
        region: str = "iad",
    ) -> None:
        self._api_token = api_token or os.environ.get("FLY_API_TOKEN", "")
        self._app_name = app_name or os.environ.get("FLY_APP_NAME", "")
        self._region = region
        self._machines: Dict[str, Dict[str, Any]] = {}

    @property
    def provider_name(self) -> str:
        return "flyio"

    @property
    def is_available(self) -> bool:
        return bool(self._api_token)

    async def _api_request(
        self, method: str, path: str, json_data: Any = None,
    ) -> Dict[str, Any]:
        """Make an authenticated request to the Fly.io Machines API."""
        try:
            import aiohttp
        except ImportError:
            raise ImportError("aiohttp required for Fly.io compute. Install with: pip install aiohttp")

        url = f"{FLY_API_BASE}/apps/{self._app_name}{path}"
        headers = {
            "Authorization": f"Bearer {self._api_token}",
            "Content-Type": "application/json",
        }

        # aiohttp gives up after 5 minutes by default, sooner than a command may take.
        patience = aiohttp.ClientTimeout(total=_MAX_EXEC_S + 30)
        async with aiohttp.ClientSession(timeout=patience) as session:
            for wait in (1, 2, 4, 8, None):
                tracker = _attempt_started_var.get()
                if tracker is not None:
                    tracker[0] = time.monotonic()
                async with session.request(method, url, json=json_data, headers=headers) as resp:
                    # 429 means too fast: the API did nothing, so ask again.
                    if resp.status != 429 or wait is None:
                        if resp.status >= 400:
                            body = await resp.text()
                            logger.error("[flyio_compute] API error %d: %s", resp.status, body)
                            return {"error": body, "status": resp.status}
                        return await resp.json()
                await asyncio.sleep(wait)

    async def provision(self, config) -> Any:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        if not self._api_token:
            raise RuntimeError("FLY_API_TOKEN not set. Get one at https://fly.io/docs/flyctl/auth-token/")

        instance_id = f"flyio_{uuid.uuid4().hex[:12]}"

        # Build machine config
        machine_config = {
            "image": config.image,
            "env": config.env,
            "guest": {
                "cpus": config.cpu,
                "memory_mb": config.memory_mb,
                "cpu_kind": "shared",
            },
            "auto_destroy": config.auto_shutdown,
            "restart": {"policy": "no"},
        }

        if config.gpu:
            machine_config["guest"]["gpus"] = [{"kind": config.gpu}]

        # Create machine
        result = await self._api_request("POST", "/machines", {
            "name": f"praisonai-{instance_id}",
            "region": self._region,
            "config": machine_config,
        })

        if "error" in result:
            raise RuntimeError(f"Fly.io provision failed: {result['error']}")

        machine_id = result.get("id", instance_id)

        self._machines[instance_id] = {
            "machine_id": machine_id,
            "config": config,
            "created_at": time.time(),
        }

        # Install packages after provisioning
        if config.packages:
            pip_pkgs = config.packages.get("pip", [])
            if pip_pkgs:
                await self.execute(instance_id, f"pip install -q {' '.join(pip_pkgs)}")

        logger.info("[flyio_compute] provisioned: %s machine=%s region=%s",
                    instance_id, machine_id, self._region)

        return InstanceInfo(
            instance_id=instance_id,
            status=InstanceStatus.RUNNING,
            endpoint=f"flyio://{machine_id}",
            provider="flyio",
            region=self._region,
            created_at=time.time(),
        )

    async def shutdown(self, instance_id: str) -> None:
        info = self._machines.pop(instance_id, None)
        if info:
            machine_id = info["machine_id"]
            await self._api_request("POST", f"/machines/{machine_id}/stop")
            if info["config"].auto_shutdown:
                await self._api_request("DELETE", f"/machines/{machine_id}")
            logger.info("[flyio_compute] shutdown: %s", instance_id)

    async def get_status(self, instance_id: str) -> Any:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        info = self._machines.get(instance_id)
        if not info:
            return InstanceInfo(
                instance_id=instance_id,
                status=InstanceStatus.STOPPED,
                provider="flyio",
            )

        machine_id = info["machine_id"]
        result = await self._api_request("GET", f"/machines/{machine_id}")

        fly_status = result.get("state", "unknown")
        status_map = {
            "started": InstanceStatus.RUNNING,
            "starting": InstanceStatus.PROVISIONING,
            "stopped": InstanceStatus.STOPPED,
            "stopping": InstanceStatus.STOPPING,
            "destroyed": InstanceStatus.STOPPED,
        }

        return InstanceInfo(
            instance_id=instance_id,
            status=status_map.get(fly_status, InstanceStatus.ERROR),
            endpoint=f"flyio://{machine_id}",
            provider="flyio",
            region=self._region,
            created_at=info.get("created_at", 0),
        )

    async def execute(
        self,
        instance_id: str,
        command: str,
        timeout: int = 300,
    ) -> Dict[str, Any]:
        info = self._machines.get(instance_id)
        if not info:
            return {"stdout": "", "stderr": "Instance not found", "exit_code": -1}

        machine_id = info["machine_id"]
        limit = math.ceil(timeout) if timeout else None
        if limit and limit > _MAX_EXEC_S:
            logger.warning(
                "[flyio_compute] Fly.io ends a command after %ds, not %ds", _MAX_EXEC_S, limit)
            limit = _MAX_EXEC_S
        api_timeout = min(limit + LIMIT_GRACE_S, _MAX_EXEC_S) if limit else _MAX_EXEC_S
        effective_limit = min(timeout, limit) if limit else None
        started = time.monotonic()
        attempt_tracker = [started]
        token = _attempt_started_var.set(attempt_tracker)
        try:
            result = await self._api_request("POST", f"/machines/{machine_id}/exec", {
                "command": limit_argv(command, limit),
                "timeout": api_timeout,
            })
        except asyncio.TimeoutError:
            if effective_limit and time.monotonic() - attempt_tracker[0] >= effective_limit:
                return timed_out()
            return {"stdout": "", "stderr": "Fly.io exec request timed out", "exit_code": -1}
        finally:
            _attempt_started_var.reset(token)

        elapsed = time.monotonic() - attempt_tracker[0]
        if "error" in result:
            error_text = str(result["error"]).lower()
            if effective_limit and elapsed >= effective_limit and (
                result.get("status") in (408, 504)
                or "timeout" in error_text
                or "deadline" in error_text
            ):
                return timed_out()
            return {"stdout": "", "stderr": result["error"], "exit_code": -1}

        exit_code = result.get("exit_code") or 0
        if not exit_code and result.get("exit_signal"):
            exit_code = 128 + result["exit_signal"]
        stdout = result.get("stdout") or ""
        stderr = result.get("stderr") or ""
        if is_timeout_exit(exit_code, elapsed, effective_limit):
            return timed_out(stdout, stderr)
        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
        }

    async def upload_file(
        self, instance_id: str, local_path: str, remote_path: str,
    ) -> bool:
        # Fly.io has no file transfer in its API, so the bytes go through commands.
        cleanup = None
        try:
            size = os.path.getsize(local_path)
            if size > _MAX_UPLOAD:
                logger.error(
                    "[flyio_compute] %s has %d bytes; at most %d can be uploaded. Let the "
                    "machine download it instead.", local_path, size, _MAX_UPLOAD)
                return False
            with open(local_path, "rb") as f:
                commands, cleanup = upload_commands(f.read(), remote_path, piece=SMALL_PIECE)
            for command in commands:
                result = await self.execute(instance_id, command)
                if result["exit_code"] != 0:
                    logger.error("[flyio_compute] upload of %s to %s failed: %s",
                                 local_path, remote_path, result["stderr"])
                    await self.execute(instance_id, cleanup)
                    return False
            return True
        except Exception as e:
            logger.error("[flyio_compute] upload of %s to %s failed: %s", local_path, remote_path, e)
            if cleanup:
                try:
                    await self.execute(instance_id, cleanup)
                except Exception:  # noqa: BLE001 - the upload's own error is logged above
                    pass
            return False

    async def download_file(
        self, instance_id: str, remote_path: str, local_path: str,
    ) -> bool:
        import base64
        try:
            result = await self.execute(instance_id, f"base64 {shell_path(remote_path)}")
            if result["exit_code"] != 0:
                return False
            data = base64.b64decode(result["stdout"])
            with open(local_path, "wb") as f:
                f.write(data)
            return True
        except Exception as e:
            logger.error("[flyio_compute] download failed: %s", e)
            return False

    async def list_instances(self) -> list:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        result = await self._api_request("GET", "/machines")
        if isinstance(result, dict) and "error" in result:
            return []

        instances = []
        for machine in result if isinstance(result, list) else []:
            if machine.get("state") == "started":
                # Match against our tracked machines
                mid = machine.get("id", "")
                for iid, info in self._machines.items():
                    if info["machine_id"] == mid:
                        instances.append(InstanceInfo(
                            instance_id=iid,
                            status=InstanceStatus.RUNNING,
                            endpoint=f"flyio://{mid}",
                            provider="flyio",
                            region=machine.get("region", ""),
                            created_at=info.get("created_at", 0),
                        ))
                        break
        return instances
