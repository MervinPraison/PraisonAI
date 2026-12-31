"""
Modal Compute Provider — serverless sandbox-based compute for managed agents.

Uses Modal SDK for auto-scaling sandboxes with sub-second cold starts.
Supports GPU, per-second billing, and 10,000+ concurrent sandboxes.

Requires: ``pip install modal``
Authentication: ``modal token set`` or ``MODAL_TOKEN_ID`` + ``MODAL_TOKEN_SECRET``
"""

from ._sync_base import (
    LIMIT_GRACE_S,
    SyncComputeProvider,
    is_timeout_exit,
    limit_argv,
    timed_out,
)
import logging
import math
import os
import time
import uuid
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class ModalCompute(SyncComputeProvider):
    """Modal serverless sandbox compute provider.

    Satisfies ``ComputeProviderProtocol`` (Core SDK).
    Uses Modal SDK for secure, auto-scaling sandbox environments.

    Example::

        from praisonaiagents.managed import ComputeConfig
        from praisonai_sandbox.compute.modal_compute import ModalCompute

        compute = ModalCompute()
        config = ComputeConfig(
            image="python:3.12-slim",
            packages={"pip": ["pandas"]},
        )
        info = await compute.provision(config)
        result = await compute.execute(info.instance_id, "python -c 'print(1+1)'")
        await compute.shutdown(info.instance_id)
    """

    def __init__(
        self,
        app_name: str = "praisonai-compute",
    ) -> None:
        self._app_name = app_name
        self._app = None
        self._sandboxes: Dict[str, Dict[str, Any]] = {}

    def _get_app(self):
        if self._app is None:
            try:
                import modal
            except ImportError:
                raise ImportError(
                    "Modal SDK required. Install with: pip install modal"
                )
            self._app = modal.App.lookup(self._app_name, create_if_missing=True)
        return self._app

    @property
    def provider_name(self) -> str:
        return "modal"

    @property
    def is_available(self) -> bool:
        try:
            import importlib.util
            if importlib.util.find_spec("modal") is None:
                return False
            # Check if modal is configured (token exists)
            config_path = os.path.expanduser("~/.modal.toml")
            has_config = os.path.exists(config_path)
            has_env = bool(os.environ.get("MODAL_TOKEN_ID"))
            return has_config or has_env
        except Exception:
            return False


    def _provision_sync(self, config) -> Any:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        try:
            import modal
        except ImportError:
            raise ImportError("Modal SDK required. Install with: pip install modal")

        instance_id = f"modal_{uuid.uuid4().hex[:12]}"
        app = self._get_app()

        # Build Modal Image from config. A caller who set `image=` to something
        # other than the provider-agnostic default is asking for that specific
        # base; honour it via from_registry rather than silently booting Modal's
        # debian_slim default. The default value stays on debian_slim so the
        # unset case is unchanged.
        from praisonaiagents.managed.protocols import ComputeConfig as _CC

        if config.image and config.image != _CC.image:
            image = modal.Image.from_registry(config.image)
        else:
            image = modal.Image.debian_slim(python_version="3.12")

        # Install pip packages into the image
        pip_pkgs = config.packages.get("pip", []) if config.packages else []
        if pip_pkgs:
            image = image.pip_install(*pip_pkgs)

        # Install apt packages
        apt_pkgs = config.packages.get("apt", []) if config.packages else []
        if apt_pkgs:
            image = image.apt_install(*apt_pkgs)

        # Forward configured cpu/memory_mb whenever positive (including explicit
        # ComputeConfig defaults like cpu=1, memory_mb=1024, which Modal would
        # otherwise downgrade to its 0.125 CPU / 128 MiB defaults).
        resources: Dict[str, Any] = {}
        if config.cpu:
            resources["cpu"] = float(config.cpu)
        if config.memory_mb:
            resources["memory"] = int(config.memory_mb)
        if config.gpu:
            resources["gpu"] = config.gpu

        # Create sandbox with sleep infinity to keep it alive
        sandbox = modal.Sandbox.create(
            "sleep", "infinity",
            app=app,
            image=image,
            timeout=config.idle_timeout_s,
            secrets=[modal.Secret.from_dict(config.env)] if config.env else [],
            **resources,
        )

        sandbox_id = sandbox.object_id

        self._sandboxes[instance_id] = {
            "sandbox": sandbox,
            "sandbox_id": sandbox_id,
            "config": config,
            "created_at": time.time(),
        }

        logger.info("[modal_compute] provisioned: %s sandbox=%s", instance_id, sandbox_id)

        return InstanceInfo(
            instance_id=instance_id,
            status=InstanceStatus.RUNNING,
            endpoint=f"modal://{sandbox_id}",
            provider="modal",
            created_at=time.time(),
        )

    async def shutdown(self, instance_id: str) -> None:
        import asyncio
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self._shutdown_sync, instance_id)

    def _shutdown_sync(self, instance_id: str) -> None:
        info = self._sandboxes.pop(instance_id, None)
        if info:
            try:
                info["sandbox"].terminate()
            except Exception as e:
                logger.warning("[modal_compute] shutdown error: %s", e)
            logger.info("[modal_compute] shutdown: %s", instance_id)

    async def get_status(self, instance_id: str) -> Any:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        info = self._sandboxes.get(instance_id)
        if not info:
            return InstanceInfo(
                instance_id=instance_id,
                status=InstanceStatus.STOPPED,
                provider="modal",
            )

        try:
            rc = info["sandbox"].returncode
            # If returncode is not None, sandbox has exited
            status = InstanceStatus.STOPPED if rc is not None else InstanceStatus.RUNNING
        except Exception:
            status = InstanceStatus.RUNNING

        return InstanceInfo(
            instance_id=instance_id,
            status=status,
            endpoint=f"modal://{info['sandbox_id']}",
            provider="modal",
            created_at=info.get("created_at", 0),
        )


    def _execute_sync(
        self, instance_id: str, command: str, timeout: int,
    ) -> Dict[str, Any]:
        info = self._sandboxes.get(instance_id)
        if not info:
            return {"stdout": "", "stderr": "Instance not found", "exit_code": -1}

        sandbox = info["sandbox"]
        limit = math.ceil(timeout) if timeout else None  # Modal takes whole seconds
        exec_timeout = limit + LIMIT_GRACE_S if limit else None
        argv = limit_argv(command, limit)
        started = time.monotonic()
        try:
            proc = sandbox.exec(*argv, timeout=exec_timeout)
            stdout = proc.stdout.read()
            stderr = proc.stderr.read()
            proc.wait()
            # At the limit Modal ends both streams and wait() gives -1, which no
            # command can return. In-container ``timeout`` returns 124/137/143
            # (and terminates grandchildren too); Modal's own kill can return 137/143.
            code = proc.returncode
            if limit and (code == -1 or is_timeout_exit(code, time.monotonic() - started, timeout)):
                return timed_out(stdout or "", stderr or "")
            return {
                "stdout": stdout or "",
                "stderr": stderr or "",
                "exit_code": proc.returncode or 0,
            }
        except Exception as e:
            return {"stdout": "", "stderr": str(e), "exit_code": -1}


    def _upload_sync(self, instance_id: str, local_path: str, remote_path: str) -> bool:
        info = self._sandboxes.get(instance_id)
        if not info:
            return False
        from ._upload import upload_commands

        sandbox = info["sandbox"]

        def run(command: str) -> bool:
            proc = sandbox.exec("sh", "-c", command)
            proc.wait()
            return proc.returncode == 0

        cleanup = None
        try:
            # Modal's own file transfer needs modal 1.4 and an absolute path.
            files = getattr(sandbox, "filesystem", None)
            if files is not None and remote_path.startswith("/"):
                files.copy_from_local(local_path, remote_path)
                return True
            with open(local_path, "rb") as f:
                commands, cleanup = upload_commands(f.read(), remote_path)
            if all(run(command) for command in commands):
                return True
            run(cleanup)
            logger.error("[modal_compute] upload of %s to %s failed", local_path, remote_path)
            return False
        except Exception as e:
            logger.error("[modal_compute] upload of %s to %s failed: %s", local_path, remote_path, e)
            if cleanup:
                try:
                    run(cleanup)
                except Exception:  # noqa: BLE001 - the upload's own error is logged above
                    pass
            return False


    def _download_sync(self, instance_id: str, remote_path: str, local_path: str) -> bool:
        info = self._sandboxes.get(instance_id)
        if not info:
            return False
        try:
            import base64
            proc = info["sandbox"].exec("base64", remote_path)
            stdout = proc.stdout.read()
            proc.wait()
            if proc.returncode != 0:
                return False
            data = base64.b64decode(stdout)
            with open(local_path, "wb") as f:
                f.write(data)
            return True
        except Exception as e:
            logger.error("[modal_compute] download failed: %s", e)
            return False

    async def list_instances(self) -> List[Any]:
        from praisonaiagents.managed.protocols import InstanceInfo, InstanceStatus

        result = []
        for iid, info in self._sandboxes.items():
            try:
                rc = info["sandbox"].returncode
                if rc is None:  # Still running
                    result.append(InstanceInfo(
                        instance_id=iid,
                        status=InstanceStatus.RUNNING,
                        endpoint=f"modal://{info['sandbox_id']}",
                        provider="modal",
                        created_at=info.get("created_at", 0),
                    ))
            except Exception:
                pass
        return result
