"""
Sandbox CLI commands for PraisonAI.

Provides CLI commands for sandbox code execution.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Optional

logger = logging.getLogger(__name__)


def _ensure_backends():
    """Bootstrap praisonai-sandbox before registry imports (fail loud if missing)."""
    try:
        from praisonai._bootstrap import ensure_praisonai_sandbox

        ensure_praisonai_sandbox()
    except ImportError:
        pass


class SandboxHandler:
    """Handler for sandbox CLI commands."""
    
    def run(
        self,
        code: Optional[str] = None,
        file: Optional[str] = None,
        sandbox_type: str = "subprocess",
        image: str = "python:3.11-slim",
        timeout: int = 60,
    ) -> None:
        """Run code in a sandbox.
        
        Args:
            code: Code to execute
            file: Path to file to execute
            sandbox_type: Type of sandbox (subprocess, docker)
            image: Docker image to use
            timeout: Execution timeout in seconds
        """
        if not code and not file:
            print("Error: Provide code via --code or --file")
            return
        
        _ensure_backends()
        
        if file:
            if not os.path.exists(file):
                print(f"Error: File not found: {file}")
                return
            with open(file, "r") as f:
                code = f.read()
        
        try:
            from praisonaiagents.sandbox import ResourceLimits
            
            from praisonai_sandbox._registry import SandboxRegistry
            
            registry = SandboxRegistry.default()
            try:
                sandbox_class = registry.resolve(sandbox_type)
            except ValueError as e:
                # Don't silently downgrade. Fail loud, give a fix-it hint.
                print(
                    f"Error: sandbox '{sandbox_type}' is unavailable: {e}\n"
                    f"Available: {registry.list_names()}\n"
                    f"To install the optional backend:  pip install praisonai-sandbox[{sandbox_type}] "
                    f"or pip install \"praisonai[sandbox]\"\n"
                    f"Or explicitly choose another sandbox:  --sandbox-type subprocess"
                )
                sys.exit(2)
            
            # Pass image parameter only for Docker sandbox
            if sandbox_type == "docker":
                sandbox = sandbox_class(image=image)
            else:
                sandbox = sandbox_class()
        except ImportError as e:
            print(f"Error: {e}")
            return
        
        limits = ResourceLimits(timeout_seconds=timeout)
        
        print(f"Running in {sandbox_type} sandbox...")
        
        async def execute():
            await sandbox.start()
            try:
                result = await sandbox.execute(code, limits=limits)
                
                if result.stdout:
                    print(result.stdout, end="")
                if result.stderr:
                    print(result.stderr, file=sys.stderr, end="")
                
                if result.status.value != "completed":
                    print(f"\nStatus: {result.status.value}")
                    if result.error:
                        print(f"Error: {result.error}")
                
                return result.exit_code or 0
            finally:
                await sandbox.stop()
        
        from praisonai._async_bridge import run_cli_coro
        exit_code = run_cli_coro(execute())
        sys.exit(exit_code)
    
    def shell(
        self,
        sandbox_type: str = "subprocess",
        image: str = "python:3.11-slim",
    ) -> None:
        """Start an interactive sandbox shell.
        
        Args:
            sandbox_type: Type of sandbox (subprocess, docker)
            image: Docker image to use
        """
        _ensure_backends()
        try:
            from praisonaiagents.sandbox import ResourceLimits
            
            from praisonai_sandbox._registry import SandboxRegistry
            
            registry = SandboxRegistry.default()
            try:
                sandbox_class = registry.resolve(sandbox_type)
            except ValueError as e:
                # Don't silently downgrade. Fail loud, give a fix-it hint.
                print(
                    f"Error: sandbox '{sandbox_type}' is unavailable: {e}\n"
                    f"Available: {registry.list_names()}\n"
                    f"To install the optional backend:  pip install praisonai-sandbox[{sandbox_type}] "
                    f"or pip install \"praisonai[sandbox]\"\n"
                    f"Or explicitly choose another sandbox:  --sandbox-type subprocess"
                )
                sys.exit(2)
            
            # Pass image parameter only for Docker sandbox
            if sandbox_type == "docker":
                sandbox = sandbox_class(image=image)
            else:
                sandbox = sandbox_class()
        except ImportError as e:
            print(f"Error: {e}")
            return
        
        print(f"Starting {sandbox_type} sandbox shell...")
        print("Type 'exit' or Ctrl+D to quit")
        print()
        
        # Keep the blocking terminal input() and its Ctrl+C handling on the
        # main/CLI thread: SIGINT is only delivered to the main thread, so if
        # input() ran inside a coroutine on the shared bridge loop the shell's
        # `except KeyboardInterrupt` would never fire and the interrupt would
        # instead abort the whole command. Only the async sandbox operations
        # are dispatched onto the shared bridge (one call each) so per-loop
        # pools survive without ever blocking that loop on user input.
        from praisonai._async_bridge import run_cli_coro

        run_cli_coro(sandbox.start())
        try:
            while True:
                try:
                    code = input(">>> ")
                    if code.strip().lower() == "exit":
                        break
                    if not code.strip():
                        continue

                    result = run_cli_coro(
                        sandbox.execute(
                            code,
                            limits=ResourceLimits(timeout_seconds=30),
                        )
                    )

                    if result.stdout:
                        print(result.stdout, end="")
                    if result.stderr:
                        print(result.stderr, file=sys.stderr, end="")
                    if result.error:
                        print(f"Error: {result.error}")
                except EOFError:
                    break
                except KeyboardInterrupt:
                    print()
                    continue
        finally:
            run_cli_coro(sandbox.stop())
    
    def status(self) -> None:
        """Check sandbox backend availability."""
        print("Sandbox backends:")
        print()
        try:
            from praisonaiagents.sandbox import SandboxManager, SandboxConfig

            manager = SandboxManager(SandboxConfig.subprocess())
            for name, info in sorted(manager.get_available_types().items()):
                if info.get("available"):
                    print(f"  {name}: Available")
                    continue
                hint = "; ".join(info.get("requires") or [])
                print(f"  {name}: Unavailable" + (f" ({hint})" if hint else ""))
        except ImportError as exc:
            print(f"  Error: {exc}")
