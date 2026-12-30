"""
Agent-Centric Tools for PraisonAI Interactive Mode.

These tools route file operations and code intelligence through LSP/ACP,
making the Agent the central orchestrator for all actions.
"""

import asyncio
import contextvars
import json
import logging
from typing import Callable, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .interactive_runtime import InteractiveRuntime
    from .code_intelligence import CodeIntelligenceRouter
    from .action_orchestrator import ActionOrchestrator

import os
from pathlib import Path

logger = logging.getLogger(__name__)


_RUN_SYNC_TIMEOUT = float(os.environ.get("PRAISONAI_RUN_SYNC_TIMEOUT", "300"))


def _run_sync(coro, *, timeout: Optional[float] = _RUN_SYNC_TIMEOUT):
    """Run a coroutine to completion from sync code without a wrapper dependency.

    ``praisonai-code`` is a Tier-2 package and must not import the ``praisonai``
    wrapper at the hot path (C7 gate / ARCHITECTURE §2). This bridge keeps the
    union of both historical guarantees:

    - **Running-loop safety:** when a loop is already running (e.g. called from
      within async agent execution) we offload to a worker thread so we never
      try to nest ``asyncio.run`` on a live loop.
    - **Timeout:** a stuck coroutine is bounded by ``timeout`` seconds (honoured
      the same way whether or not a loop is already running) so a hung tool call
      cannot block the agent indefinitely.
    """
    import concurrent.futures

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        running_loop = False
    else:
        running_loop = True

    if not running_loop and timeout is None:
        return asyncio.run(coro)

    # Offload to a worker thread so the timeout can be enforced via
    # ``Future.result`` even when a loop is already running (never nest
    # ``asyncio.run`` on a live loop). We deliberately avoid the executor's
    # context manager: on ``__exit__`` it calls ``shutdown(wait=True)``, which
    # would re-block on a coroutine that is still hung — defeating the timeout.
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    # The coroutine sees the caller's context, such as the agent's read rules.
    future = pool.submit(contextvars.copy_context().run, asyncio.run, coro)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        future.cancel()
        raise
    finally:
        # Return promptly: do not wait for a worker that may still be running
        # the (now abandoned) coroutine. The daemon-like thread is reclaimed on
        # interpreter exit; on success it has already finished by this point.
        pool.shutdown(wait=False)


def _sanitize_filepath(filepath: str, workspace: Optional[str] = None) -> str:
    """Validate and sanitize a filepath against injection attacks.
    
    Raises ValueError if the path is unsafe.
    """
    # Reject null bytes (common injection technique)
    if '\x00' in filepath:
        raise ValueError("Null bytes are not allowed in file paths")
    
    # Reject obvious shell meta-characters in file names
    if any(ch in filepath for ch in ('|', ';', '`', '$', '&', '\n', '\r')):
        raise ValueError(f"Unsafe characters in filepath: {filepath!r}")
    
    # Reject absolute paths — files must be relative to workspace
    if os.path.isabs(filepath):
        raise ValueError(f"Absolute paths are not allowed: {filepath!r}")
    
    # Normalize and reject path traversal
    normalized = os.path.normpath(filepath)
    if '..' in normalized.split(os.sep):
        raise ValueError(f"Path traversal detected in: {filepath!r}")
    
    # If we have a workspace, ensure the resolved path stays within it
    if workspace:
        resolved = Path(os.path.realpath(os.path.join(workspace, normalized)))
        ws_resolved = Path(os.path.realpath(workspace))
        try:
            resolved.relative_to(ws_resolved)
        except ValueError:
            raise ValueError(
                f"Path {filepath!r} resolves outside workspace {workspace!r}"
            )
    
    return normalized


def _sanitize_command(command: str) -> str:
    """Basic command sanitization — reject common injection vectors.
    
    The command still goes through ACP approval flow, but this prevents
    the most egregious prompt-injection-to-shell-injection chains.
    
    Raises ValueError if dangerous patterns are detected.
    """
    if '\x00' in command:
        raise ValueError("Null bytes are not allowed in commands")

    # Quote-aware detection. The previous substring scan rejected
    # ``git commit -m "fix: a > b"`` because ">" appeared *inside* a quoted
    # argument, where it is not an operator at all. Reuse the single scanner
    # so the ACP path and the basic ``execute_command`` path agree on what
    # counts as shell syntax.
    from .shell_exec import MODE_ENV_VAR, MODE_SANDBOXED, find_shell_syntax, resolve_mode

    operator = find_shell_syntax(command)
    # Only under ``sandboxed`` does the orchestrator run operators through a
    # (contained) real shell; otherwise refuse them as before.
    if operator is not None and resolve_mode() != MODE_SANDBOXED:
        raise ValueError(
            f"This command contains the shell operator {operator!r}, which the "
            f"ACP executor does not interpret (it runs argv directly, not via a "
            f"shell). Split it into separate steps, or ask the operator to set "
            f"{MODE_ENV_VAR}=sandboxed so a real /bin/sh runs inside OS-native "
            f"containment. Command: {command!r}"
        )

    return command


def create_agent_centric_tools(
    runtime: "InteractiveRuntime",
    router: "CodeIntelligenceRouter" = None,
    orchestrator: "ActionOrchestrator" = None
) -> List[Callable]:
    """
    Create tools that route through LSP/ACP for agent-centric architecture.
    
    Args:
        runtime: The InteractiveRuntime instance
        router: Optional CodeIntelligenceRouter (created if not provided)
        orchestrator: Optional ActionOrchestrator (created if not provided)
        
    Returns:
        List of tool functions for the Agent
    """
    from .code_intelligence import CodeIntelligenceRouter
    from .action_orchestrator import ActionOrchestrator
    
    if router is None:
        router = CodeIntelligenceRouter(runtime)
    if orchestrator is None:
        orchestrator = ActionOrchestrator(runtime)
    
    # Async→sync bridge (module-local; no wrapper dependency — see C7 gate).
    run_sync = _run_sync

    # =========================================================================
    # ACP-Powered File Tools
    # =========================================================================
    
    def acp_create_file(filepath: str, content: str) -> str:
        """
        Create a file through ACP with plan/approve/apply/verify flow.
        
        This tool routes file creation through the ActionOrchestrator,
        ensuring proper tracking, approval, and verification.
        
        Args:
            filepath: Path to the file to create (relative to workspace)
            content: Content to write to the file
            
        Returns:
            JSON string with result including plan status and verification
        """
        async def _create():
            # Validate filepath
            try:
                safe_path = _sanitize_filepath(
                    filepath, 
                    workspace=getattr(runtime.config, 'workspace', None)
                )
            except ValueError as e:
                return json.dumps({"success": False, "error": str(e)})
            
            # Build a detailed prompt for the orchestrator
            prompt = f"create file {safe_path}"
            
            # Create plan
            result = await orchestrator.create_plan(prompt)
            if not result.success:
                return json.dumps({
                    "success": False,
                    "error": result.error,
                    "read_only": result.read_only_blocked
                })
            
            plan = result.plan
            
            # Update the plan step with actual content
            if plan.steps:
                plan.steps[0].target = safe_path
                plan.steps[0].params["content"] = content
            
            # Approve based on runtime config
            auto_approve = runtime.config.approval_mode == "auto"
            approved = await orchestrator.approve_plan(plan, auto=auto_approve)
            
            if not approved and runtime.config.approval_mode == "manual":
                return json.dumps({
                    "success": False,
                    "error": "Manual approval required",
                    "plan": plan.to_dict(),
                    "requires_approval": True
                })
            
            # Apply the plan
            result = await orchestrator.apply_plan(plan, force=auto_approve)
            if not result.success:
                return json.dumps({
                    "success": False,
                    "error": result.error,
                    "plan": plan.to_dict()
                })
            
            # Verify
            result = await orchestrator.verify_plan(plan)
            
            return json.dumps({
                "success": result.success,
                "file_created": filepath,
                "plan_id": plan.id,
                "status": plan.status.value,
                "verified": result.success
            })
        
        return run_sync(_create())
    
    def acp_edit_file(filepath: str, new_content: str) -> str:
        """
        Edit a file through ACP with plan/approve/apply/verify flow.
        
        Args:
            filepath: Path to the file to edit (relative to workspace)
            new_content: New content for the file
            
        Returns:
            JSON string with result including plan status
        """
        async def _edit():
            try:
                safe_path = _sanitize_filepath(
                    filepath,
                    workspace=getattr(runtime.config, 'workspace', None)
                )
            except ValueError as e:
                return json.dumps({"success": False, "error": str(e)})
            
            prompt = f"edit file {safe_path}"
            
            result = await orchestrator.create_plan(prompt)
            if not result.success:
                return json.dumps({
                    "success": False,
                    "error": result.error,
                    "read_only": result.read_only_blocked
                })
            
            plan = result.plan
            
            # Update step with new content
            if plan.steps:
                plan.steps[0].target = safe_path
                plan.steps[0].params["new_content"] = new_content
            
            auto_approve = runtime.config.approval_mode == "auto"
            approved = await orchestrator.approve_plan(plan, auto=auto_approve)
            
            if not approved and runtime.config.approval_mode == "manual":
                return json.dumps({
                    "success": False,
                    "error": "Manual approval required",
                    "requires_approval": True
                })
            
            result = await orchestrator.apply_plan(plan, force=auto_approve)
            
            return json.dumps({
                "success": result.success,
                "file_edited": filepath,
                "plan_id": plan.id,
                "error": result.error
            })
        
        return run_sync(_edit())
    
    def acp_delete_file(filepath: str) -> str:
        """
        Delete a file through ACP with plan/approve/apply/verify flow.
        
        Args:
            filepath: Path to the file to delete
            
        Returns:
            JSON string with result
        """
        async def _delete():
            try:
                safe_path = _sanitize_filepath(
                    filepath,
                    workspace=getattr(runtime.config, 'workspace', None)
                )
            except ValueError as e:
                return json.dumps({"success": False, "error": str(e)})
            
            prompt = f"delete file {safe_path}"
            
            result = await orchestrator.create_plan(prompt)
            if not result.success:
                return json.dumps({
                    "success": False,
                    "error": result.error
                })
            
            plan = result.plan
            if plan.steps:
                plan.steps[0].target = safe_path
            
            # Delete requires explicit approval even in auto mode
            auto_approve = runtime.config.approval_mode == "auto"
            approved = await orchestrator.approve_plan(plan, auto=auto_approve)
            
            if not approved:
                return json.dumps({
                    "success": False,
                    "error": "Delete requires approval",
                    "requires_approval": True
                })
            
            result = await orchestrator.apply_plan(plan)
            result = await orchestrator.verify_plan(plan)
            
            return json.dumps({
                "success": result.success,
                "file_deleted": filepath,
                "verified": result.success
            })
        
        return run_sync(_delete())
    
    def acp_execute_command(command: str, cwd: str = None) -> str:
        """
        Execute a shell command through ACP with tracking.
        
        Args:
            command: The command to execute
            cwd: Working directory (optional)
            
        Returns:
            JSON string with command output
        """
        async def _execute():
            try:
                safe_cmd = _sanitize_command(command)
            except ValueError as e:
                return json.dumps({"success": False, "error": str(e)})
            
            prompt = f"run command: {safe_cmd}"
            
            result = await orchestrator.create_plan(prompt, command=safe_cmd)
            if not result.success:
                return json.dumps({
                    "success": False,
                    "error": result.error
                })
            
            plan = result.plan
            
            # Forward the requested working directory into the command step so
            # the orchestrator runs it there (relative to the workspace) instead
            # of always at the workspace root.
            if cwd and plan.steps:
                plan.steps[0].params["cwd"] = cwd
            
            # Commands require approval
            auto_approve = runtime.config.approval_mode == "auto"
            approved = await orchestrator.approve_plan(plan, auto=auto_approve)
            
            if not approved:
                return json.dumps({
                    "success": False,
                    "error": "Command requires approval",
                    "requires_approval": True
                })
            
            result = await orchestrator.apply_plan(plan)
            
            # Extract command result
            if plan.steps and plan.steps[0].result:
                cmd_result = plan.steps[0].result
                return json.dumps({
                    "success": result.success,
                    "command": command,
                    "stdout": cmd_result.get("stdout", ""),
                    "stderr": cmd_result.get("stderr", ""),
                    "returncode": cmd_result.get("returncode", -1)
                })
            
            return json.dumps({
                "success": result.success,
                "error": result.error
            })
        
        return run_sync(_execute())
    
    # =========================================================================
    # LSP-Powered Code Intelligence Tools
    # =========================================================================
    
    def lsp_list_symbols(file_path: str) -> str:
        """
        List all symbols (functions, classes, methods) in a file using LSP.
        
        Falls back to regex-based extraction if LSP is unavailable.
        
        Args:
            file_path: Path to the file to analyze
            
        Returns:
            JSON string with list of symbols and their locations
        """
        async def _list():
            # Add 10s timeout to prevent LSP from blocking autonomy
            try:
                result = await asyncio.wait_for(
                    router.handle_query(
                        f"list all functions and classes in {file_path}",
                        file_path=file_path
                    ),
                    timeout=10.0
                )
                return json.dumps(result.to_dict())
            except asyncio.TimeoutError:
                return json.dumps({"error": "LSP list_symbols timed out (10s)", "success": False})
        
        return run_sync(_list())
    
    def lsp_find_definition(symbol: str, file_path: str = None) -> str:
        """
        Find where a symbol is defined using LSP.
        
        Args:
            symbol: The symbol name to find
            file_path: Optional file path for context
            
        Returns:
            JSON string with definition location(s)
        """
        async def _find():
            query = f"where is {symbol} defined"
            if file_path:
                query += f" in {file_path}"
            
            # Add 10s timeout to prevent LSP from blocking autonomy
            try:
                result = await asyncio.wait_for(
                    router.handle_query(query, file_path=file_path),
                    timeout=10.0
                )
                return json.dumps(result.to_dict())
            except asyncio.TimeoutError:
                return json.dumps({"error": "LSP find_definition timed out (10s)", "success": False})
        
        return run_sync(_find())
    
    def lsp_find_references(symbol: str, file_path: str = None) -> str:
        """
        Find all references to a symbol using LSP.
        
        Args:
            symbol: The symbol name to find references for
            file_path: Optional file path for context
            
        Returns:
            JSON string with reference locations
        """
        async def _find():
            query = f"find all references to {symbol}"
            if file_path:
                query += f" in {file_path}"
            
            # Add 10s timeout to prevent LSP from blocking autonomy
            try:
                result = await asyncio.wait_for(
                    router.handle_query(query, file_path=file_path),
                    timeout=10.0
                )
                return json.dumps(result.to_dict())
            except asyncio.TimeoutError:
                return json.dumps({"error": "LSP find_references timed out (10s)", "success": False})
        
        return run_sync(_find())
    
    def lsp_get_diagnostics(file_path: str = None) -> str:
        """
        Get diagnostics (errors, warnings) for a file using LSP.
        
        Args:
            file_path: Path to the file (optional, gets all if not specified)
            
        Returns:
            JSON string with diagnostic information
        """
        async def _get():
            query = "show all errors and warnings"
            if file_path:
                query += f" in {file_path}"
            
            # Add 10s timeout to prevent LSP from blocking autonomy
            try:
                result = await asyncio.wait_for(
                    router.handle_query(query, file_path=file_path),
                    timeout=10.0
                )
                return json.dumps(result.to_dict())
            except asyncio.TimeoutError:
                return json.dumps({"error": "LSP diagnostics timed out (10s)", "success": False})
        
        return run_sync(_get())
    
    # =========================================================================
    # Basic File Tools (for read-only operations)
    # =========================================================================
    
    def read_file(filepath: str) -> str:
        """
        Read content from a file.
        
        This is a read-only operation that doesn't require ACP.
        
        Args:
            filepath: Path to the file to read
            
        Returns:
            File content or error message
        """
        from pathlib import Path
        
        try:
            path = Path(filepath)
            if not path.is_absolute():
                path = Path(runtime.config.workspace) / filepath
            
            # SECURITY: Ensure resolved path stays within workspace
            resolved = path.resolve()
            ws_resolved = Path(runtime.config.workspace).resolve()
            try:
                resolved.relative_to(ws_resolved)
            except ValueError:
                return json.dumps({"error": f"Path escapes workspace: {filepath}"})
            
            if not resolved.exists():
                return json.dumps({"error": f"File not found: {filepath}"})
            
            content = resolved.read_text()
            
            # Track in trace if enabled
            if runtime._trace:
                runtime._trace.add_entry(
                    category="file",
                    action="read",
                    params={"file": str(path)},
                    result={"size": len(content)}
                )
            
            return content
            
        except Exception as e:
            return json.dumps({"error": str(e)})
    
    def list_files(directory: str = ".", pattern: str = "*") -> str:
        """
        List files in a directory.
        
        Args:
            directory: Directory to list (relative to workspace)
            pattern: Glob pattern to filter files
            
        Returns:
            JSON string with list of files
        """
        from pathlib import Path
        
        try:
            path = Path(directory)
            if not path.is_absolute():
                path = Path(runtime.config.workspace) / directory
            
            # SECURITY: Ensure resolved path stays within workspace
            resolved = path.resolve()
            ws_resolved = Path(runtime.config.workspace).resolve()
            try:
                resolved.relative_to(ws_resolved)
            except ValueError:
                return json.dumps({"error": f"Directory escapes workspace: {directory}"})
            
            if not resolved.exists():
                return json.dumps({"error": f"Directory not found: {directory}"})
            
            files = []
            for f in path.glob(pattern):
                files.append({
                    "name": f.name,
                    "path": str(f.relative_to(runtime.config.workspace)),
                    "is_dir": f.is_dir(),
                    "size": f.stat().st_size if f.is_file() else None
                })
            
            return json.dumps({"files": files, "count": len(files)})
            
        except Exception as e:
            return json.dumps({"error": str(e)})
    
    # Return all tools
    return [
        # ACP-powered file tools
        acp_create_file,
        acp_edit_file,
        acp_delete_file,
        acp_execute_command,
        # LSP-powered code intelligence
        lsp_list_symbols,
        lsp_find_definition,
        lsp_find_references,
        lsp_get_diagnostics,
        # Basic read-only tools
        read_file,
        list_files,
    ]


def get_tool_descriptions() -> Dict[str, str]:
    """Get descriptions of all agent-centric tools."""
    return {
        "acp_create_file": "Create a file through ACP with plan/approve/apply/verify",
        "acp_edit_file": "Edit a file through ACP with tracking",
        "acp_delete_file": "Delete a file through ACP (requires approval)",
        "acp_execute_command": "Execute a shell command through ACP",
        "lsp_list_symbols": "List symbols in a file using LSP",
        "lsp_find_definition": "Find where a symbol is defined",
        "lsp_find_references": "Find all references to a symbol",
        "lsp_get_diagnostics": "Get errors and warnings for a file",
        "read_file": "Read content from a file (read-only)",
        "list_files": "List files in a directory",
    }
