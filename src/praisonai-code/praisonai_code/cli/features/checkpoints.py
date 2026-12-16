"""
Checkpoints CLI Feature for PraisonAI.

Provides CLI commands for managing file-level checkpoints.

Commands:
- praisonai checkpoint save <message>     # Save a checkpoint
- praisonai checkpoint restore <id>       # Restore to a checkpoint
- praisonai checkpoint rewind [steps]     # Rewind N turns (undo last turn)
- praisonai checkpoint list               # List all checkpoints
- praisonai checkpoint diff [from] [to]   # Show diff between checkpoints
- praisonai checkpoint delete             # Delete all checkpoints
"""

import os
import asyncio
from typing import Optional, List
from dataclasses import dataclass


class CheckpointsHandler:
    """
    Handler for checkpoints CLI commands.
    
    Provides functionality to:
    - Save checkpoints before file modifications
    - Restore workspace to previous checkpoints
    - View diffs between checkpoints
    - List and manage checkpoints
    """
    
    def __init__(self, workspace_dir: Optional[str] = None, verbose: bool = False,
                 storage_dir: Optional[str] = None):
        self.workspace_dir = workspace_dir or os.getcwd()
        self.verbose = verbose
        self.storage_dir = storage_dir
        self._service = None
    
    @property
    def feature_name(self) -> str:
        return "checkpoints"
    
    async def _get_service(self):
        """Lazy load the checkpoint service."""
        if self._service is None:
            from praisonaiagents.checkpoints import CheckpointService
            kwargs = {"workspace_dir": self.workspace_dir}
            if self.storage_dir:
                kwargs["storage_dir"] = self.storage_dir
            self._service = CheckpointService(**kwargs)
            await self._service.initialize()
        return self._service

    async def _get_strict_service(self):
        """Older SDKs silently return empty results on Git errors."""
        from inspect import signature

        service = await self._get_service()
        if any("strict" not in signature(method).parameters
               for method in (service.list_checkpoints, service.diff)):
            raise RuntimeError("Please upgrade praisonaiagents to a version with strict checkpoint reads.")
        return service
    
    async def save(self, message: str, allow_empty: bool = False, quiet: bool = False) -> bool:
        """
        Save a checkpoint.
        
        Args:
            message: Checkpoint message
            allow_empty: Allow checkpoint even if no changes
            quiet: Suppress success/error console output (for auto-checkpointing
                in machine-readable run modes)
            
        Returns:
            True if successful
        """
        service = await self._get_service()
        result = await service.save(message, allow_empty=allow_empty)
        
        if result.success:
            if not quiet:
                self._print_success(f"Checkpoint saved: {result.checkpoint.short_id}")
                self._print_info(f"Message: {result.checkpoint.message}")
            return True
        else:
            if not quiet:
                self._print_error(f"Failed to save checkpoint: {result.error}")
            elif result.error == "Checkpoint store is busy":
                import sys
                print("Checkpoint store is busy. No automatic recovery point was saved.", file=sys.stderr)
            return False
    
    async def restore(self, checkpoint_id: Optional[str] = None,
                      step: Optional[int] = None, *, preview: bool = False) -> bool:
        """
        Restore to a checkpoint.
        
        Args:
            checkpoint_id: Checkpoint ID to restore
            step: Per-step checkpoint index to restore (rewind-to-step)
            preview: Display the comparison before restoring under the same lock.
            
        Returns:
            True if successful
        """
        service = await self._get_service()
        if preview:
            from inspect import signature
            if "preview" not in signature(service.restore).parameters:
                self._print_error("Upgrade praisonaiagents for atomic restore previews.")
                return False
            result = await service.restore(checkpoint_id, step=step, preview=self._print_diff)
        else:
            result = await service.restore(checkpoint_id, step=step)
        
        if result.success:
            self._print_success(f"Restored to checkpoint: {result.checkpoint.short_id}")
            if getattr(result, "recovery_id", None):
                print(f"Undo restore: {result.recovery_id}")
            return True
        else:
            self._print_error(f"Failed to restore: {result.error}")
            return False
    
    async def rewind(self, steps: int = 1) -> bool:
        """
        Rewind the workspace back ``steps`` checkpoints.

        ``steps=1`` restores the checkpoint immediately before the current one,
        undoing the most recent checkpointed change. Checkpoints form an ordered
        sequence, so ``steps`` is an index into it.

        Args:
            steps: How many checkpoints to step back.

        Returns:
            True if successful
        """
        service = await self._get_service()
        result = await service.rewind(steps)

        if result.success:
            self._print_success(
                f"Rewound {steps} checkpoint(s) to: {result.checkpoint.short_id}"
            )
            return True
        else:
            self._print_error(f"Failed to rewind: {result.error}")
            return False

    async def list_checkpoints(self, limit: int = 20, *, display: bool = True) -> List[dict]:
        """
        List all checkpoints.
        
        Args:
            limit: Maximum number to show
            display: Print the human-readable list
            
        Returns:
            List of checkpoint dictionaries
        """
        if display:
            service = await self._get_service()
            checkpoints = await service.list_checkpoints(limit=limit)
            if checkpoints:
                self._print_checkpoints_table(checkpoints)
            else:
                self._print_info("No checkpoints found")
        else:
            service = await self._get_strict_service()
            checkpoints = await service.list_checkpoints(limit=limit, strict=True)
            # Git log supplies metadata only, not measured change counts.
            return [
                {key: value for key, value in cp.to_dict().items()
                 if key not in {"files_changed", "insertions", "deletions"}}
                for cp in checkpoints
            ]
        return [cp.to_dict() for cp in checkpoints]
    
    def _print_checkpoints_table(self, checkpoints):
        """Print checkpoints in table format."""
        try:
            from rich.console import Console
            from rich.table import Table
            
            console = Console()
            table = Table(title="Checkpoints")
            table.add_column("ID", style="cyan")
            table.add_column("Message", style="green")
            table.add_column("Timestamp", style="yellow")
            
            for cp in checkpoints:
                table.add_row(
                    cp.short_id,
                    cp.message[:50] + "..." if len(cp.message) > 50 else cp.message,
                    cp.timestamp.strftime("%Y-%m-%d %H:%M:%S")
                )
            
            console.print(table)
        except ImportError:
            print("Checkpoints:")
            for cp in checkpoints:
                print(f"  {cp.short_id} - {cp.message} ({cp.timestamp})")
    
    async def diff(
        self,
        from_id: Optional[str] = None,
        to_id: Optional[str] = None,
        *,
        display: bool = True,
        strict: bool = False,
    ) -> dict:
        """
        Show diff between checkpoints.
        
        Args:
            from_id: Starting checkpoint (default: previous)
            to_id: Ending checkpoint (default: current)
            display: Print the human-readable summary
            strict: Require a successful preview before a destructive restore.
            
        Returns:
            Diff dictionary
        """
        if display and not strict:
            service = await self._get_service()
            diff = await service.diff(from_id, to_id)
        else:
            service = await self._get_strict_service()
            diff = await service.diff(from_id, to_id, strict=True)
        if display:
            self._print_diff(diff)
        return diff.to_dict()
    
    def _print_diff(self, diff):
        """Print diff in a readable format."""
        def display_path(path: str) -> str:
            # Keep control characters, literal escapes and quotes distinct.
            if not path.isprintable() or path.startswith(("'", '"')) or "\\" in path:
                return repr(path)
            return path

        try:
            from rich.console import Console
            from rich.table import Table
            from rich.text import Text
            
            console = Console()
            
            if not diff.files:
                console.print("[yellow]No changes[/yellow]")
                return
            
            console.print(f"\n[bold]Changes from {diff.from_checkpoint} to {diff.to_checkpoint or 'working directory'}[/bold]\n")
            
            table = Table()
            table.add_column("Status", style="cyan")
            table.add_column("File", style="white")
            table.add_column("+", style="green")
            table.add_column("-", style="red")
            
            for f in diff.files:
                status_color = {
                    "added": "green",
                    "modified": "yellow",
                    "deleted": "red"
                }.get(f.status, "white")
                
                table.add_row(
                    f"[{status_color}]{f.status}[/{status_color}]",
                    Text(display_path(f.path)),
                    str(f.additions),
                    str(f.deletions)
                )
            
            console.print(table)
            console.print(f"\n[green]+{diff.total_additions}[/green] [red]-{diff.total_deletions}[/red]")
        except ImportError:
            print(f"Changes from {diff.from_checkpoint} to {diff.to_checkpoint or 'working directory'}:")
            for f in diff.files:
                print(f"  {f.status}: {display_path(f.path)} (+{f.additions}/-{f.deletions})")
    
    async def delete_all(self) -> bool:
        """
        Delete all checkpoints.
        
        Returns:
            True if successful
        """
        service = await self._get_service()
        result = await service.delete_all()
        
        if result:
            self._print_success("All checkpoints deleted")
            return True
        else:
            self._print_error("Failed to delete checkpoints")
            return False
    
    def _print_success(self, message: str):
        """Print success message."""
        try:
            from rich.console import Console
            Console().print(f"[green]✓[/green] {message}")
        except ImportError:
            print(f"✓ {message}")
    
    def _print_error(self, message: str):
        """Print error message."""
        try:
            from rich.console import Console
            Console().print(f"[red]✗[/red] {message}")
        except ImportError:
            print(f"✗ {message}")
    
    def _print_info(self, message: str):
        """Print info message."""
        try:
            from rich.console import Console
            Console().print(f"[dim]{message}[/dim]")
        except ImportError:
            print(message)


def handle_checkpoint_command(args: List[str], workspace_dir: Optional[str] = None, verbose: bool = False):
    """
    Handle checkpoint CLI commands.
    
    Usage:
        praisonai checkpoint save <message>     # Save a checkpoint
        praisonai checkpoint restore <id>       # Restore to a checkpoint
        praisonai checkpoint list [--limit N]   # List checkpoints
        praisonai checkpoint diff [from] [to]   # Show diff
        praisonai checkpoint delete             # Delete all checkpoints
    """
    handler = CheckpointsHandler(workspace_dir=workspace_dir, verbose=verbose)
    
    if not args:
        print("Usage: praisonai checkpoint <command> [options]")
        print("\nCommands:")
        print("  save <message>           Save a checkpoint with message")
        print("  restore <id>             Restore to a checkpoint")
        print("  rewind [steps]           Rewind N turns (default: 1 = undo last turn)")
        print("  list [--limit N]         List checkpoints (default: 20)")
        print("  diff [from] [to]         Show diff between checkpoints")
        print("  delete                   Delete all checkpoints")
        return
    
    command = args[0]
    
    if command == "save":
        if len(args) < 2:
            print("Usage: praisonai checkpoint save <message>")
            return
        
        message = " ".join(args[1:])
        allow_empty = "--allow-empty" in args
        if allow_empty:
            message = message.replace("--allow-empty", "").strip()
        
        asyncio.run(handler.save(message, allow_empty=allow_empty))
    
    elif command == "restore":
        # Support rewind-to-step: `restore --step N`
        if "--step" in args:
            idx = args.index("--step")
            if idx + 1 >= len(args):
                print("Usage: praisonai checkpoint restore --step <N>")
                return
            try:
                step = int(args[idx + 1])
            except ValueError:
                print(f"Invalid step: {args[idx + 1]}")
                return
            asyncio.run(handler.restore(step=step))
            return

        if len(args) < 2:
            print("Usage: praisonai checkpoint restore <checkpoint_id>")
            return
        
        asyncio.run(handler.restore(args[1]))
    
    elif command == "rewind":
        steps = 1
        if len(args) > 1:
            try:
                steps = int(args[1])
            except ValueError:
                print("Usage: praisonai checkpoint rewind [steps]")
                return
        
        asyncio.run(handler.rewind(steps))
    
    elif command == "list":
        limit = 20
        if "--limit" in args:
            idx = args.index("--limit")
            if idx + 1 < len(args):
                try:
                    limit = int(args[idx + 1])
                except ValueError:
                    pass
        
        asyncio.run(handler.list_checkpoints(limit=limit))
    
    elif command == "diff":
        from_id = args[1] if len(args) > 1 else None
        to_id = args[2] if len(args) > 2 else None
        
        asyncio.run(handler.diff(from_id, to_id))
    
    elif command == "delete":
        # Confirm deletion
        try:
            from rich.console import Console
            from rich.prompt import Confirm
            
            console = Console()
            if Confirm.ask("[yellow]Delete all checkpoints?[/yellow]"):
                asyncio.run(handler.delete_all())
            else:
                console.print("[dim]Cancelled[/dim]")
        except ImportError:
            response = input("Delete all checkpoints? [y/N] ")
            if response.lower() == 'y':
                asyncio.run(handler.delete_all())
            else:
                print("Cancelled")
    
    elif command == "help" or command == "--help":
        print("Checkpoint CLI Commands:")
        print("\n  praisonai checkpoint save <message>")
        print("    Save a checkpoint with the given message")
        print("    Options: --allow-empty  Allow checkpoint with no changes")
        print("\n  praisonai checkpoint restore <id>")
        print("    Restore workspace to a specific checkpoint")
        print("\n  praisonai checkpoint rewind [steps]")
        print("    Rewind the workspace back N turns (default: 1 = undo last turn)")
        print("\n  praisonai checkpoint list [--limit N]")
        print("    List all checkpoints (default limit: 20)")
        print("\n  praisonai checkpoint diff [from_id] [to_id]")
        print("    Show diff between checkpoints")
        print("    If no IDs given, shows diff from last checkpoint to current")
        print("\n  praisonai checkpoint delete")
        print("    Delete all checkpoints for this workspace")
    
    else:
        print(f"Unknown command: {command}")
        print("Use 'praisonai checkpoint help' for available commands")
