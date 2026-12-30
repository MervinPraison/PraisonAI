"""
Doctor CLI handler for PraisonAI.

Provides the main DoctorHandler class that integrates with the CLI.
"""

import argparse
import re
import sys
from typing import List, Optional

from ..base import CommandHandler
from .models import CheckCategory, DoctorConfig, DoctorReport
from .engine import DoctorEngine
from .registry import get_registry
from .formatters import get_formatter

# The two notes that "doctor fix --execute" added up to 4.11.0. They did nothing,
# and every run warned about them as unknown fields.
_LEFTOVER_NOTES = re.compile(
    r"^migration_info:[ ]*\r?\n(?:[ ]+.*\n)*?[ ]+migrated_by: praisonai doctor fix.*(?:\n|\Z)"
    r"|^(?P<indent>[ ]+)_migration_note: cli_backend is deprecated when model.*(?:\n|\Z)"
    r"(?:(?P=indent)[ ]+.*(?:\n|\Z))*",
    re.MULTILINE,
)


class DoctorHandler(CommandHandler):
    """
    Handler for the 'praisonai doctor' command.
    
    Provides comprehensive health checks and diagnostics.
    """
    
    @property
    def feature_name(self) -> str:
        return "doctor"
    
    def get_actions(self) -> List[str]:
        return [
            "env",
            "config", 
            "tools",
            "bots",
            "db",
            "mcp",
            "obs",
            "skills",
            "memory",
            "permissions",
            "network",
            "performance",
            "packaging",
            "runtime",
            "ci",
            "selftest",
            "fix",
        ]
    
    def _register_checks(self) -> None:
        """Register all doctor checks."""
        from .checks import register_all_checks
        register_all_checks()
    
    def _parse_args(self, args: List[str]) -> argparse.Namespace:
        """Parse doctor command arguments."""
        parser = argparse.ArgumentParser(
            prog="praisonai doctor",
            description="PraisonAI health checks and diagnostics",
        )
        
        # Subcommand
        parser.add_argument(
            "subcommand",
            nargs="?",
            choices=self.get_actions() + [None],
            help="Subcommand to run (default: run all fast checks)",
        )
        
        # Global flags
        parser.add_argument(
            "--json",
            action="store_true",
            help="Output in JSON format",
        )
        parser.add_argument(
            "--format",
            choices=["text", "json"],
            default="text",
            help="Output format (default: text)",
        )
        parser.add_argument(
            "--output", "-o",
            type=str,
            help="Write report to file",
        )
        parser.add_argument(
            "--deep",
            action="store_true",
            help="Enable deeper probes (DB connects, network checks)",
        )
        parser.add_argument(
            "--timeout",
            type=float,
            default=10.0,
            help="Per-check timeout in seconds (default: 10)",
        )
        parser.add_argument(
            "--strict",
            action="store_true",
            help="Treat warnings as failures",
        )
        parser.add_argument(
            "--quiet", "-q",
            action="store_true",
            help="Minimal output",
        )
        parser.add_argument(
            "--no-color",
            action="store_true",
            help="Disable ANSI colors",
        )
        parser.add_argument(
            "--only",
            type=str,
            help="Only run these check IDs (comma-separated)",
        )
        parser.add_argument(
            "--skip",
            type=str,
            help="Skip these check IDs (comma-separated)",
        )
        parser.add_argument(
            "--list-checks",
            action="store_true",
            help="List available check IDs",
        )
        parser.add_argument(
            "--version",
            action="store_true",
            help="Show doctor module version",
        )
        
        # Subcommand-specific flags
        parser.add_argument(
            "--show-keys",
            action="store_true",
            help="Show masked API key values (env subcommand)",
        )
        parser.add_argument(
            "--require",
            type=str,
            help="Require these env vars (comma-separated)",
        )
        parser.add_argument(
            "--file", "-f",
            type=str,
            help="Config file to validate (config subcommand)",
        )
        parser.add_argument(
            "--schema",
            action="store_true",
            help="Print expected schema (config subcommand)",
        )
        parser.add_argument(
            "--dsn",
            type=str,
            help="Database DSN (db subcommand)",
        )
        parser.add_argument(
            "--provider",
            type=str,
            help="Provider name (db/obs subcommand)",
        )
        parser.add_argument(
            "--read-only",
            action="store_true",
            default=True,
            help="Read-only mode for DB checks (default: true)",
        )
        parser.add_argument(
            "--name",
            type=str,
            help="Name filter (mcp/tools subcommand)",
        )
        parser.add_argument(
            "--category",
            type=str,
            help="Category filter (tools subcommand)",
        )
        parser.add_argument(
            "--all",
            action="store_true",
            dest="all_checks",
            help="Show all items (tools subcommand)",
        )
        parser.add_argument(
            "--missing-only",
            action="store_true",
            help="Show only missing items (tools subcommand)",
        )
        parser.add_argument(
            "--list-tools",
            action="store_true",
            help="List MCP tools (mcp subcommand)",
        )
        parser.add_argument(
            "--path",
            type=str,
            help="Path to check (skills subcommand)",
        )
        parser.add_argument(
            "--requirements",
            action="store_const",
            dest="only",
            const="skills_capabilities",
            help="Only check the requirements of skills (skills subcommand)",
        )
        parser.add_argument(
            "--all-installed",
            action="store_true",
            help="Check all installed skills",
        )
        parser.add_argument(
            "--budget-ms",
            type=int,
            help="Import time budget in ms (performance subcommand)",
        )
        parser.add_argument(
            "--top",
            type=int,
            default=10,
            dest="top_n",
            help="Number of top items to show (default: 10)",
        )
        parser.add_argument(
            "--fail-fast",
            action="store_true",
            help="Stop on first failure (ci subcommand)",
        )
        parser.add_argument(
            "--mock",
            action="store_true",
            default=True,
            help="Use mock mode (selftest, default: true)",
        )
        parser.add_argument(
            "--live",
            action="store_true",
            help="Use live API calls (selftest)",
        )
        parser.add_argument(
            "--model",
            type=str,
            help="Model to use for selftest",
        )
        parser.add_argument(
            "--save-report",
            action="store_true",
            help="Save selftest report",
        )
        parser.add_argument(
            "--team",
            type=str,
            help="Team YAML file to validate (runtime subcommand)",
        )
        parser.add_argument(
            "--workflow",
            type=str,
            help="Workflow YAML file to validate (runtime subcommand)",
        )
        parser.add_argument(
            "--execute",
            action="store_true",
            help="Execute fixes instead of dry-run (fix/runtime subcommand)",
        )
        parser.add_argument(
            "--no-backup",
            action="store_true",
            help="Skip creating backup files (fix subcommand)",
        )
        
        # Runtime migration options
        parser.add_argument(
            "--fix",
            action="store_true",
            help="Apply migration fixes automatically (runtime subcommand)",
        )
        
        return parser.parse_args(args)
    
    def _build_config(self, args: argparse.Namespace) -> DoctorConfig:
        """Build DoctorConfig from parsed arguments."""
        return DoctorConfig(
            deep=args.deep,
            timeout=args.timeout,
            strict=args.strict,
            quiet=args.quiet,
            no_color=args.no_color,
            format="json" if args.json else args.format,
            output_path=args.output,
            only=[check.strip() for check in args.only.split(",")] if args.only else [],
            skip=[check.strip() for check in args.skip.split(",")] if args.skip else [],
            show_keys=args.show_keys,
            require_keys=args.require.split(",") if args.require else [],
            config_file=args.file,
            dsn=args.dsn,
            provider=args.provider,
            read_only=args.read_only,
            mock=args.mock and not args.live,
            live=args.live,
            model=args.model,
            budget_ms=args.budget_ms,
            top_n=args.top_n,
            fail_fast=args.fail_fast,
            list_tools=args.list_tools,
            all_checks=args.all_checks,
            missing_only=args.missing_only,
            name=args.name,
            category=args.category,
            path=args.path,
            save_report=args.save_report,
            team_file=args.team,
            workflow_file=args.workflow,
            fix=getattr(args, 'fix', False),
            execute=getattr(args, 'execute', False),
            no_backup=getattr(args, 'no_backup', False),
        )
    
    def _get_categories_for_subcommand(self, subcommand: Optional[str]) -> Optional[List[CheckCategory]]:
        """Get check categories for a subcommand."""
        category_map = {
            "env": [CheckCategory.ENVIRONMENT],
            "config": [CheckCategory.CONFIG],
            "tools": [CheckCategory.TOOLS],
            "bots": [CheckCategory.BOTS],
            "db": [CheckCategory.DATABASE],
            "mcp": [CheckCategory.MCP],
            "obs": [CheckCategory.OBSERVABILITY],
            "skills": [CheckCategory.SKILLS],
            "memory": [CheckCategory.MEMORY],
            "permissions": [CheckCategory.PERMISSIONS],
            "network": [CheckCategory.NETWORK],
            "performance": [CheckCategory.PERFORMANCE],
            "packaging": [CheckCategory.PACKAGING],
            "runtime": [CheckCategory.RUNTIME],
            "selftest": [CheckCategory.SELFTEST],
            "ci": None,  # CI runs all checks
        }
        return category_map.get(subcommand)
    
    def _run_fix_mode(self, config: DoctorConfig) -> int:
        """Remove the notes that earlier versions of ``doctor fix`` wrote into YAML files."""
        import glob
        import os
        import shutil

        if not config.quiet:
            print("🔧 PraisonAI Configuration Fix Tool")
            print("   Checking for notes left by earlier versions of 'doctor fix'...")

        if config.config_file:
            yaml_files = [config.config_file]
        else:
            yaml_files = sorted(glob.glob("*.yaml") + glob.glob("*.yml"))

        files_found = 0
        files_failed = 0

        for yaml_file in yaml_files:
            if not os.path.exists(yaml_file):
                continue

            try:
                # UTF-8, or else the platform's encoding, and written back the same way.
                # newline="" keeps the line endings of the file as they are.
                try:
                    encoding = "utf-8"
                    with open(yaml_file, "r", encoding=encoding, newline="") as f:
                        text = f.read()
                except UnicodeDecodeError:
                    encoding = "locale"
                    with open(yaml_file, "r", encoding=encoding, newline="") as f:
                        text = f.read()
                cleaned = _LEFTOVER_NOTES.sub("", text)
                if cleaned == text:
                    continue

                files_found += 1
                if not config.quiet:
                    print(f"⚠️  Found migration notes in: {yaml_file}")
                if not config.execute:
                    continue

                if not config.no_backup:
                    # An older backup may be the only copy that still has the
                    # comments of the original file, so never overwrite it.
                    backup_file = f"{yaml_file}.bak"
                    number = 0
                    while os.path.exists(backup_file):
                        number += 1
                        backup_file = f"{yaml_file}.bak.{number}"
                    shutil.copy2(yaml_file, backup_file)
                    if not config.quiet:
                        print(f"💾 Backup created: {backup_file}")

                with open(yaml_file, "w", encoding=encoding, newline="") as f:
                    f.write(cleaned)
                if not config.quiet:
                    print(f"✅ Removed the notes from: {yaml_file}")

            except Exception as e:
                files_failed += 1
                if not config.quiet:
                    print(f"❌ Error processing {yaml_file}: {e}")

        if not config.quiet:
            if files_found == 0 and files_failed == 0:
                print("✅ Nothing to fix.")
            elif files_found and not config.execute:
                print("\n💡 To remove them, run: praisonai doctor fix --execute")

        return 1 if files_failed > 0 else 0

    def execute(self, action: str, action_args: List[str], **kwargs) -> int:
        """
        Execute the doctor command.
        
        Args:
            action: The subcommand or empty string
            action_args: Additional arguments
            
        Returns:
            Exit code (0=pass, 1=fail, 2=error)
        """
        # Combine action and action_args for parsing
        all_args = [action] + action_args if action and action != "help" else action_args
        
        try:
            args = self._parse_args(all_args)
        except SystemExit as e:
            return e.code or 0  # 0: help was shown, 2: wrong arguments
        
        # Handle special flags
        if args.version:
            from . import __version__
            print(f"PraisonAI Doctor v{__version__}")
            return 0
        
        # Register all checks
        self._register_checks()
        
        if args.list_checks:
            registry = get_registry()
            print(registry.list_checks_text())
            return 0
        
        # Build config
        config = self._build_config(args)

        # A misspelled ID would run nothing and report success
        unknown = sorted({*config.only, *config.skip} - set(get_registry().get_check_ids()))
        if unknown:
            print(f"Unknown check ID: {', '.join(unknown)}. See 'praisonai doctor --list-checks'.", file=sys.stderr)
            return 2
        
        # Handle CI mode
        if args.subcommand == "ci":
            config.format = "json"
            config.no_color = True
            config.quiet = True
        
        # Handle fix mode
        if args.subcommand == "fix":
            return self._run_fix_mode(config)
        
        # Get categories for subcommand
        categories = self._get_categories_for_subcommand(args.subcommand)
        
        # Run doctor
        engine = DoctorEngine(config)
        report = engine.run(categories=categories)
        
        # Format output
        formatter = get_formatter(
            format_type=config.format,
            no_color=config.no_color,
            quiet=config.quiet,
            show_prefix_suffix=config.show_keys,
        )
        
        # Write output
        if config.output_path:
            with open(config.output_path, "w", encoding="utf-8") as f:
                formatter.write(report, f)
            if not config.quiet:
                print(f"Report written to: {config.output_path}")
        else:
            formatter.write(report, sys.stdout)
        
        return report.exit_code
    
    def run(self, args: List[str]) -> int:
        """
        Run the doctor command from CLI.
        
        Args:
            args: Command line arguments after 'doctor'
            
        Returns:
            Exit code
        """
        if not args:
            return self.execute("", [])
        
        action = args[0] if args else ""
        action_args = args[1:] if len(args) > 1 else []
        
        return self.execute(action, action_args)


def run_doctor(args: Optional[List[str]] = None) -> int:
    """
    Convenience function to run doctor from CLI.
    
    Args:
        args: Command line arguments (default: sys.argv[1:])
        
    Returns:
        Exit code
    """
    if args is None:
        args = sys.argv[1:]
    
    handler = DoctorHandler()
    return handler.run(args)
