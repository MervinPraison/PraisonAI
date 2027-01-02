"""
Recipe CLI Feature Handler

Provides CLI commands for recipe management and execution:
- list, search, info, validate, run
- init, test, pack, unpack
- export, replay
- serve

All commands use the canonical `praisonai recipe` prefix.
"""

import json
import sys
import os
import unicodedata
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Iterator, List, Optional


# Folders of a recipe directory that are made on this machine and not packed.
_UNPACKED_FOLDERS = {"__pycache__", "node_modules", "venv"}


def _is_folder_name(name: Any) -> bool:
    """Whether *name* is one visible folder; `recipe pack` allows spaces and any script."""
    if not isinstance(name, str) or not name.strip():
        return False
    # Some scripts need U+200C and U+200D, and any other space is as good as " ".
    shown = "".join(c for c in name if c not in "\u200c\u200d" and unicodedata.category(c) != "Zs")
    return (shown.isprintable() and not name.startswith(".")
            and PureWindowsPath(name).name == name)


def _bundle_files(root: Path) -> Iterator[Path]:
    """The files of a recipe directory that belong in a bundle.

    Hidden files, everything below a hidden folder (``.git``, ``.venv``) and
    the folders above stay out.
    """
    for path in root.rglob("*"):
        parts = path.relative_to(root).parts
        if any(part.startswith(".") for part in parts) or _UNPACKED_FOLDERS & {*parts[:-1]}:
            continue
        if path.is_file():
            yield path


class RecipeHandler:
    """
    CLI handler for recipe operations.
    
    Commands:
    - list: List available recipes
    - search: Search recipes by query
    - info: Show recipe details
    - validate: Validate a recipe
    - run: Run a recipe
    - init: Initialize a new recipe
    - test: Test a recipe
    - pack: Create a recipe bundle
    - unpack: Extract a recipe bundle
    - export: Export a run bundle
    - replay: Replay from a run bundle
    - serve: Start HTTP recipe runner
    """
    
    # Stable exit codes
    EXIT_SUCCESS = 0
    EXIT_GENERAL_ERROR = 1
    EXIT_VALIDATION_ERROR = 2
    EXIT_RUNTIME_ERROR = 3
    EXIT_POLICY_DENIED = 4
    EXIT_TIMEOUT = 5
    EXIT_MISSING_DEPS = 6
    EXIT_NOT_FOUND = 7
    
    def __init__(self):
        """Initialize the handler."""
        self._recipe_module = None
    
    @property
    def recipe(self):
        """Lazy load recipe module."""
        if self._recipe_module is None:
            from praisonai import recipe
            self._recipe_module = recipe
        return self._recipe_module
    
    def handle(self, args: List[str]) -> int:
        """
        Handle recipe subcommand.
        
        Args:
            args: Command arguments
            
        Returns:
            Exit code
        """
        if not args:
            self._print_help()
            return self.EXIT_SUCCESS
        
        command = args[0]
        remaining = args[1:]
        
        commands = {
            "list": self.cmd_list,
            "search": self.cmd_search,
            "info": self.cmd_info,
            "validate": self.cmd_validate,
            "run": self.cmd_run,
            "init": self.cmd_init,
            "install": self.cmd_install,
            "test": self.cmd_test,
            "pack": self.cmd_pack,
            "unpack": self.cmd_unpack,
            "export": self.cmd_export,
            "replay": self.cmd_replay,
            "serve": self.cmd_serve,
            "publish": self.cmd_publish,
            "pull": self.cmd_pull,
            "sbom": self.cmd_sbom,
            "audit": self.cmd_audit,
            "sign": self.cmd_sign,
            "verify": self.cmd_verify,
            "runs": self.cmd_runs,
            "policy": self.cmd_policy,
            "judge": self.cmd_judge,
            "apply": self.cmd_apply,
            "create": self.cmd_create,
            "optimize": self.cmd_optimize,
            "help": lambda _: self._print_help() or self.EXIT_SUCCESS,
            "--help": lambda _: self._print_help() or self.EXIT_SUCCESS,
            "-h": lambda _: self._print_help() or self.EXIT_SUCCESS,
        }
        
        if command in commands:
            return commands[command](remaining)
        else:
            self._print_error(f"Unknown command: {command}")
            self._print_help()
            return self.EXIT_GENERAL_ERROR
    
    def _print_help(self):
        """Print help message."""
        help_text = """
[bold cyan]PraisonAI Recipe[/bold cyan]

[bold]Usage:[/bold]
  praisonai recipe <command> [options]

[bold]Commands:[/bold]
  list              List available recipes
  search <query>    Search recipes by name or tags
  info <recipe>     Show recipe details and dependencies
  validate <recipe> Validate a recipe
  run <recipe>      Run a recipe
  init <name>       Initialize a new recipe project
  install <source>  Install a recipe from a bundle, folder, or URL
  test <recipe>     Run recipe tests
  pack <recipe>     Create a recipe bundle (.praison)
  unpack <bundle>   Extract a recipe bundle
  export <run_id>   Export a run bundle for replay
  replay <bundle>   Replay from a run bundle
  serve             Start HTTP recipe runner
  publish <bundle>  Publish recipe to registry
  pull <name>       Pull recipe from registry
  runs              List/manage run history
  judge <trace_id>  Judge a trace with LLM (--memory, --knowledge, --context)
  apply <plan>      Apply fixes from a judge plan
  create <goal>     Create recipe from natural language goal (auto-optimize)
  optimize <name>   Optimize existing recipe with judge feedback
  sbom <recipe>     Generate SBOM (Software Bill of Materials)
  audit <recipe>    Audit dependencies for vulnerabilities
  sign <bundle>     Sign a recipe bundle
  verify <bundle>   Verify bundle signature
  policy            Manage policy packs

[bold]Run Options:[/bold]
  --input, -i       Input JSON or file path
  --config, -c      Config JSON overrides
  --session, -s     Session ID for state grouping
  --output, -o      Output mode: silent, status, trace, verbose, debug, json
  --json            Output JSON (for parsing)
  --stream          Stream output events (SSE-like)
  --dry-run         Validate without executing
  --explain         Show execution plan
  --verbose, -v     Alias for --output verbose
  --timeout <sec>   Timeout in seconds (default: 300)
  --non-interactive Disable prompts (for CI)
  --export <path>   Export run bundle after execution
  --policy <file>   Policy file path
  --mode dev|prod   Execution mode (default: dev)

[bold]Serve Options:[/bold]
  --port <num>      Server port (default: 8765)
  --host <addr>     Server host (default: 127.0.0.1)
  --auth <type>     Auth type: none, api-key, jwt
  --reload          Enable hot reload (dev mode)

[bold]Exit Codes:[/bold]
  0  Success
  2  Validation error
  3  Runtime error
  4  Policy denied
  5  Timeout
  6  Missing dependencies
  7  Recipe not found

[bold]Examples:[/bold]
  praisonai recipe list
  praisonai recipe search video
  praisonai recipe info transcript-generator
  praisonai recipe validate support-reply
  praisonai recipe run support-reply --input '{"ticket_id": "T-123"}'
  praisonai recipe run transcript-generator ./audio.mp3 --json
  praisonai recipe init my-recipe
  praisonai recipe serve --port 8765
"""
        self._print_rich(help_text)
    
    def _print_rich(self, text: str):
        """Print with rich formatting if available."""
        try:
            from rich import print as rprint
            rprint(text)
        except ImportError:
            # Strip rich formatting
            import re
            plain = re.sub(r'\[/?[^\]]+\]', '', text)
            print(plain)
    
    def _print_error(self, message: str):
        """Print error message."""
        try:
            from rich import print as rprint
            from rich.markup import escape
            rprint(f"[red]Error: {escape(str(message))}[/red]")
        except ImportError:
            print(f"Error: {message}", file=sys.stderr)
    
    def _print_success(self, message: str):
        """Print success message."""
        try:
            from rich import print as rprint
            from rich.markup import escape
            rprint(f"[green]✓ {escape(str(message))}[/green]")
        except ImportError:
            print(f"✓ {message}")
    
    def _print_json(self, data: Any):
        """Print JSON output."""
        print(json.dumps(data, indent=2, default=str))
    
    def _parse_args(self, args: List[str], spec: Dict[str, Any]) -> Dict[str, Any]:
        """Parse command arguments based on spec."""
        from ._argspec import parse_spec_args
        return parse_spec_args(args, spec)
    
    def _parse_agents_spec(self, spec_str: str) -> Dict[str, Dict[str, Any]]:
        """Parse agents specification string.
        
        Format: name:role=X,goal=Y;name2:role=Z,goal=W
        
        Returns:
            Dict of agent_name -> {role, goal, backstory}
        """
        if not spec_str or not spec_str.strip():
            return {}
        
        agents = {}
        for agent_spec in spec_str.split(";"):
            agent_spec = agent_spec.strip()
            if not agent_spec or ":" not in agent_spec:
                continue
            
            parts = agent_spec.split(":", 1)
            agent_name = parts[0].strip()
            
            agent_config = {}
            if len(parts) > 1:
                for prop in parts[1].split(","):
                    if "=" in prop:
                        key, value = prop.split("=", 1)
                        agent_config[key.strip()] = value.strip()
            
            agents[agent_name] = agent_config
        
        return agents
    
    def _parse_tools_spec(self, spec_str: str) -> Dict[str, List[str]]:
        """Parse tools specification string.
        
        Format: agent:tool1,tool2;agent2:tool3,tool4
        
        Returns:
            Dict of agent_name -> [tool1, tool2, ...]
        """
        if not spec_str or not spec_str.strip():
            return {}
        
        tools = {}
        for tool_spec in spec_str.split(";"):
            tool_spec = tool_spec.strip()
            if not tool_spec or ":" not in tool_spec:
                continue
            
            parts = tool_spec.split(":", 1)
            agent_name = parts[0].strip()
            
            if len(parts) > 1:
                tool_list = [t.strip() for t in parts[1].split(",") if t.strip()]
                tools[agent_name] = tool_list
        
        return tools
    
    def _parse_agent_types_spec(self, spec_str: str) -> Dict[str, str]:
        """Parse agent types specification string.
        
        Format: agent:image;agent2:audio
        
        Returns:
            Dict of agent_name -> type
        """
        if not spec_str or not spec_str.strip():
            return {}
        
        agent_types = {}
        for type_spec in spec_str.split(";"):
            type_spec = type_spec.strip()
            if not type_spec or ":" not in type_spec:
                continue
            
            parts = type_spec.split(":", 1)
            agent_name = parts[0].strip()
            
            if len(parts) > 1:
                agent_types[agent_name] = parts[1].strip()
        
        return agent_types
    
    def cmd_list(self, args: List[str]) -> int:
        """List available recipes."""
        spec = {
            "source": {"default": None},
            "tags": {"default": None},
            "registry": {"default": None},
            "token": {"default": None},
            "json": {"flag": True, "default": False},
            "offline": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        try:
            # If registry URL provided, list from that registry
            if parsed["registry"]:
                from praisonai.recipe.registry import get_registry
                import os
                registry = get_registry(
                    registry=parsed["registry"],
                    token=parsed["token"] or os.environ.get("PRAISONAI_REGISTRY_TOKEN")
                )
                result = registry.list_recipes(
                    tags=parsed["tags"].split(",") if parsed["tags"] else None
                )
                recipes = result.get("recipes", []) if isinstance(result, dict) else result
                
                if parsed["json"]:
                    self._print_json(recipes)
                    return self.EXIT_SUCCESS
                
                if not recipes:
                    print("No recipes found in registry.")
                    return self.EXIT_SUCCESS
                
                try:
                    from rich.console import Console
                    from rich.table import Table
                    
                    console = Console()
                    table = Table(title=f"Recipes from {parsed['registry']}")
                    table.add_column("Name", style="cyan")
                    table.add_column("Version", style="green")
                    table.add_column("Description")
                    table.add_column("Tags", style="yellow")
                    
                    for r in recipes:
                        table.add_row(
                            r.get("name", ""),
                            r.get("version", ""),
                            (r.get("description", "")[:50] + "...") if len(r.get("description", "")) > 50 else r.get("description", ""),
                            ", ".join(r.get("tags", [])[:3]),
                        )
                    
                    console.print(table)
                except ImportError:
                    for r in recipes:
                        print(f"{r.get('name')} ({r.get('version')}): {r.get('description', '')}")
                
                return self.EXIT_SUCCESS
            
            # Default: list local recipes
            recipes = self.recipe.list_recipes(
                source_filter=parsed["source"],
                tags=parsed["tags"].split(",") if parsed["tags"] else None,
                offline=parsed["offline"],
            )
            
            if parsed["json"]:
                self._print_json([r.to_dict() for r in recipes])
                return self.EXIT_SUCCESS
            
            if not recipes:
                print("No recipes found.")
                return self.EXIT_SUCCESS
            
            try:
                from rich.console import Console
                from rich.table import Table
                
                console = Console()
                table = Table(title="Available Recipes")
                table.add_column("Name", style="cyan")
                table.add_column("Version", style="green")
                table.add_column("Description")
                table.add_column("Tags", style="yellow")
                
                for r in recipes:
                    desc = r.description or ""
                    table.add_row(
                        r.name,
                        r.version or "",
                        desc[:50] + "..." if len(desc) > 50 else desc,
                        ", ".join(r.tags[:3]) if r.tags else "",
                    )
                
                console.print(table)
            except ImportError:
                for r in recipes:
                    print(f"{r.name} ({r.version}): {r.description}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_search(self, args: List[str]) -> int:
        """Search recipes by query."""
        spec = {
            "query": {"positional": True, "default": ""},
            "registry": {"default": None},
            "token": {"default": None},
            "json": {"flag": True, "default": False},
            "offline": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["query"]:
            self._print_error("Search query required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            # If registry URL provided, search that registry
            if parsed["registry"]:
                from praisonai.recipe.registry import get_registry
                import os
                registry = get_registry(
                    registry=parsed["registry"],
                    token=parsed["token"] or os.environ.get("PRAISONAI_REGISTRY_TOKEN")
                )
                result = registry.search(parsed["query"])
                matches = result.get("results", []) if isinstance(result, dict) else result
                
                if parsed["json"]:
                    self._print_json(matches)
                    return self.EXIT_SUCCESS
                
                if not matches:
                    print(f"No recipes found matching '{parsed['query']}' in registry")
                    return self.EXIT_SUCCESS
                
                print(f"Found {len(matches)} recipe(s) matching '{parsed['query']}':")
                for r in matches:
                    print(f"  {r.get('name')}: {r.get('description', '')}")
                
                return self.EXIT_SUCCESS
            
            # Default: search local recipes
            recipes = self.recipe.list_recipes(offline=parsed["offline"])
            query = parsed["query"].lower()
            
            # Filter by query
            matches = []
            for r in recipes:
                if (query in r.name.lower() or 
                    query in r.description.lower() or
                    any(query in t.lower() for t in r.tags)):
                    matches.append(r)
            
            if parsed["json"]:
                self._print_json([r.to_dict() for r in matches])
                return self.EXIT_SUCCESS
            
            if not matches:
                print(f"No recipes found matching '{parsed['query']}'")
                return self.EXIT_SUCCESS
            
            print(f"Found {len(matches)} recipe(s) matching '{parsed['query']}':")
            for r in matches:
                print(f"  {r.name}: {r.description}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_info(self, args: List[str]) -> int:
        """Show recipe details."""
        spec = {
            "recipe": {"positional": True, "default": ""},
            "json": {"flag": True, "default": False},
            "offline": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["recipe"]:
            self._print_error("Recipe name required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            info = self.recipe.describe(parsed["recipe"], offline=parsed["offline"])
            
            if info is None:
                self._print_error(f"Recipe not found: {parsed['recipe']}")
                return self.EXIT_NOT_FOUND
            
            if parsed["json"]:
                self._print_json(info.to_dict())
                return self.EXIT_SUCCESS
            
            self._print_rich(f"\n[bold cyan]{info.name}[/bold cyan] v{info.version}")
            if info.description:
                print(f"\n{info.description}")
            
            if info.author:
                print(f"\nAuthor: {info.author}")
            if info.license:
                print(f"License: {info.license}")
            if info.tags:
                print(f"Tags: {', '.join(info.tags)}")
            
            # Dependencies
            print("\n[bold]Dependencies:[/bold]")
            pkgs = info.get_required_packages()
            if pkgs:
                print(f"  Packages: {', '.join(pkgs)}")
            env = info.get_required_env()
            if env:
                print(f"  Env vars: {', '.join(env)}")
            ext = info.get_external_deps()
            if ext:
                names = [e.get("name", e) if isinstance(e, dict) else e for e in ext]
                print(f"  External: {', '.join(names)}")
            
            # Tool permissions
            allowed = info.get_allowed_tools()
            denied = info.get_denied_tools()
            if allowed or denied:
                print("\n[bold]Tool Permissions:[/bold]")
                if allowed:
                    print(f"  Allow: {', '.join(allowed)}")
                if denied:
                    print(f"  Deny: {', '.join(denied)}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_validate(self, args: List[str]) -> int:
        """Validate a recipe."""
        spec = {
            "recipe": {"positional": True, "default": ""},
            "json": {"flag": True, "default": False},
            "offline": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["recipe"]:
            self._print_error("Recipe name required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            result = self.recipe.validate(parsed["recipe"], offline=parsed["offline"])
            
            if parsed["json"]:
                self._print_json(result.to_dict())
                return self.EXIT_SUCCESS if result.valid else self.EXIT_VALIDATION_ERROR
            
            if result.valid:
                self._print_success(f"Recipe '{result.recipe}' is valid")
            else:
                self._print_error(f"Recipe '{result.recipe}' validation failed")
            
            if result.errors:
                print("\nErrors:")
                for err in result.errors:
                    print(f"  ✗ {err}")
            
            if result.warnings:
                print("\nWarnings:")
                for warn in result.warnings:
                    print(f"  ⚠ {warn}")
            
            # Show dependency status
            deps = result.dependencies
            if deps:
                print("\nDependencies:")
                for pkg in deps.get("packages", []):
                    status = "✓" if pkg["available"] else "✗"
                    print(f"  {status} {pkg['name']}")
                for env in deps.get("env", []):
                    status = "✓" if env["available"] else "✗"
                    print(f"  {status} ${env['name']}")
            
            return self.EXIT_SUCCESS if result.valid else self.EXIT_VALIDATION_ERROR
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_run(self, args: List[str]) -> int:
        """Run a recipe."""
        spec = {
            "recipe": {"positional": True, "default": ""},
            "positional_input": {"positional": True, "default": None},
            "input": {"short": "-i", "default": None},
            "model": {"short": "-m", "default": None},
            "config": {"short": "-c", "default": None},
            "session": {"short": "-s", "default": None},
            "var": {"multi": True},  # --var key=value, can be used multiple times
            "json": {"flag": True, "default": False},
            "stream": {"flag": True, "default": False},
            "background": {"flag": True, "default": False},
            "dry_run": {"flag": True, "default": False},
            "explain": {"flag": True, "default": False},
            "verbose": {"short": "-v", "flag": True, "default": False},
            "output": {"short": "-o", "default": None},  # Output mode: silent, status, trace, verbose, debug
            "timeout": {"default": "300"},
            "non_interactive": {"flag": True, "default": False},
            "export": {"default": None},
            "policy": {"default": None},
            "mode": {"default": "dev"},
            "offline": {"flag": True, "default": False},
            "force": {"flag": True, "default": False},
            "allow_dangerous_tools": {"flag": True, "default": False},
            "save": {"flag": True, "default": False},  # Save replay trace
            "name": {"short": "-n", "default": None},  # Custom trace name
            "debug": {"flag": True, "default": False},  # Debug mode
            "profile": {"flag": True, "default": False},  # Profiling mode
            "deep_profile": {"flag": True, "default": False},  # Deep profiling mode
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["recipe"]:
            self._print_error("Recipe name required")
            return self.EXIT_VALIDATION_ERROR
        
        # Parse input
        input_data = {}
        if parsed["input"]:
            if parsed["input"].startswith("{"):
                try:
                    input_data = json.loads(parsed["input"])
                except json.JSONDecodeError:
                    self._print_error("Invalid JSON input")
                    return self.EXIT_VALIDATION_ERROR
            elif os.path.isfile(parsed["input"]):
                input_data = {"input": parsed["input"]}
            else:
                input_data = {"input": parsed["input"]}
        elif parsed["positional_input"] is not None:
            input_data = {"input": parsed["positional_input"]}
        
        # Merge --var key=value pairs into input_data (variables)
        if parsed.get("var"):
            for v in parsed["var"]:
                if "=" in v:
                    key, value = v.split("=", 1)
                    input_data[key] = value
        
        # Parse config
        config = {}
        if parsed["config"]:
            try:
                config = json.loads(parsed["config"])
            except json.JSONDecodeError:
                self._print_error("Invalid JSON config")
                return self.EXIT_VALIDATION_ERROR
        
        # Reject incompatible --background + --explain/--dry-run combination
        if parsed["background"] and (parsed["dry_run"] or parsed["explain"]):
            msg = "--background cannot be combined with --dry-run or --explain"
            if parsed["json"]:
                self._print_json({"ok": False, "error": msg})
            else:
                self._print_error(msg)
            return self.EXIT_VALIDATION_ERROR

        try:
            timeout_sec = int(parsed["timeout"])
            if timeout_sec < 1:
                raise ValueError("timeout must be >= 1")
        except ValueError:
            msg = f"Invalid --timeout value: {parsed['timeout']!r} (must be a positive integer)"
            if parsed["json"]:
                self._print_json({"ok": False, "error": msg})
            else:
                self._print_error(msg)
            return self.EXIT_VALIDATION_ERROR

        # Build options
        # Map --verbose to --output verbose for backward compatibility
        output_mode = parsed.get("output")
        if not output_mode and parsed.get("verbose"):
            output_mode = "verbose"
        
        options = {
            "dry_run": parsed["dry_run"] or parsed["explain"],
            "verbose": parsed["verbose"],
            "output": output_mode,
            "timeout_sec": timeout_sec,
            "non_interactive": parsed["non_interactive"],
            "mode": parsed["mode"],
            "policy": parsed.get("policy"),
            "offline": parsed["offline"],
            "force": parsed["force"],
            "allow_dangerous_tools": parsed["allow_dangerous_tools"],
            "save_replay": parsed["save"],  # Save replay trace for debugging
            "trace_name": parsed.get("name"),  # Custom trace name (overwrites if exists)
            "debug": parsed.get("debug", False),  # Debug mode
            "profile": parsed.get("profile", False),  # Profiling mode
            "deep_profile": parsed.get("deep_profile", False),  # Deep profiling mode
        }
        
        try:
            # Background execution mode
            if parsed["background"]:
                return self._run_background(
                    parsed["recipe"], input_data, config,
                    parsed["session"], options, parsed["json"]
                )
            
            if parsed["stream"]:
                return self._run_stream(
                    parsed["recipe"], input_data, config,
                    parsed["session"], options, parsed["json"], parsed["export"]
                )
            
            result = self.recipe.run(
                parsed["recipe"],
                input=input_data,
                config=config,
                session_id=parsed["session"],
                options=options,
            )
            
            # Before the output, so that --json prints one document also when this fails
            export_error = None
            if parsed["export"] and result.ok:
                export_error = self._export_run(result, parsed["export"], input_data, config)
            
            # Output
            if parsed["json"]:
                document = result.to_dict()
                if export_error:
                    document["export_error"] = export_error
                self._print_json(document)
            else:
                if result.ok:
                    self._print_success(f"Recipe '{result.recipe}' completed successfully")
                    print(f"  Run ID: {result.run_id}")
                    print(f"  Duration: {result.metrics.get('duration_sec', 0):.2f}s")
                    if result.output:
                        print("\nOutput:")
                        if isinstance(result.output, dict):
                            for k, v in result.output.items():
                                print(f"  {k}: {v}")
                        else:
                            print(f"  {result.output}")
                else:
                    self._print_error(f"Recipe '{result.recipe}' failed")
                    print(f"  Status: {result.status}")
                    print(f"  Error: {result.error}")
            
            if parsed["export"] and result.ok:
                if export_error:
                    if not parsed["json"]:
                        self._print_error(export_error)
                    return self.EXIT_RUNTIME_ERROR
                if not parsed["json"]:
                    self._print_success(f"Run exported to {parsed['export']}")
            
            return result.to_exit_code()
            
        except Exception as e:
            if parsed["json"]:
                self._print_json({"ok": False, "error": str(e)})
            else:
                self._print_error(str(e))
            return self.EXIT_RUNTIME_ERROR
    
    def _run_background(
        self,
        recipe_name: str,
        input_data: Dict[str, Any],
        config: Dict[str, Any],
        session_id: Optional[str],
        options: Dict[str, Any],
        json_output: bool,
    ) -> int:
        """Run recipe as a background task."""
        try:
            from praisonai.recipe.core import _load_runtime_policy
            from praisonai.recipe.exceptions import RecipePolicyError
            from praisonai.recipe.operations import run_background

            # Fail closed on unreadable/invalid --policy or --mode before spawning background work.
            _load_runtime_policy(options, name=recipe_name)

            task = run_background(
                recipe_name,
                input=input_data or None,
                config=config or None,
                session_id=session_id,
                timeout_sec=options.get('timeout_sec', 300),
                options=options,
            )
            
            if json_output:
                self._print_json({
                    "ok": True,
                    "task_id": task.task_id,
                    "recipe": task.recipe_name,
                    "session_id": task.session_id,
                    "message": "Task submitted to background"
                })
            else:
                self._print_success(f"Recipe '{recipe_name}' submitted to background")
                print(f"  Task ID: {task.task_id}")
                print(f"  Session: {task.session_id}")
                print(f"\nCheck status with: praisonai background status {task.task_id}")
            
            return self.EXIT_SUCCESS

        except RecipePolicyError as e:
            if json_output:
                self._print_json({"ok": False, "error": str(e)})
            else:
                self._print_error(str(e))
            return self.EXIT_POLICY_DENIED
        except Exception as e:
            if json_output:
                self._print_json({"ok": False, "error": str(e)})
            else:
                self._print_error(f"Failed to submit background task: {e}")
            return self.EXIT_RUNTIME_ERROR
    
    def _run_stream(
        self,
        recipe_name: str,
        input_data: Dict[str, Any],
        config: Dict[str, Any],
        session_id: Optional[str],
        options: Dict[str, Any],
        json_output: bool,
        export: Optional[str] = None,
    ) -> int:
        """Run recipe with streaming output."""
        run = {}
        try:
            for event in self.recipe.run_stream(
                recipe_name,
                input=input_data,
                config=config,
                session_id=session_id,
                options=options,
            ):
                run.update(event.data)
                if json_output:
                    print(event.to_sse(), end="", flush=True)
                else:
                    if event.event_type == "started":
                        print(f"Started: {event.data.get('run_id')}")
                    elif event.event_type == "progress":
                        print(f"  [{event.data.get('step')}] {event.data.get('message', '')}")
                    elif event.event_type == "output":
                        print(f"Output: {event.data.get('output')}")
                    elif event.event_type == "completed":
                        status = event.data.get("status", "unknown")
                        duration = event.data.get("duration_sec", 0)
                        print(f"Completed: {status} ({duration:.2f}s)")
                    elif event.event_type == "error":
                        print(f"Error: {event.data.get('message')}")
                        return self.EXIT_RUNTIME_ERROR
            
            if export and "output" in run and "status" in run:  # it has run to its end
                from praisonai.recipe.models import RecipeResult
                
                result = RecipeResult(
                    run_id=run["run_id"], recipe=run["recipe"], version=run["version"],
                    status=run["status"], output=run["output"],
                    metrics={"duration_sec": run["duration_sec"]},
                    trace={key: run[key] for key in ("run_id", "trace_id", "session_id")},
                )
                export_error = self._export_run(result, export, input_data, config)
                if export_error:
                    print(f"Error: {export_error}", file=sys.stderr)  # stdout may hold the events
                    return self.EXIT_RUNTIME_ERROR
                if not json_output:
                    self._print_success(f"Run exported to {export}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_RUNTIME_ERROR
    
    def _export_run(
        self, result, path: str, input_data: Dict[str, Any], config: Dict[str, Any]
    ) -> Optional[str]:
        """Export a run to a bundle that ``recipe replay`` can start again.
        
        Returns the error message when the file cannot be written: the run is done by then.
        """
        import json
        
        bundle = {
            "run_id": result.run_id,
            "recipe": result.recipe,
            "version": result.version,
            "status": result.status,
            "input": input_data,
            "config": config,
            "output": result.output,
            "metrics": result.metrics,
            "trace": result.trace,
            "exported_at": self._get_timestamp(),
        }
        
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(bundle, f, indent=2, default=str)
        except (OSError, TypeError, ValueError) as e:
            return f"Cannot export the run to {path}: {e}"
        return None
    
    def _get_timestamp(self) -> str:
        """Get current timestamp."""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()
    
    def cmd_init(self, args: List[str]) -> int:
        """Initialize a new recipe project."""
        spec = {
            "name": {"positional": True, "default": ""},
            "template": {"short": "-t", "default": None},
            "output": {"short": "-o", "default": "."},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["name"]:
            self._print_error("Recipe name required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            output_dir = Path(parsed["output"]) / parsed["name"]
            existing = [
                name for name in ("agents.yaml", "tools.py", "README.md", ".env.example")
                if (output_dir / name).exists()
            ]
            if existing:
                self._print_error(f"{output_dir} already has {', '.join(existing)}. Choose another name or --output.")
                return self.EXIT_VALIDATION_ERROR
            if parsed["template"]:
                template_dir = self._resolve_recipe_dir(parsed["template"])
                if template_dir is None:
                    self._print_error(f"Template not found: {parsed['template']}")
                    return self.EXIT_NOT_FOUND
                try:
                    self._copy_recipe_files(template_dir, output_dir)
                except ValueError as e:
                    self._print_error(str(e))
                    return self.EXIT_VALIDATION_ERROR
                agents_path = output_dir / "agents.yaml"
                if agents_path.exists():
                    self._update_recipe_metadata_name(agents_path, parsed["name"])
                self._print_success(f"Recipe '{parsed['name']}' initialized from '{parsed['template']}' at {output_dir}")
                print("\nNext steps:")
                folder = output_dir if output_dir.is_absolute() else f"./{output_dir}"
                print(f"  1. Edit agents.yaml and tools.py in {folder}")
                print(f"  2. praisonai recipe validate {folder}")
                print(f"  3. praisonai recipe run {folder} --input 'test'")
                return self.EXIT_SUCCESS

            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Create agents.yaml with metadata block (simplified 2-file structure)
            agents_yaml = f'''# Recipe metadata (optional, for registry/sharing)
metadata:
  name: {parsed["name"]}
  version: "1.0.0"
  description: |
    Description of your recipe.
  author: your-name
  license: Apache-2.0
  tags:
    - example
  requires:
    env:
      - OPENAI_API_KEY

framework: praisonai
topic: ""

agents:
  assistant:
    role: AI Assistant
    goal: Complete the task
    backstory: You are a helpful AI assistant.
    tools:
      - read_file
      - write_file

steps:
  - agent: assistant
    action: "Process the input: {{{{input}}}}"
    expected_output: Processed result
'''
            (output_dir / "agents.yaml").write_text(agents_yaml, encoding="utf-8")
            
            # Create tools.py
            tools_py = '''"""Custom tools for this recipe."""

# Define your custom tools here
# Example:
# def my_custom_tool(query: str) -> str:
#     """A custom tool."""
#     return f"Result: {query}"

# Dynamic variables can also be defined here
# CUSTOM_VAR = "value"
'''
            (output_dir / "tools.py").write_text(tools_py)
            
            # Create README.md
            readme = f'''# {parsed["name"]}

A PraisonAI recipe.

## Usage

```bash
praisonai recipe run {parsed["name"]} --input "your input"
```

## Configuration

See agents.yaml for configuration options (metadata block for registry info).
'''
            (output_dir / "README.md").write_text(readme)
            
            # Create .env.example
            env_example = '''# Required environment variables
OPENAI_API_KEY=your-api-key
'''
            (output_dir / ".env.example").write_text(env_example)
            
            self._print_success(f"Recipe '{parsed['name']}' initialized at {output_dir}")
            print("\nNext steps:")
            folder = output_dir if output_dir.is_absolute() else f"./{output_dir}"
            print(f"  1. Edit agents.yaml and tools.py in {folder}")
            print(f"  2. praisonai recipe validate {folder}")
            print(f"  3. praisonai recipe run {folder} --input 'test'")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_test(self, args: List[str]) -> int:
        """Run recipe tests."""
        spec = {
            "recipe": {"positional": True, "default": ""},
            "json": {"flag": True, "default": False},
            "verbose": {"short": "-v", "flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["recipe"]:
            self._print_error("Recipe name required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            # First validate
            result = self.recipe.validate(parsed["recipe"])
            
            if not result.valid:
                if parsed["json"]:
                    self._print_json({"ok": False, "errors": result.errors})
                else:
                    self._print_error("Recipe validation failed")
                    for err in result.errors:
                        print(f"  ✗ {err}")
                return self.EXIT_VALIDATION_ERROR
            
            # Run dry-run test
            run_result = self.recipe.run(
                parsed["recipe"],
                input={},
                options={"dry_run": True, "verbose": parsed["verbose"]},
            )
            
            if parsed["json"]:
                self._print_json({
                    "ok": run_result.ok,
                    "validation": result.to_dict(),
                    "dry_run": run_result.to_dict(),
                })
            else:
                self._print_success(f"Recipe '{parsed['recipe']}' tests passed")
                print("  ✓ Validation passed")
                print("  ✓ Dry run passed")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            if parsed["json"]:
                self._print_json({"ok": False, "error": str(e)})
            else:
                self._print_error(str(e))
            return self.EXIT_RUNTIME_ERROR
    
    def cmd_pack(self, args: List[str]) -> int:
        """Create a recipe bundle."""
        spec = {
            "recipe": {"positional": True, "default": ""},
            "output": {"short": "-o", "default": None},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["recipe"]:
            self._print_error("Recipe name required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            import tarfile
            import hashlib
            
            info = self.recipe.describe(parsed["recipe"])
            if info is None:
                self._print_error(f"Recipe not found: {parsed['recipe']}")
                return self.EXIT_NOT_FOUND
            
            if not info.path:
                self._print_error("Recipe path not available")
                return self.EXIT_GENERAL_ERROR
            
            recipe_dir = Path(info.path)
            output_name = parsed["output"] or f"{info.name}-{info.version}.praison"
            
            # Create tarball
            with tarfile.open(output_name, "w:gz") as tar:
                # Add manifest
                manifest = {
                    "name": info.name,
                    "version": info.version,
                    "created_at": self._get_timestamp(),
                    "files": [],
                }
                
                for file_path in _bundle_files(recipe_dir):
                    rel_path = file_path.relative_to(recipe_dir)
                    tar.add(file_path, arcname=str(rel_path))
                        
                    # Calculate checksum
                    with open(file_path, "rb") as f:
                        checksum = hashlib.sha256(f.read()).hexdigest()
                    manifest["files"].append({
                        "path": str(rel_path),
                        "checksum": checksum,
                    })
                
                # Add manifest
                import io
                manifest_bytes = json.dumps(manifest, indent=2).encode()
                manifest_info = tarfile.TarInfo(name="manifest.json")
                manifest_info.size = len(manifest_bytes)
                tar.addfile(manifest_info, io.BytesIO(manifest_bytes))
            
            if parsed["json"]:
                self._print_json({
                    "ok": True,
                    "bundle": output_name,
                    "recipe": info.name,
                    "version": info.version,
                })
            else:
                self._print_success(f"Bundle created: {output_name}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def _resolve_recipe_dir(self, ref: str) -> Optional[Path]:
        """Resolve a recipe directory from a local path or installed recipe name."""
        candidate = Path(ref).expanduser()
        if candidate.is_dir() and (
            (candidate / "agents.yaml").exists() or (candidate / "TEMPLATE.yaml").exists()
        ):
            return candidate
        info = self.recipe.describe(ref)
        if info and info.path:
            info_path = Path(info.path)
            if info_path.is_dir():
                return info_path
        return None

    def _copy_recipe_files(self, src_dir: Path, dst_dir: Path) -> None:
        """Copy non-hidden, non-generated files from ``src_dir`` into ``dst_dir``."""
        import shutil

        src_resolved = src_dir.resolve()
        dst_resolved = dst_dir.resolve()
        if src_resolved == dst_resolved:
            return
        if dst_resolved.is_relative_to(src_resolved):
            raise ValueError(
                f"Destination directory '{dst_dir}' cannot be inside source directory '{src_dir}'"
            )
        files = list(_bundle_files(src_dir))
        dst_dir.mkdir(parents=True, exist_ok=True)
        for file_path in files:
            rel = file_path.relative_to(src_dir)
            target = dst_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file_path, target)

    def _resolve_template_name(self, recipe_dir: Path, source: str, cached: Any = None) -> str:
        """Derive a recipe's logical name from its template metadata rather than cache ref dir."""
        import yaml
        from praisonaiagents.utils.text_file import open_text

        for filename in ("TEMPLATE.yaml", "agents.yaml"):
            meta_file = recipe_dir / filename
            if meta_file.is_file():
                try:
                    with open_text(meta_file) as f:
                        data = yaml.safe_load(f)
                except (OSError, yaml.YAMLError):
                    data = None
                if isinstance(data, dict):
                    meta = data.get("metadata")
                    if isinstance(meta, dict) and isinstance(meta.get("name"), str) and meta["name"].strip():
                        return meta["name"].strip()
                    if isinstance(data.get("name"), str) and data["name"].strip():
                        return data["name"].strip()

        cached_cfg = getattr(cached, "config", None)
        if isinstance(cached_cfg, dict):
            cfg_name = cached_cfg.get("name")
            if isinstance(cfg_name, str) and cfg_name.strip():
                return cfg_name.strip()

        try:
            from praisonai.templates.resolver import TemplateResolver

            resolved = TemplateResolver.resolve(source)
            if resolved.path:
                seg = Path(resolved.path.rstrip("/")).name
                if seg.endswith((".yaml", ".yml")):
                    seg = Path(seg).stem
                if seg:
                    return seg
        except (ImportError, ValueError, TypeError, AttributeError):
            return recipe_dir.name

        return recipe_dir.name

    def _update_recipe_metadata_name(self, agents_path: Path, new_name: str) -> None:
        """Update ``metadata.name`` in an initialized ``agents.yaml`` when present."""
        import yaml
        from praisonaiagents.utils.text_file import open_text

        try:
            with open_text(agents_path) as f:
                data = yaml.safe_load(f)
        except Exception:
            return
        if isinstance(data, dict) and isinstance(data.get("metadata"), dict):
            data["metadata"]["name"] = new_name
            agents_path.write_text(
                yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )

    def _extract_bundle(self, bundle_path: Path, output_dir: Path):
        """Extract a ``.praison`` / tar bundle safely into ``output_dir/<name>``.

        Returns ``(recipe_name, recipe_dir, error_message)``.
        """
        import tarfile
        from praisonai.recipe.registry import _safe_extractall

        with tarfile.open(bundle_path, "r:*") as tar:
            try:
                manifest_file = tar.extractfile("manifest.json")
                if manifest_file:
                    manifest = json.load(manifest_file)
                    recipe_name = manifest.get("name", "recipe")
                else:
                    recipe_name = bundle_path.stem.split("-")[0]
            except Exception:
                recipe_name = bundle_path.stem.split("-")[0]

            if not _is_folder_name(recipe_name):
                return (
                    None,
                    None,
                    f"Invalid recipe name in bundle: {recipe_name!r}. "
                    "It must be the name of one folder that is not hidden.",
                )

            recipe_dir = output_dir / recipe_name
            recipe_dir.mkdir(parents=True, exist_ok=True)
            _safe_extractall(tar, recipe_dir)
            return recipe_name, recipe_dir, None

    def cmd_install(self, args: List[str]) -> int:
        """Install a recipe from a local bundle, directory, or remote URI."""
        spec = {
            "source": {"positional": True, "default": ""},
            "output": {"short": "-o", "default": None},
            "offline": {"flag": True, "default": False},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)

        source = parsed["source"]
        if not source:
            self._print_error("Recipe source required")
            return self.EXIT_VALIDATION_ERROR

        try:
            import tarfile

            source_path = Path(source).expanduser()
            default_recipes_dir = Path.home() / ".praison" / "recipes"
            dest_root = Path(parsed["output"]).expanduser() if parsed["output"] else default_recipes_dir

            if source_path.is_file() and tarfile.is_tarfile(source_path):
                recipe_name, recipe_dir, err = self._extract_bundle(source_path, dest_root)
                if err:
                    self._print_error(err)
                    return self.EXIT_VALIDATION_ERROR
            elif source_path.is_dir():
                if not (
                    (source_path / "agents.yaml").exists()
                    or (source_path / "TEMPLATE.yaml").exists()
                ):
                    self._print_error(
                        f"Not a valid recipe directory (missing agents.yaml or TEMPLATE.yaml): {source}"
                    )
                    return self.EXIT_VALIDATION_ERROR
                recipe_name = source_path.resolve().name
                if not _is_folder_name(recipe_name):
                    self._print_error(
                        f"Invalid recipe directory name: {recipe_name!r}. "
                        "It must be the name of one folder that is not hidden."
                    )
                    return self.EXIT_VALIDATION_ERROR
                recipe_dir = dest_root / recipe_name
                self._copy_recipe_files(source_path, recipe_dir)
            else:
                from praisonai.templates import install_template

                cached = install_template(source, offline=parsed["offline"])
                recipe_dir = Path(cached.path)
                recipe_name = self._resolve_template_name(recipe_dir, source, cached=cached)
                if parsed["output"]:
                    if not _is_folder_name(recipe_name):
                        self._print_error(
                            f"Invalid recipe name: {recipe_name!r}. "
                            "It must be the name of one folder that is not hidden."
                        )
                        return self.EXIT_VALIDATION_ERROR
                    target_dir = dest_root / recipe_name
                    self._copy_recipe_files(recipe_dir, target_dir)
                    recipe_dir = target_dir

            if parsed["json"]:
                self._print_json({
                    "ok": True,
                    "recipe": recipe_name,
                    "path": str(recipe_dir),
                })
            else:
                self._print_success(f"Recipe '{recipe_name}' installed to {recipe_dir}")

            return self.EXIT_SUCCESS

        except ValueError as e:
            self._print_error(str(e))
            return self.EXIT_NOT_FOUND if "not found" in str(e).lower() else self.EXIT_VALIDATION_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR

    def cmd_unpack(self, args: List[str]) -> int:
        """Extract a recipe bundle."""
        spec = {
            "bundle": {"positional": True, "default": ""},
            "output": {"short": "-o", "default": "."},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["bundle"]:
            self._print_error("Bundle path required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            bundle_path = Path(parsed["bundle"])
            if not bundle_path.exists():
                self._print_error(f"Bundle not found: {parsed['bundle']}")
                return self.EXIT_NOT_FOUND
            
            output_dir = Path(parsed["output"])
            recipe_name, recipe_dir, err = self._extract_bundle(bundle_path, output_dir)
            if err:
                self._print_error(err)
                return self.EXIT_VALIDATION_ERROR
            
            if parsed["json"]:
                self._print_json({
                    "ok": True,
                    "recipe": recipe_name,
                    "path": str(recipe_dir),
                })
            else:
                self._print_success(f"Bundle extracted to {recipe_dir}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_export(self, args: List[str]) -> int:
        """Export a run bundle."""
        spec = {
            "run_id": {"positional": True, "default": ""},
            "output": {"short": "-o", "default": None},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["run_id"]:
            self._print_error("Run ID required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            from praisonai.recipe.history import get_history
            
            history = get_history()
            output_path = history.export(
                run_id=parsed["run_id"],
                output_path=Path(parsed["output"]) if parsed["output"] else None,
            )
            
            if parsed["json"]:
                self._print_json({"ok": True, "path": str(output_path)})
            else:
                self._print_success(f"Exported to {output_path}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_replay(self, args: List[str]) -> int:
        """Replay from a run bundle."""
        spec = {
            "bundle": {"positional": True, "default": ""},
            "compare": {"flag": True, "default": False},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["bundle"]:
            self._print_error("Bundle path required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            bundle_path = Path(parsed["bundle"])
            if not bundle_path.exists():
                self._print_error(f"Bundle not found: {parsed['bundle']}")
                return self.EXIT_NOT_FOUND
            
            with open(bundle_path) as f:
                bundle = json.load(f)
            bundle = bundle.get("run", bundle)  # "recipe export" puts the run one level deeper
            
            # Re-run the recipe
            result = self.recipe.run(
                bundle["recipe"],
                input=bundle.get("input", {}),
                config=bundle.get("config", {}),
            )
            
            if parsed["compare"]:
                # Compare the answers only: the rest of a workflow result holds the time of the run
                original_output, new_output = (
                    value["output"] if isinstance(value, dict) and "output" in value else value
                    for value in (bundle.get("output"), result.output)
                )
                
                drift = original_output != new_output
                
                if parsed["json"]:
                    self._print_json({
                        "ok": result.ok,
                        "drift": drift,
                        "original": original_output,
                        "new": new_output,
                    })
                else:
                    if drift:
                        print("⚠ Output drift detected")
                        print(f"  Original: {original_output}")
                        print(f"  New: {new_output}")
                    else:
                        self._print_success("No drift detected")
            else:
                if parsed["json"]:
                    self._print_json(result.to_dict())
                else:
                    if result.ok:
                        self._print_success(f"Replay completed: {result.run_id}")
                    else:
                        self._print_error(f"Replay failed: {result.error}")
            
            return result.to_exit_code()
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_serve(self, args: List[str]) -> int:
        """Start HTTP recipe runner."""
        spec = {
            "recipe": {"positional": True, "default": None},
            "port": {"short": "-p", "default": "8765"},
            "host": {"short": "-h", "default": "127.0.0.1"},
            "auth": {"default": "none"},
            "reload": {"short": "-r", "flag": True, "default": False},
            "preload": {"flag": True, "default": False},
            "recipes": {"default": None},
            "config": {"short": "-c", "default": None},
            "api_key": {"default": None},
            "cors": {"default": None},
            "workers": {"short": "-w", "default": "1"},
            "rate_limit": {"default": None},
            "max_request_size": {"default": None},
            "metrics": {"flag": True, "default": False},
            "admin": {"flag": True, "default": False},
            "enable_metrics": {"flag": True, "default": False},
            "enable_admin": {"flag": True, "default": False},
            "trace_exporter": {"default": "none"},
        }
        parsed = self._parse_args(args, spec)
        
        # Load config file if specified
        config = {}
        if parsed["config"]:
            try:
                from praisonai.recipe.serve import load_config
                config = load_config(parsed["config"])
            except Exception as e:
                self._print_error(f"Failed to load config: {e}")
                return self.EXIT_VALIDATION_ERROR
        
        # CLI flags override config file
        port = int(parsed["port"]) if parsed["port"] != "8765" or "port" not in config else config.get("port", 8765)
        host = parsed["host"] if parsed["host"] != "127.0.0.1" or "host" not in config else config.get("host", "127.0.0.1")
        auth = parsed["auth"] if parsed["auth"] != "none" or "auth" not in config else config.get("auth", "none")
        workers = int(parsed["workers"]) if parsed["workers"] != "1" or "workers" not in config else config.get("workers", 1)
        
        # Update config with CLI overrides
        config["auth"] = auth
        if parsed["api_key"]:
            config["api_key"] = parsed["api_key"]
            if parsed["auth"] == "none" and config.get("auth", "none") == "none":
                config["auth"] = "api-key"
                auth = "api-key"
        if parsed["cors"] or "cors_origins" not in config:
            if parsed["cors"]:
                config["cors_origins"] = parsed["cors"]
        if parsed["recipes"] is not None:
            recipe_list = [r.strip() for r in parsed["recipes"].split(",") if r.strip()]
            if not recipe_list:
                self._print_error("--recipes must specify at least one recipe name")
                return self.EXIT_VALIDATION_ERROR
            if parsed["recipe"] and parsed["recipe"] not in recipe_list:
                recipe_list.insert(0, parsed["recipe"])
            config["recipes"] = recipe_list
        elif parsed["recipe"]:
            config["recipes"] = [parsed["recipe"]]
        if parsed["rate_limit"] is not None:
            config["rate_limit"] = int(parsed["rate_limit"])
        if parsed["max_request_size"] is not None:
            config["max_request_size"] = int(parsed["max_request_size"])
        if parsed["enable_metrics"] or parsed["metrics"]:
            config["enable_metrics"] = True
        if parsed["enable_admin"] or parsed["admin"]:
            config["enable_admin"] = True
        if parsed["trace_exporter"] != "none":
            config["trace_exporter"] = parsed["trace_exporter"]
        if parsed["preload"]:
            config["preload"] = True
        
        # Safety check: require auth for non-localhost
        if host != "127.0.0.1" and host != "localhost" and auth == "none":
            self._print_error("Auth required for non-localhost binding. Use --auth api-key or --auth jwt")
            return self.EXIT_POLICY_DENIED
        
        try:
            from praisonai.recipe.serve import serve
            
            print(f"Starting Recipe Runner on http://{host}:{port}")
            if workers > 1:
                print(f"Workers: {workers}")
            if auth != "none":
                print(f"Auth: {auth}")
            print("Press Ctrl+C to stop")
            print("\nEndpoints:")
            print("  GET  /health              - Health check")
            print("  GET  /v1/recipes          - List recipes")
            print("  GET  /v1/recipes/{name}   - Describe recipe")
            print("  POST /v1/recipes/run      - Run recipe")
            print("  POST /v1/recipes/stream   - Stream recipe")
            print("  GET  /openapi.json        - OpenAPI spec")
            if config.get("enable_metrics"):
                print("  GET  /metrics             - Prometheus metrics")
            if config.get("enable_admin"):
                print("  POST /admin/reload        - Hot reload registry")
            
            # Preload recipes if requested
            if parsed["preload"]:
                print("\nPreloading recipes...")
                from praisonai import recipe
                recipes = recipe.list_recipes()
                print(f"  Loaded {len(recipes)} recipes")
            
            serve(host=host, port=port, reload=parsed["reload"], config=config, workers=workers)
            
            return self.EXIT_SUCCESS
            
        except ImportError:
            self._print_error("Serve dependencies not installed. Run: pip install praisonai[api]")
            return self.EXIT_MISSING_DEPS
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR


    def cmd_publish(self, args: List[str]) -> int:
        """Publish recipe to registry."""
        spec = {
            "bundle": {"positional": True, "default": ""},
            "registry": {"default": None},
            "token": {"default": None},
            "force": {"flag": True, "default": False},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["bundle"]:
            self._print_error("Bundle or recipe directory required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            from praisonai.recipe.registry import get_registry
            
            bundle_path = Path(parsed["bundle"])
            
            # If directory, pack it first
            if bundle_path.is_dir():
                # Pack the recipe first
                import tarfile
                import hashlib
                
                info = self.recipe.describe(str(bundle_path))
                if info is None:
                    self._print_error(f"Invalid recipe directory: {bundle_path}")
                    return self.EXIT_VALIDATION_ERROR
                
                bundle_name = f"{info.name}-{info.version}.praison"
                bundle_path_new = Path(bundle_name)
                
                with tarfile.open(bundle_path_new, "w:gz") as tar:
                    manifest = {
                        "name": info.name,
                        "version": info.version,
                        "description": info.description,
                        "tags": info.tags,
                        "created_at": self._get_timestamp(),
                        "files": [],
                    }
                    
                    for file_path in _bundle_files(bundle_path):
                        rel_path = file_path.relative_to(bundle_path)
                        tar.add(file_path, arcname=str(rel_path))
                        with open(file_path, "rb") as f:
                            checksum = hashlib.sha256(f.read()).hexdigest()
                        manifest["files"].append({"path": str(rel_path), "checksum": checksum})
                    
                    import io
                    manifest_bytes = json.dumps(manifest, indent=2).encode()
                    manifest_info = tarfile.TarInfo(name="manifest.json")
                    manifest_info.size = len(manifest_bytes)
                    tar.addfile(manifest_info, io.BytesIO(manifest_bytes))
                
                bundle_path = bundle_path_new
            
            # Get registry
            registry = get_registry(
                registry=parsed["registry"],
                token=parsed["token"] or os.environ.get("PRAISONAI_REGISTRY_TOKEN"),
            )
            
            # Publish
            result = registry.publish(
                bundle_path=bundle_path,
                force=parsed["force"],
            )
            
            if parsed["json"]:
                self._print_json({"ok": True, **result})
            else:
                self._print_success(f"Published {result['name']}@{result['version']}")
                print(f"  Registry: {parsed['registry'] or '~/.praison/registry'}")
                print(f"  Checksum: {result['checksum'][:16]}...")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_pull(self, args: List[str]) -> int:
        """Pull recipe from registry."""
        spec = {
            "name": {"positional": True, "default": ""},
            "registry": {"default": None},
            "token": {"default": None},
            "output": {"short": "-o", "default": "."},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["name"]:
            self._print_error("Recipe name required (e.g., my-recipe@1.0.0)")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            from praisonai.recipe.registry import get_registry
            
            # Parse name@version
            name = parsed["name"]
            version = None
            if "@" in name:
                name, version = name.rsplit("@", 1)
            
            # Get registry
            registry = get_registry(
                registry=parsed["registry"],
                token=parsed["token"] or os.environ.get("PRAISONAI_REGISTRY_TOKEN"),
            )
            
            # Pull
            result = registry.pull(
                name=name,
                version=version,
                output_dir=Path(parsed["output"]),
            )
            
            if parsed["json"]:
                self._print_json({"ok": True, **result})
            else:
                self._print_success(f"Pulled {result['name']}@{result['version']}")
                print(f"  Path: {result['path']}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_runs(self, args: List[str]) -> int:
        """List/manage run history."""
        spec = {
            "action": {"positional": True, "default": "list"},
            "recipe": {"default": None},
            "status": {"default": None},
            "session": {"short": "-s", "default": None},
            "limit": {"default": "20"},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        try:
            from praisonai.recipe.history import get_history
            
            history = get_history()
            action = parsed["action"]
            
            if action == "list":
                runs = history.list_runs(
                    recipe=parsed["recipe"],
                    session_id=parsed["session"],
                    status=parsed["status"],
                    limit=int(parsed["limit"]),
                )
                
                if parsed["json"]:
                    self._print_json({"runs": runs, "count": len(runs)})
                else:
                    if not runs:
                        print("No runs found")
                    else:
                        print(f"Recent runs ({len(runs)}):\n")
                        for run in runs:
                            status_icon = "✓" if run.get("status") == "success" else "✗"
                            print(f"  {status_icon} {run['run_id']}")
                            print(f"    Recipe: {run.get('recipe', 'unknown')}")
                            print(f"    Status: {run.get('status', 'unknown')}")
                            print(f"    Time: {run.get('stored_at', 'unknown')}")
                            print()
            
            elif action == "stats":
                stats = (
                    history.get_stats(recipe=parsed["recipe"])
                    if parsed["recipe"]
                    else history.get_stats()
                )
                if parsed["json"]:
                    self._print_json(stats)
                else:
                    print("Run History Stats:")
                    if stats.get("recipe"):
                        print(f"  Recipe: {stats['recipe']}")
                    print(f"  Total runs: {stats['total_runs']}")
                    print(f"  Storage size: {stats['total_size_bytes'] / 1024:.1f} KB")
                    print(f"  Path: {stats['storage_path']}")
            
            elif action == "cleanup":
                deleted = history.cleanup()
                if parsed["json"]:
                    self._print_json({"deleted": deleted})
                else:
                    self._print_success(f"Cleaned up {deleted} old runs")
            
            else:
                self._print_error(f"Unknown action: {action}. Use: list, stats, cleanup")
                return self.EXIT_VALIDATION_ERROR
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_sbom(self, args: List[str]) -> int:
        """Generate SBOM for a recipe."""
        spec = {
            "recipe": {"positional": True, "default": ""},
            "format": {"default": "cyclonedx"},
            "output": {"short": "-o", "default": None},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["recipe"]:
            self._print_error("Recipe path required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            from praisonai.recipe.security import generate_sbom
            
            recipe_path = Path(parsed["recipe"])
            if not recipe_path.exists():
                # Try to find recipe by name
                info = self.recipe.describe(parsed["recipe"])
                if info and info.path:
                    recipe_path = Path(info.path)
                else:
                    self._print_error(f"Recipe not found: {parsed['recipe']}")
                    return self.EXIT_NOT_FOUND
            
            sbom = generate_sbom(
                recipe_path=recipe_path,
                format=parsed["format"],
            )
            
            if parsed["output"]:
                with open(parsed["output"], "w") as f:
                    json.dump(sbom, f, indent=2)
                self._print_success(f"SBOM written to {parsed['output']}")
            elif parsed["json"]:
                self._print_json(sbom)
            else:
                print(f"SBOM ({parsed['format']}):")
                print(f"  Components: {len(sbom.get('components', []))}")
                for comp in sbom.get("components", [])[:10]:
                    print(f"    - {comp['name']}@{comp['version']}")
                if len(sbom.get("components", [])) > 10:
                    print(f"    ... and {len(sbom['components']) - 10} more")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_audit(self, args: List[str]) -> int:
        """Audit recipe dependencies."""
        spec = {
            "recipe": {"positional": True, "default": ""},
            "json": {"flag": True, "default": False},
            "strict": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["recipe"]:
            self._print_error("Recipe path required")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            from praisonai.recipe.security import audit_dependencies
            
            recipe_path = Path(parsed["recipe"])
            if not recipe_path.exists():
                info = self.recipe.describe(parsed["recipe"])
                if info and info.path:
                    recipe_path = Path(info.path)
                else:
                    self._print_error(f"Recipe not found: {parsed['recipe']}")
                    return self.EXIT_NOT_FOUND
            
            report = audit_dependencies(recipe_path)
            
            if parsed["json"]:
                self._print_json(report)
            else:
                print(f"Audit Report: {report['recipe']}")
                print(f"  Lockfile: {report['lockfile'] or 'Not found'}")
                print(f"  Dependencies: {len(report['dependencies'])}")
                
                if report["vulnerabilities"]:
                    print(f"\n  [red]Vulnerabilities ({len(report['vulnerabilities'])}):[/red]")
                    for vuln in report["vulnerabilities"]:
                        print(f"    - {vuln['package']}: {vuln['vulnerability_id']}")
                
                if report["warnings"]:
                    print("\n  Warnings:")
                    for warn in report["warnings"]:
                        print(f"    - {warn}")
                
                if report["passed"]:
                    self._print_success("Audit passed")
                else:
                    self._print_error("Audit failed")
            
            if parsed["strict"] and not report["passed"]:
                return self.EXIT_VALIDATION_ERROR
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_sign(self, args: List[str]) -> int:
        """Sign a recipe bundle."""
        spec = {
            "bundle": {"positional": True, "default": ""},
            "key": {"default": None},
            "output": {"short": "-o", "default": None},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["bundle"]:
            self._print_error("Bundle path required")
            return self.EXIT_VALIDATION_ERROR
        
        if not parsed["key"]:
            self._print_error("Private key path required (--key)")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            from praisonai.recipe.security import sign_bundle
            
            sig_path = sign_bundle(
                bundle_path=parsed["bundle"],
                private_key_path=parsed["key"],
                output_path=parsed["output"],
            )
            
            if parsed["json"]:
                self._print_json({"ok": True, "signature": str(sig_path)})
            else:
                self._print_success(f"Bundle signed: {sig_path}")
            
            return self.EXIT_SUCCESS
            
        except ImportError:
            self._print_error("cryptography package required. Install with: pip install cryptography")
            return self.EXIT_MISSING_DEPS
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_verify(self, args: List[str]) -> int:
        """Verify bundle signature."""
        spec = {
            "bundle": {"positional": True, "default": ""},
            "key": {"default": None},
            "signature": {"default": None},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed["bundle"]:
            self._print_error("Bundle path required")
            return self.EXIT_VALIDATION_ERROR
        
        if not parsed["key"]:
            self._print_error("Public key path required (--key)")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            from praisonai.recipe.security import verify_bundle
            
            valid, message = verify_bundle(
                bundle_path=parsed["bundle"],
                public_key_path=parsed["key"],
                signature_path=parsed["signature"],
            )
            
            if parsed["json"]:
                self._print_json({"valid": valid, "message": message})
            else:
                if valid:
                    self._print_success(message)
                else:
                    self._print_error(message)
            
            return self.EXIT_SUCCESS if valid else self.EXIT_VALIDATION_ERROR
            
        except ImportError:
            self._print_error("cryptography package required. Install with: pip install cryptography")
            return self.EXIT_MISSING_DEPS
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_policy(self, args: List[str]) -> int:
        """Manage policy packs."""
        spec = {
            "action": {"positional": True, "default": "show"},
            "file": {"positional": True, "default": None},
            "output": {"short": "-o", "default": None},
            "json": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        try:
            from praisonai.recipe.policy import PolicyPack, get_default_policy
            
            action = parsed["action"]
            
            if action == "show":
                # Show default or loaded policy
                if parsed["file"]:
                    policy = PolicyPack.load(parsed["file"])
                else:
                    policy = get_default_policy()
                
                if parsed["json"]:
                    self._print_json(policy.to_dict())
                else:
                    print(f"Policy: {policy.name}")
                    print(f"\nAllowed tools ({len(policy.allowed_tools)}):")
                    for tool in list(policy.allowed_tools)[:5]:
                        print(f"  - {tool}")
                    print(f"\nDenied tools ({len(policy.denied_tools)}):")
                    for tool in list(policy.denied_tools)[:5]:
                        print(f"  - {tool}")
                    print(f"\nPII mode: {policy.pii_mode}")
            
            elif action == "init":
                # Create a new policy file
                output = parsed["output"] or "policy.yaml"
                policy = get_default_policy()
                policy.save(output)
                self._print_success(f"Policy template created: {output}")
            
            elif action == "validate":
                if not parsed["file"]:
                    self._print_error("Policy file required")
                    return self.EXIT_VALIDATION_ERROR
                
                policy = PolicyPack.load(parsed["file"])
                self._print_success(f"Policy valid: {policy.name}")
            
            else:
                self._print_error(f"Unknown action: {action}. Use: show, init, validate")
                return self.EXIT_VALIDATION_ERROR
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def _get_timestamp(self) -> str:
        """Get current timestamp."""
        from datetime import datetime, timezone
        return datetime.now(timezone.utc).isoformat()
    
    def cmd_judge(self, args: List[str]) -> int:
        """Judge a recipe execution trace and generate fix recommendations.
        
        Usage:
            praisonai recipe judge <trace_id> [options]
        
        Options:
            --yaml, -y <file>     YAML file path for fix recommendations
            --output, -o <file>   Output plan file (default: judge_plan.yaml)
            --dry-run             Show plan without saving
            --context             Evaluate context flow between agents (default)
            --memory              Evaluate memory utilization (store/search effectiveness)
            --knowledge           Evaluate knowledge retrieval effectiveness
            --goal, -g <goal>     Override recipe goal for evaluation
            --chunked             Use chunked evaluation for large outputs
            --no-auto-chunk       Disable automatic chunking
            --chunk-size <n>      Max characters per chunk (default: 8000)
            --max-chunks <n>      Max chunks per agent (default: 5)
            --aggregation <mode>  Score aggregation: weighted_average, average, min, max
        """
        spec = {
            "trace_id": {"positional": True},
            "yaml": {"short": "-y", "default": None},
            "output": {"short": "-o", "default": None},
            "dry_run": {"flag": True, "default": False},
            "context": {"flag": True, "default": False},
            "memory": {"flag": True, "default": False},
            "knowledge": {"flag": True, "default": False},
            "goal": {"short": "-g", "default": None},
            "chunked": {"flag": True, "default": False},
            "no_auto_chunk": {"flag": True, "default": False},
            "chunk_size": {"default": "8000"},
            "max_chunks": {"default": "5"},
            "aggregation": {"default": "weighted_average"},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed.get("trace_id"):
            self._print_error("Trace ID required")
            print("\nUsage: praisonai recipe judge <trace_id> [--memory|--knowledge|--context]")
            print("\nExamples:")
            print("  praisonai recipe judge run-abc123")
            print("  praisonai recipe judge run-abc123 --memory")
            print("  praisonai recipe judge run-abc123 --knowledge")
            print("  praisonai recipe judge run-abc123 --yaml agents.yaml --output plan.yaml")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            chunk_size = int(parsed["chunk_size"])
            max_chunks = int(parsed["max_chunks"])
        except (TypeError, ValueError):
            self._print_error("chunk-size and max-chunks must be integers")
            return self.EXIT_VALIDATION_ERROR

        if chunk_size < 1:
            self._print_error("chunk-size must be >= 1")
            return self.EXIT_VALIDATION_ERROR

        trace_id = parsed["trace_id"]
        yaml_file = parsed.get("yaml")
        output_file = parsed.get("output")
        dry_run = parsed.get("dry_run", False)
        goal = parsed.get("goal")
        chunked = parsed.get("chunked", False)
        auto_chunk = not parsed.get("no_auto_chunk", False)
        aggregation = parsed.get("aggregation", "weighted_average")
        
        # Determine evaluation mode (default to context)
        mode = "context"
        if parsed.get("memory"):
            mode = "memory"
        elif parsed.get("knowledge"):
            mode = "knowledge"
        
        mode_emoji = {"context": "🔄", "memory": "🧠", "knowledge": "📚"}
        chunked_indicator = " [chunked]" if chunked else (" [auto-chunk]" if auto_chunk else "")
        print(f"{mode_emoji.get(mode, '🔍')} Judging trace: {trace_id} (mode: {mode}){chunked_indicator}")
        
        try:
            from praisonai.replay import (
                ContextTraceReader,
                ContextEffectivenessJudge,
                generate_plan_from_report,
                format_judge_report,
            )
            
            reader = ContextTraceReader(trace_id)
            events = reader.get_all()
            
            if not events:
                self._print_error(f"No events found for trace: {trace_id}")
                return self.EXIT_NOT_FOUND
            
            print(f"  📊 Found {len(events)} events")
            if chunked:
                print(f"  📦 Chunked evaluation: {chunk_size} chars/chunk, max {max_chunks} chunks, {aggregation} aggregation")
            elif auto_chunk:
                print("  🔄 Auto-chunk: will chunk if content exceeds model context window")
            
            # Run judge with mode-specific evaluation
            judge = ContextEffectivenessJudge(
                mode=mode,
                chunked=chunked,
                auto_chunk=auto_chunk,
                chunk_size=chunk_size,
                max_chunks=max_chunks,
                aggregation_strategy=aggregation,
            )
            report = judge.judge_trace(
                events,
                session_id=trace_id,
                yaml_file=yaml_file,
                recipe_goal=goal,
            )
            
            # Display report
            print(format_judge_report(report))
            
            # Generate plan if yaml_file provided
            if yaml_file:
                plan = generate_plan_from_report(report, yaml_file=yaml_file, goal=goal)
                print(plan.format_summary())
                
                if not dry_run:
                    out_file = output_file or "judge_plan.yaml"
                    plan.save(out_file)
                    self._print_success(f"Plan saved to: {out_file}")
                    print(f"   Run 'praisonai recipe apply {out_file}' to apply fixes")
            else:
                print("\n💡 Tip: Add --yaml <file> to generate actionable fix recommendations")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            import traceback
            traceback.print_exc()
            return self.EXIT_RUNTIME_ERROR
    
    def cmd_apply(self, args: List[str]) -> int:
        """Apply fixes from a judge plan to YAML files.
        
        Usage:
            praisonai recipe apply <plan_file> [options]
        
        Options:
            --confirm, -c         Apply without confirmation prompts
            --fix-ids <ids>       Apply only specific fixes (comma-separated)
            --no-backup           Skip creating backup
            --dry-run             Show changes without applying
        """
        spec = {
            "plan_file": {"positional": True, "default": ""},
            "confirm": {"short": "-c", "flag": True, "default": False},
            "fix_ids": {"default": None},
            "no_backup": {"flag": True, "default": False},
            "dry_run": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed.get("plan_file"):
            self._print_error("Plan file required")
            print("\nUsage: praisonai recipe apply <plan_file> [--confirm] [--dry-run]")
            return self.EXIT_VALIDATION_ERROR
        
        plan_file = parsed["plan_file"]
        confirm = parsed.get("confirm", False)
        fix_ids_str = parsed.get("fix_ids")
        no_backup = parsed.get("no_backup", False)
        dry_run = parsed.get("dry_run", False)
        
        fix_ids = None
        if fix_ids_str is not None:
            fix_ids = [f.strip() for f in fix_ids_str.split(",") if f.strip()]
            if not fix_ids:
                self._print_error("Invalid --fix-ids: must provide at least one non-empty fix ID")
                return self.EXIT_VALIDATION_ERROR
        
        print(f"📋 Loading plan: {plan_file}")
        
        try:
            if not Path(plan_file).exists():
                self._print_error(f"Plan file not found: {plan_file}")
                return self.EXIT_NOT_FOUND

            from praisonai.replay import JudgePlan, PlanApplier
            
            plan = JudgePlan.load(plan_file)
            applier = PlanApplier(plan)
            print(applier.preview())
            
            if dry_run:
                print("\n🔍 Dry run - no changes applied")
                return self.EXIT_SUCCESS
            
            if not confirm:
                try:
                    import typer
                    response = typer.prompt("Apply these fixes? [y/N]", default="n")
                except Exception:
                    response = input("Apply these fixes? [y/N] ").strip() or "n"
                if response.lower() != "y":
                    print("❌ Aborted")
                    return self.EXIT_SUCCESS
            
            result = applier.apply(backup=not no_backup, fix_ids=fix_ids)
            failed_fixes = result.get("failed") if isinstance(result, dict) else None
            valid = applier.validate()
            if valid:
                self._print_success("YAML validation passed")
            else:
                print("⚠️  YAML validation failed - consider rolling back")
                if isinstance(result, dict) and result.get("backup_path"):
                    print(f"   Backup available at: {result['backup_path']}")
            
            if failed_fixes or not valid:
                if failed_fixes:
                    self._print_error(
                        f"Failed to apply fixes: {', '.join(str(f) for f in failed_fixes)}"
                    )
                return self.EXIT_RUNTIME_ERROR
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_RUNTIME_ERROR


    def cmd_create(self, args: List[str]) -> int:
        """Create a new recipe from a natural language goal.
        
        Usage:
            praisonai recipe create "GOAL" [options]
        
        Options:
            --output, -o <dir>    Output directory (default: current dir)
            --no-optimize         Skip optimization loop
            --iterations <n>      Optimization iterations (default: 3)
            --threshold <n>       Score threshold to stop (default: 8.0)
            --agents <spec>       Custom agents (format: name:role=X,goal=Y;name2:...)
            --tools <spec>        Custom tools per agent (format: agent:tool1,tool2;...)
            --agent-types <spec>  Agent types (format: agent:image;agent2:audio;...)
        """
        spec = {
            "goal": {"positional": True},
            "output": {"short": "-o", "default": "."},
            "no_optimize": {"flag": True, "default": False},
            "iterations": {"default": "3"},
            "threshold": {"default": "8.0"},
            "agents": {"default": ""},
            "tools": {"default": ""},
            "agent_types": {"default": ""},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed.get("goal"):
            self._print_error("Goal required")
            print("\nUsage: praisonai recipe create \"GOAL\" [options]")
            print("\nExamples:")
            print('  praisonai recipe create "Build a web scraper for news"')
            print('  praisonai recipe create "Research AI trends" --no-optimize')
            print('  praisonai recipe create "Research AI" --agents "researcher:role=AI Researcher,goal=Find papers"')
            print('  praisonai recipe create "Research AI" --tools "researcher:internet_search,arxiv"')
            return self.EXIT_VALIDATION_ERROR
        
        goal = parsed["goal"]
        output_dir = Path(parsed["output"])
        no_optimize = parsed.get("no_optimize", False)
        iterations = int(parsed.get("iterations", 3))
        threshold = float(parsed.get("threshold", 8.0))
        
        # Parse customization options
        agents = self._parse_agents_spec(parsed.get("agents", ""))
        tools = self._parse_tools_spec(parsed.get("tools", ""))
        agent_types = self._parse_agent_types_spec(parsed.get("agent_types", ""))
        
        print(f"🚀 Creating recipe for: {goal}")
        if agents:
            print(f"   📋 Custom agents: {', '.join(agents.keys())}")
        if tools:
            print(f"   🔧 Custom tools: {sum(len(v) for v in tools.values())} tools")
        if agent_types:
            print(f"   🏷️  Agent types: {', '.join(f'{k}={v}' for k, v in agent_types.items())}")
        
        try:
            from .recipe_creator import RecipeCreator
            
            creator = RecipeCreator()
            recipe_path = creator.create(
                goal,
                output_dir=output_dir,
                agents=agents if agents else None,
                tools=tools if tools else None,
                agent_types=agent_types if agent_types else None,
            )
            
            self._print_success(f"Created recipe: {recipe_path}")
            print("   📄 agents.yaml  (agent definitions + metadata)")
            print("   📄 tools.py     (custom functions)")
            
            if not no_optimize:
                print(f"\n🔄 Starting optimization loop ({iterations} iterations, threshold: {threshold})")
                
                from .recipe_optimizer import RecipeOptimizer
                
                optimizer = RecipeOptimizer(
                    max_iterations=iterations,
                    score_threshold=threshold,
                )
                
                final_report = optimizer.optimize(recipe_path)
                
                if final_report:
                    score = getattr(final_report, 'overall_score', 0)
                    print(f"\n✅ Optimization complete! Final score: {score}/10")
            
            print(f"\n📁 Recipe ready at: {recipe_path}")
            print(f"   Run with: praisonai recipe run {recipe_path.name}")
            
            return self.EXIT_SUCCESS
            
        except Exception as e:
            self._print_error(str(e))
            import traceback
            traceback.print_exc()
            return self.EXIT_RUNTIME_ERROR
    
    def cmd_optimize(self, args: List[str]) -> int:
        """Optimize an existing recipe using judge feedback.
        
        Usage:
            praisonai recipe optimize <NAME> [WHAT] [options]
        
        Options:
            --iterations, -i <n>  Optimization iterations (default: 3)
            --threshold, -t <n>   Score threshold to stop (default: 8.0)
            --input <text>        Input data for recipe runs
            --criteria, -c <text> Custom evaluation criteria
            --verbose, -v         Verbose output
        """
        spec = {
            "name": {"positional": True},
            "target": {"positional": True, "default": ""},
            "iterations": {"short": "-i", "default": "3"},
            "threshold": {"short": "-t", "default": "8.0"},
            "input": {"default": ""},
            "criteria": {"short": "-c", "default": None},
            "verbose": {"short": "-v", "flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        if not parsed.get("name"):
            self._print_error("Recipe name required")
            print("\nUsage: praisonai recipe optimize <NAME> [WHAT] [options]")
            print("\nExamples:")
            print('  praisonai recipe optimize my-recipe')
            print('  praisonai recipe optimize my-recipe "improve error handling"')
            return self.EXIT_VALIDATION_ERROR
        
        name = parsed["name"]
        target = parsed.get("target", "")
        iterations = int(parsed.get("iterations", 3))
        threshold = float(parsed.get("threshold", 8.0))
        input_data = parsed.get("input", "")
        criteria = parsed.get("criteria")
        verbose = parsed.get("verbose", False)

        if verbose:
            import logging
            logging.getLogger("praisonai.cli.features.recipe_optimizer").setLevel(logging.INFO)
        
        # Find recipe path
        recipe_path = Path(name)
        if not recipe_path.exists():
            # Try as recipe name in current directory
            recipe_path = Path.cwd() / name
        if not recipe_path.exists():
            info = self.recipe.describe(name)
            if info and info.path:
                recipe_path = Path(info.path)
        
        if not recipe_path.exists():
            self._print_error(f"Recipe not found: {name}")
            return self.EXIT_NOT_FOUND
        
        print(f"🔄 Optimizing recipe: {recipe_path.name}")
        print(f"   Max iterations: {iterations}")
        print(f"   Score threshold: {threshold}")
        if target:
            print(f"   Target: {target}")
        
        try:
            from .recipe_optimizer import RecipeOptimizer
            
            custom_judge = None
            if criteria:
                try:
                    from praisonaiagents.eval import Judge
                    custom_judge = Judge(criteria=criteria)
                    print(f"   Custom criteria: {criteria[:50]}{'...' if len(criteria) > 50 else ''}")
                except ImportError:
                    print("   ⚠️ Custom criteria requires praisonaiagents. Using default judge.")
            
            optimizer = RecipeOptimizer(
                max_iterations=iterations,
                score_threshold=threshold,
                judge=custom_judge,
                criteria=criteria,
            )
            
            final_report = optimizer.optimize(
                recipe_path,
                input_data=input_data,
                optimization_target=target if target else None,
            )
            
            if final_report:
                score = getattr(final_report, 'overall_score', 0)
                if score >= threshold:
                    self._print_success(f"Optimization complete! Final score: {score}/10")
                else:
                    print(f"\n📊 Final score: {score}/10")
                    print("   Threshold not reached. Consider running more iterations.")
            else:
                self._print_error("Optimization failed - no report generated")
                return self.EXIT_RUNTIME_ERROR
            
            return self.EXIT_SUCCESS
            
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            print("   Install with: pip install litellm")
            return self.EXIT_MISSING_DEPS
        except Exception as e:
            self._print_error(str(e))
            import traceback
            traceback.print_exc()
            return self.EXIT_RUNTIME_ERROR


def handle_recipe_command(args: List[str]) -> int:
    """Entry point for recipe command."""
    handler = RecipeHandler()
    return handler.handle(args)
