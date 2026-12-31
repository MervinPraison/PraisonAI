"""Workflow CLI commands (C8.4)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import yaml
from dotenv import load_dotenv
from rich import print

from praisonai.cli.legacy.framework_run import fw_workflow_module as _fw_workflow_module

def handle_workflow_command(self, action: str, action_args: list, variables: dict = None, args=None):
    """
    Handle workflow subcommand actions.

    Args:
        action: The workflow action (list, run, create, show)
        action_args: Additional arguments for the action
        variables: Workflow variables for substitution
        args: Parsed command line arguments

    Returns:
        A process exit code: ``0`` on success, ``1`` when the workflow (or the
        command itself) failed. Every path used to fall off the end returning
        ``None`` and the dispatcher hard-coded ``sys.exit(0)``, so a run whose
        only step failed still reported success to CI.
    """
    try:
        from praisonaiagents import Agent as PraisonAgent
        from praisonaiagents.memory import WorkflowManager
        from rich import print
        from rich.table import Table
        from rich.console import Console
        
        console = Console()
        manager = WorkflowManager(workspace_path=os.getcwd())
        
        if action == 'list':
            workflows = manager.list_workflows()
            if workflows:
                table = Table(title="Available Workflows")
                table.add_column("Name", style="cyan")
                table.add_column("Description", style="white")
                table.add_column("Steps", style="green")
                
                for workflow in workflows:
                    table.add_row(
                        workflow.name,
                        workflow.description[:50] + "..." if len(workflow.description) > 50 else workflow.description,
                        str(len(workflow.steps))
                    )
                
                console.print(table)
            else:
                print("[yellow]No workflows found. Create files in .praison/workflows/[/yellow]")
                
        elif action == 'run':
            if not action_args:
                print("[red]ERROR: Workflow name required. Usage: praisonai workflow run <name>[/red]")
                return 1
            workflow_name = action_args[0]
            
            # Check if it's a YAML file
            if workflow_name.endswith(('.yaml', '.yml')) and os.path.exists(workflow_name):
                # Use new YAML workflow parser
                return self._run_yaml_workflow(workflow_name, action_args, variables, args)
            
            # Parse checkpoint/resume flags from the run args. These live in
            # action_args because the markdown run path forwards raw flags.
            checkpoint_name = None
            resume_flag = False
            rebase_checkpoint = False
            for idx, arg in enumerate(action_args):
                if arg == '--checkpoint' and idx + 1 < len(action_args):
                    checkpoint_name = action_args[idx + 1]
                elif arg == '--resume':
                    resume_flag = True
                elif arg == '--rebase-checkpoint':
                    rebase_checkpoint = True
            # A checkpoint name defaults to the workflow name so plain --resume
            # works without the user having to name the checkpoint.
            if resume_flag and not checkpoint_name:
                checkpoint_name = workflow_name
            # Always checkpoint under the resolved name so a later --resume works.
            if not checkpoint_name:
                checkpoint_name = workflow_name

            # Use global flags (--llm, --tools, --planning, --memory, --save, --verbose)
            workflow_llm = getattr(args, 'llm', None) if args else None
            workflow_tools_str = getattr(args, 'tools', None) if args else None
            workflow_planning = getattr(args, 'planning', False) if args else False
            workflow_verbose = getattr(args, 'verbose', False) if args else False
            workflow_memory = getattr(args, 'memory', False) if args else False
            workflow_save = getattr(args, 'save', False) if args else False
            
            # Load tools if specified
            workflow_tools = None
            if workflow_tools_str:
                workflow_tools = self._load_tools(workflow_tools_str)
                if workflow_tools:
                    print(f"[cyan]Loaded {len(workflow_tools)} tool(s) for workflow[/cyan]")
            
            # Initialize memory if enabled
            memory = None
            if workflow_memory:
                try:
                    from praisonaiagents.memory import Memory
                    memory = Memory()
                    print("[cyan]Memory enabled for workflow[/cyan]")
                except ImportError:
                    print("[yellow]Warning: Memory not available[/yellow]")
            
            # Create default agent for steps without agent_config
            default_agent = PraisonAgent(
                name="WorkflowExecutor",
                role="Task Executor",
                goal="Execute workflow steps",
                llm=workflow_llm,
                tools=workflow_tools,
                output="verbose" if workflow_verbose else None
            )
            
            print(f"[bold cyan]Running workflow: {workflow_name}[/bold cyan]")
            if workflow_planning:
                print("[cyan]Planning mode enabled[/cyan]")
            
            result = manager.execute(
                workflow_name,
                default_agent=default_agent,
                default_llm=workflow_llm,
                variables=variables or {},
                memory=memory,
                planning=workflow_planning,
                verbose=1 if workflow_verbose else 0,
                checkpoint=checkpoint_name,
                resume=checkpoint_name if resume_flag else None,
                rebase_checkpoint=rebase_checkpoint,
                on_step=lambda step, i: print(f"[cyan]  → Step {i+1}: {step.name}[/cyan]"),
                on_result=lambda step, output: print(f"[green]  ✓ Completed: {step.name}[/green]")
            )
            if result.get("resumed_from_step") is not None:
                print(f"[cyan]Resumed from step {result['resumed_from_step'] + 1}[/cyan]")
            
            if result.get("success"):
                print("[green]✅ Workflow completed successfully![/green]")
                for step_result in result.get("results", []):
                    status = "✅" if step_result.get("status") == "success" else "❌"
                    print(f"  {status} {step_result.get('step', 'Unknown step')}")
                
                # Show final output
                final_results = result.get("results", [])
                if final_results:
                    last_output = final_results[-1].get("output", "")
                    if last_output:
                        print("\n[bold]Final Output:[/bold]")
                        print(last_output[:2000] + "..." if len(last_output) > 2000 else last_output)
                
                # Save output if requested
                if workflow_save and final_results:
                    from datetime import datetime
                    output_dir = os.path.join(os.getcwd(), "output", "workflows")
                    os.makedirs(output_dir, exist_ok=True)
                    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    safe_name = workflow_name.replace(" ", "_").lower()
                    output_file = os.path.join(output_dir, f"{timestamp}_{safe_name}.md")
                    
                    with open(output_file, "w") as f:
                        f.write(f"# Workflow: {workflow_name}\n\n")
                        f.write(f"**Executed:** {timestamp}\n\n")
                        for step_result in final_results:
                            f.write(f"## {step_result.get('step', 'Unknown')}\n\n")
                            f.write(f"**Status:** {step_result.get('status', 'unknown')}\n\n")
                            if step_result.get("output"):
                                f.write(f"{step_result['output']}\n\n")
                    
                    print(f"\n[green]✅ Output saved to: {output_file}[/green]")
            else:
                print(f"[red]❌ Workflow failed: {result.get('error', 'Unknown error')}[/red]")
                return 1

        elif action == 'show':
            if not action_args:
                print("[red]ERROR: Workflow name required. Usage: praisonai workflow show <name>[/red]")
                return 1
            workflow_name = action_args[0]
            workflow = manager.get_workflow(workflow_name)
            if workflow:
                print(f"[bold cyan]Workflow: {workflow.name}[/bold cyan]")
                print(f"[bold]Description:[/bold] {workflow.description}")
                print(f"\n[bold]Steps ({len(workflow.steps)}):[/bold]")
                for i, step in enumerate(workflow.steps, 1):
                    print(f"  {i}. {step.name}: {step.action[:80]}...")
                if workflow.variables:
                    print(f"\n[bold]Variables:[/bold] {workflow.variables}")
            else:
                print(f"[red]Workflow not found: {workflow_name}[/red]")
                return 1

        elif action == 'create':
            if not action_args:
                print("[red]ERROR: Workflow name required. Usage: praisonai workflow create <name>[/red]")
                return 1
            workflow_name = action_args[0]
            
            # Create a simple template workflow
            manager.create_workflow(
                name=workflow_name,
                description=f"Workflow created via CLI: {workflow_name}",
                steps=[
                    {"name": "Step 1", "action": "First step - edit this in .praison/workflows/"},
                    {"name": "Step 2", "action": "Second step - edit this in .praison/workflows/"}
                ]
            )
            print(f"[green]✅ Workflow created: {workflow_name}[/green]")
            print(f"[cyan]Edit the workflow in .praison/workflows/{workflow_name}.md[/cyan]")
            
        elif action == 'validate':
            # Validate a YAML workflow file
            if not action_args:
                print("[red]ERROR: YAML file required. Usage: praisonai workflow validate <file.yaml>[/red]")
                return 1
            yaml_file = action_args[0]
            if not yaml_file.endswith(('.yaml', '.yml')):
                print("[red]ERROR: File must be a YAML file (.yaml or .yml)[/red]")
                return 1
            return self._validate_yaml_workflow(yaml_file)
            
        elif action == 'template':
            # Create from template
            template_name = action_args[0] if action_args else None
            output_file = None
            for i, arg in enumerate(action_args):
                if arg == '--output' and i + 1 < len(action_args):
                    output_file = action_args[i + 1]
            return self._create_workflow_from_template(template_name, output_file)

        elif action == 'auto':
            # Auto-generate workflow from topic
            return self._auto_generate_workflow(action_args)

        elif action == 'checkpoints':
            # Manage saved workflow checkpoints (list / delete).
            delete_name = None
            for idx, arg in enumerate(action_args):
                if arg == '--delete' and idx + 1 < len(action_args):
                    delete_name = action_args[idx + 1]
            if delete_name:
                if manager.delete_checkpoint(delete_name):
                    print(f"[green]✅ Deleted checkpoint: {delete_name}[/green]")
                else:
                    print(f"[yellow]Checkpoint not found: {delete_name}[/yellow]")
            else:
                checkpoints = manager.list_checkpoints()
                if checkpoints:
                    table = Table(title="Workflow Checkpoints")
                    table.add_column("Name", style="cyan")
                    table.add_column("Workflow", style="white")
                    table.add_column("Completed Steps", style="green")
                    table.add_column("Fingerprint", style="magenta")
                    table.add_column("Saved At", style="white")
                    for cp in checkpoints:
                        table.add_row(
                            str(cp.get("name", "")),
                            str(cp.get("workflow", "")),
                            str(cp.get("completed_steps", 0)),
                            str(cp.get("definition_fingerprint") or "-"),
                            str(cp.get("saved_at", "")),
                        )
                    console.print(table)
                else:
                    print("[yellow]No checkpoints found.[/yellow]")

        elif action == 'help' or action == '--help':
            print("[bold]Workflow Commands:[/bold]")
            print("  praisonai workflow list                  - List available workflows")
            print("  praisonai workflow run <name>            - Execute a workflow")
            print("  praisonai workflow run <file.yaml>       - Execute a YAML workflow")
            print("  praisonai workflow show <name>           - Show workflow details")
            print("  praisonai workflow create <name>         - Create a new workflow")
            print("  praisonai workflow validate <file.yaml>  - Validate a YAML workflow")
            print("  praisonai workflow template <name>       - Create from template")
            print('  praisonai workflow auto "topic"          - Auto-generate workflow')
            print("  praisonai workflow checkpoints           - List saved checkpoints")
            print("  praisonai workflow checkpoints --delete <name> - Delete a checkpoint")
            print("\n[bold]Templates:[/bold]")
            print("  simple, routing, parallel, loop, evaluator-optimizer")
            print("\n[bold]Options (uses global flags):[/bold]")
            print("  --workflow-var key=value                 - Set workflow variable (can be repeated)")
            print("  --var key=value                          - Set variable for YAML workflows")
            print("  --llm <model>                            - LLM model (e.g., openai/gpt-6-luna)")
            print("  --tools <tools>                          - Tools (comma-separated, e.g., tavily)")
            print("  --planning                               - Enable planning mode")
            print("  --memory                                 - Enable memory")
            print("  --verbose                                - Enable verbose output")
            print("  --save                                   - Save output to file")
            print("\n[bold]Examples:[/bold]")
            print("  praisonai workflow run 'Research Blog' --tools tavily --save")
            print("  praisonai workflow run research.yaml --var topic='AI trends'")
            print("  praisonai workflow template routing --output my_workflow.yaml")
        else:
            print(f"[red]Unknown workflow action: {action}[/red]")
            print("Use 'praisonai workflow help' for available commands")
            return 2

    except ImportError as e:
        print(f"[red]ERROR: Failed to import workflow module: {e}[/red]")
        print("Make sure praisonaiagents is installed: pip install praisonaiagents")
        return 1
    except Exception as e:
        print(f"[red]ERROR: Workflow command failed: {e}[/red]")
        return 1

    return 0

def _load_raw_yaml(yaml_file: str) -> dict:
    from praisonaiagents.utils.text_file import open_text

    with open_text(yaml_file) as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}

def _no_steps_error(yaml_file: str, raw: dict) -> str:
    """Say why the file has no step to run, and what to do."""
    nested = raw.get("workflow")
    if isinstance(nested, dict) and nested.get("steps"):
        hint = "Move `steps:` and `agents:` out of `workflow:` to the top level of the file."
    elif (raw.get("agents") or raw.get("roles")) and raw.get("type") not in ("job", "hybrid"):
        hint = f"Add `steps:`, or run the agents without steps: praisonai {yaml_file}"
    else:
        hint = "Add `steps:` to the file."
    return f"[red]ERROR: {yaml_file} has no steps to run. {hint}[/red]"

def _run_yaml_workflow(self, yaml_file: str, action_args: list, variables: dict = None, args=None):
    """
    Run a YAML workflow file using the new YAMLWorkflowParser.
    
    Args:
        yaml_file: Path to the YAML workflow file
        action_args: Additional arguments
        variables: Workflow variables
        args: Parsed command line arguments
    """
    # Replay trace (--save): praisonai.replay.record() owns writer + emitter setup.
    import contextlib
    replay_stack = contextlib.ExitStack()
    recording = None

    def _finish_replay(failed: bool) -> None:
        if recording is not None and failed:
            recording.status = "failed"
        replay_stack.close()

    try:
        from praisonaiagents.workflows import WorkflowManager
        from rich import print
        from rich.table import Table
        from rich.console import Console
        import uuid
        
        raw = _load_raw_yaml(yaml_file)
        is_job = raw.get("type") in ("job", "hybrid")
        if is_job and not raw.get("steps"):
            print(_no_steps_error(yaml_file, raw))
            return 1

        console = Console()
        manager = WorkflowManager()
        
        # Parse --var arguments from action_args
        parsed_vars = variables or {}
        i = 0
        while i < len(action_args):
            if action_args[i] == "--var" and i + 1 < len(action_args):
                var_str = action_args[i + 1]
                if "=" in var_str:
                    key, value = var_str.split("=", 1)
                    parsed_vars[key.strip()] = value.strip()
                i += 2
            else:
                i += 1
        
        # Get verbose flag
        verbose = '--verbose' in action_args or '-v' in action_args or (getattr(args, 'verbose', False) if args else False)
        
        # Get save flag for replay trace
        save_replay = '--save' in action_args or '-s' in action_args or (getattr(args, 'save', False) if args else False)
        if not save_replay:
            # ``save_replay: true`` in the YAML records every run, like --save.
            from praisonai.replay.yaml_run import yaml_wants_replay
            save_replay = yaml_wants_replay(yaml_file)
        
        # Initialize replay trace writer if --save flag is set
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        if save_replay:
            try:
                import os as _os
                from praisonai.replay.recorder import record

                meta = {"workflow": yaml_file, "run_id": run_id}
                if _os.path.isfile(yaml_file):
                    meta["yaml_path"] = _os.path.abspath(yaml_file)
                recording = replay_stack.enter_context(record(run_id, meta=meta))
                print(f"[cyan]📝 Replay trace enabled: {run_id}[/cyan]")
            except ImportError as e:
                import logging
                logging.debug(f"Replay module not available: {e}")
            except Exception as e:
                import logging
                logging.warning(f"Failed to initialize trace writer: {e}")
        
        if is_job:
            # Shell, Python and action steps have their own executor.
            from ..features.workflow import WorkflowHandler
            outcome = WorkflowHandler().action_run(action_args)
            ok = bool(outcome and outcome.get("ok"))
            _finish_replay(failed=not ok)
            return 0 if ok else 1

        print(f"[bold cyan]Running YAML workflow: {yaml_file}[/bold cyan]")
        if parsed_vars:
            print(f"[cyan]Variables: {parsed_vars}[/cyan]")
        
        # Auto-load tools.py from recipe directory if present
        import importlib.util
        from pathlib import Path
        
        yaml_path = Path(yaml_file).resolve()
        tools_file = yaml_path.parent / "tools.py"
        tool_registry = {}
        
        if tools_file.exists():
            try:
                from praisonai_code._safe_loader import load_user_module
                tools_module = load_user_module(str(tools_file), name="recipe_tools", allow_outside_cwd=True)
                if tools_module is not None:
                    import inspect
                    # Delegate the public-function extraction walk to the canonical
                    # owner (praisonai_code.tool_resolver), keeping the recipe path's
                    # own-module-origin filter to preserve existing behaviour.
                    from praisonai_code.tool_resolver import extract_functions_from_loaded_module
                    for name, obj in extract_functions_from_loaded_module(
                        tools_module, functions_only=True, skip_private=True
                    ).items():
                        if inspect.getmodule(obj) is tools_module:
                            tool_registry[name] = obj
                else:
                    logging.getLogger(__name__).warning("Recipe tools loading disabled. Set PRAISONAI_ALLOW_LOCAL_TOOLS=true to enable.")
                
                if tool_registry:
                    print(f"[cyan]Loaded {len(tool_registry)} tools from tools.py: {', '.join(tool_registry.keys())}[/cyan]")
            except Exception as e:
                print(f"[yellow]Warning: Failed to load tools.py: {e}[/yellow]")
        
        # Load and execute the YAML workflow with tool registry
        workflow = manager.load_yaml(yaml_file, tool_registry=tool_registry)
        if not workflow.steps:
            _finish_replay(failed=True)
            print(_no_steps_error(yaml_file, raw))
            return 1
        from praisonai._approval_spec import apply_workflow_approvals, cli_approval
        apply_workflow_approvals(workflow, cli_approval(vars(args) if args else {}))

        validate_workflow_framework = _fw_workflow_module().validate_workflow_framework
        validate_workflow_framework(
            getattr(workflow, "framework", "praisonai"),
            source=f"workflow file {yaml_file}",
        )
        
        # Show workflow info
        table = Table(title=f"Workflow: {workflow.name}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Steps", str(len(workflow.steps)))
        table.add_row("Planning", str(workflow.planning))
        table.add_row("Reasoning", str(workflow.reasoning))
        console.print(table)
        
        # Merge variables
        if parsed_vars:
            workflow.variables.update(parsed_vars)
        
        # Set verbose
        if verbose:
            workflow.verbose = True
        
        # Set context management from CLI args
        context_auto_compact = getattr(args, 'context_auto_compact', None) if args else None
        context_strategy = getattr(args, 'context_strategy', None) if args else None
        context_threshold = getattr(args, 'context_threshold', None) if args else None
        
        if context_auto_compact is True or context_strategy or context_threshold:
            # Enable context management with CLI-specified options
            try:
                from praisonaiagents.context import ManagerConfig
                config_kwargs = {"auto_compact": True}
                if context_strategy:
                    from praisonaiagents.context import OptimizerStrategy
                    strategy_map = {
                        "truncate": OptimizerStrategy.TRUNCATE,
                        "sliding_window": OptimizerStrategy.SLIDING_WINDOW,
                        "prune_tools": OptimizerStrategy.PRUNE_TOOLS,
                        "summarize": OptimizerStrategy.SUMMARIZE,
                        "smart": OptimizerStrategy.SMART,
                    }
                    config_kwargs["strategy"] = strategy_map.get(context_strategy, OptimizerStrategy.SMART)
                if context_threshold:
                    config_kwargs["compact_threshold"] = context_threshold
                workflow.context = ManagerConfig(**config_kwargs)
                print(f"[cyan]Context management enabled (strategy={context_strategy or 'smart'}, threshold={context_threshold or 0.8})[/cyan]")
            except ImportError:
                print("[yellow]Warning: Context management not available[/yellow]")
        
        # Determine workflow input: CLI --var input takes precedence, then the
        # YAML top-level `input:` field (stored on workflow.default_input).
        # An explicit `--var input=` (empty) is respected and NOT replaced by
        # the default; only an absent input key falls back to default_input.
        default_input = getattr(workflow, "default_input", "") or ""
        input_overridden = bool(parsed_vars) and "input" in parsed_vars
        start_input = parsed_vars["input"] if input_overridden else default_input

        # Seed the runtime `{{input}}` variable when it is not overridden via --var
        if start_input and not input_overridden:
            workflow.variables.setdefault("input", start_input)

        if start_input:
            preview = start_input[:80] + ("..." if len(start_input) > 80 else "")
            print(f"[cyan]Workflow input: {preview}[/cyan]")
        else:
            print("[yellow]Warning: no workflow input — {{input}} will be empty unless --var input=... is set[/yellow]")

        # Execute
        print("\n[bold]Executing workflow...[/bold]\n")
        result = workflow.start(start_input)
        
        exit_code = 0
        if result.get("status") == "completed":
            print("\n[green]✅ Workflow completed successfully![/green]")
            
            # Show output
            if result.get("output"):
                print("\n[bold]Output:[/bold]")
                output = result["output"]
                if len(output) > 2000:
                    print(output[:2000] + "...")
                else:
                    print(output)
        else:
            print(f"\n[red]❌ Workflow failed: {result.get('error', 'Unknown error')}[/red]")
            exit_code = 1
        
        # Close the replay trace on completion
        _finish_replay(failed=exit_code != 0)
        if recording is not None:
            print(f"[cyan]📝 Replay trace saved: {run_id}[/cyan]")

        return exit_code

    except FileNotFoundError:
        _finish_replay(failed=True)
        print(f"[red]ERROR: YAML file not found: {yaml_file}[/red]")
        return 1
    except Exception as e:
        _finish_replay(failed=True)
        print(f"[red]ERROR: YAML workflow failed: {e}[/red]")
        import traceback
        traceback.print_exc()
        return 1

def _validate_yaml_workflow(self, yaml_file: str):
    """
    Validate a YAML workflow file.

    Args:
        yaml_file: Path to the YAML workflow file

    Returns:
        ``0`` when the file parses and validates, ``1`` otherwise (a missing
        file or a parse error used to print an error and still exit 0).
    """
    try:
        from praisonaiagents.workflows import YAMLWorkflowParser
        from rich import print
        from rich.table import Table
        from rich.console import Console
        
        console = Console()
        
        if not os.path.exists(yaml_file):
            print(f"[red]ERROR: File not found: {yaml_file}[/red]")
            return 1
        
        print(f"[cyan]Validating: {yaml_file}[/cyan]")
        
        raw_data = _load_raw_yaml(yaml_file)
        if raw_data.get("type") in ("job", "hybrid"):
            from ..features.workflow import WorkflowHandler

            if not raw_data.get("steps"):
                print(_no_steps_error(yaml_file, raw_data))
                return 1
            WorkflowHandler()._validate_job_workflow(raw_data, yaml_file)
            return 0

        # Check for non-canonical names and suggest canonical ones
        suggestions = self._get_canonical_suggestions(raw_data)
        
        parser = YAMLWorkflowParser()
        workflow = parser.parse_file(yaml_file)
        if not workflow.steps:
            print(_no_steps_error(yaml_file, raw_data))
            return 1

        validate_workflow_framework = _fw_workflow_module().validate_workflow_framework
        validate_workflow_framework(
            getattr(workflow, "framework", "praisonai"),
            source=f"workflow file {yaml_file}",
        )
        
        # Show validation results
        table = Table(title="Workflow Validation")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Name", workflow.name)
        table.add_row("Description", getattr(workflow, 'description', 'N/A'))
        table.add_row("Steps", str(len(workflow.steps)))
        table.add_row("Variables", str(len(workflow.variables)))
        table.add_row("Planning", str(workflow.planning))
        table.add_row("Reasoning", str(workflow.reasoning))
        
        console.print(table)
        print("[green]✓ Workflow is valid![/green]")
        
        # Show suggestions for canonical names
        if suggestions:
            print()
            print("[yellow]💡 Suggestions for canonical field names:[/yellow]")
            for suggestion in suggestions:
                print(f"   [dim]•[/dim] {suggestion}")
            print()
            print("[dim]Note: Both old and new names work, but canonical names are recommended.[/dim]")

        return 0

    except Exception as e:
        print(f"[red]✗ Validation failed: {e}[/red]")
        return 1

def _get_canonical_suggestions(self, data: dict) -> list:
    """
    Check for non-canonical field names and return suggestions.
    
    Canonical names (A-I-G-S mnemonic):
    - Agents (not roles)
    - Instructions (not backstory)
    - Goal (same)
    - Steps (not tasks)
    
    Also:
    - name (not topic)
    - action (not description)
    
    Args:
        data: Raw YAML data
        
    Returns:
        List of suggestion strings
    """
    suggestions = []
    
    if not data:
        return suggestions
    
    # Check top-level keys
    if 'roles' in data:
        suggestions.append("Use 'agents' instead of 'roles'")
    
    if 'topic' in data and 'name' not in data:
        suggestions.append("Use 'name' instead of 'topic'")
    
    # Check agent fields
    agents_data = data.get('agents', data.get('roles', {}))
    for agent_id, agent_config in agents_data.items():
        if isinstance(agent_config, dict):
            if 'backstory' in agent_config:
                suggestions.append(f"Agent '{agent_id}': Use 'instructions' instead of 'backstory'")
            
            # Check nested tasks
            if 'tasks' in agent_config:
                suggestions.append(f"Agent '{agent_id}': Use 'steps' at top level instead of nested 'tasks'")
    
    # Check step fields
    steps_data = data.get('steps', [])
    for i, step in enumerate(steps_data):
        if isinstance(step, dict):
            if 'description' in step and 'action' not in step:
                step_name = step.get('name', f'step {i+1}')
                suggestions.append(f"Step '{step_name}': Use 'action' instead of 'description'")
            
            # Check parallel steps
            if 'parallel' in step:
                for j, parallel_step in enumerate(step['parallel']):
                    if isinstance(parallel_step, dict):
                        if 'description' in parallel_step and 'action' not in parallel_step:
                            suggestions.append(f"Parallel step {j+1}: Use 'action' instead of 'description'")
    
    return suggestions

def _create_workflow_from_template(self, template_name: str = None, output_file: str = None):
    """
    Create a workflow from a template.
    
    Uses templates from WorkflowHandler to avoid duplication.
    
    Args:
        template_name: Name of the template
        output_file: Output file path
    """
    from rich import print
    
    # Use templates from WorkflowHandler to avoid duplication
    try:
        from ..features.workflow import WorkflowHandler
        templates = WorkflowHandler.TEMPLATES
    except ImportError:
        print("[red]ERROR: WorkflowHandler not available.[/red]")
        return 1

    if not template_name:
        print("[red]ERROR: Template name required.[/red]")
        print(f"[cyan]Available templates: {', '.join(templates.keys())}[/cyan]")
        return 1

    if template_name not in templates:
        print(f"[red]ERROR: Unknown template: {template_name}[/red]")
        print(f"[cyan]Available templates: {', '.join(templates.keys())}[/cyan]")
        return 1
    
    # Default output file
    if not output_file:
        output_file = f"{template_name}_workflow.yaml"
    
    # Check if file exists
    if os.path.exists(output_file):
        print(f"[red]ERROR: File already exists: {output_file}[/red]")
        return 1

    # Write template
    with open(output_file, 'w') as f:
        f.write(templates[template_name])

    print(f"[green]✓ Created workflow: {output_file}[/green]")
    print(f"[cyan]Run with: praisonai workflow run {output_file}[/cyan]")
    return 0

def _auto_generate_workflow(self, action_args: list):
    """
    Auto-generate a workflow from a topic description.
    
    Args:
        action_args: ["topic description", --pattern, <pattern>, --output, <file.yaml>]
    """
    from rich import print
    
    # Parse arguments
    topic = None
    pattern = "sequential"
    output_file = None
    
    i = 0
    while i < len(action_args):
        if action_args[i] == "--pattern" and i + 1 < len(action_args):
            pattern = action_args[i + 1]
            i += 2
        elif action_args[i] == "--output" and i + 1 < len(action_args):
            output_file = action_args[i + 1]
            i += 2
        elif not action_args[i].startswith("--") and topic is None:
            topic = action_args[i]
            i += 1
        else:
            i += 1
    
    if not topic:
        print('[red]Usage: praisonai workflow auto "topic" --pattern <pattern>[/red]')
        print("[cyan]Patterns: sequential, routing, parallel[/cyan]")
        return 1
    
    # Validate pattern
    valid_patterns = ["sequential", "routing", "parallel", "loop", "orchestrator-workers", "evaluator-optimizer"]
    if pattern not in valid_patterns:
        print(f"[red]Unknown pattern: {pattern}[/red]")
        print(f"[cyan]Valid patterns: {', '.join(valid_patterns)}[/cyan]")
        return 1
    
    # Default output file
    if not output_file:
        safe_name = "".join(c if c.isalnum() else "_" for c in topic[:30]).lower()
        output_file = f"{safe_name}_workflow.yaml"
    
    # Check if file exists
    if os.path.exists(output_file):
        print(f"[red]ERROR: File already exists: {output_file}[/red]")
        return 1

    print(f"[cyan]Generating {pattern} workflow for: {topic}[/cyan]")
    
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.auto')
        WorkflowAutoGenerator = getattr(_mod, 'WorkflowAutoGenerator')
        
        generator = WorkflowAutoGenerator(
            topic=topic,
            workflow_file=output_file
        )
        
        result_path = generator.generate(pattern=pattern)
        
        print(f"[green]✓ Created workflow: {result_path}[/green]")
        print(f"[cyan]Run with: praisonai workflow run {output_file}[/cyan]")
        return 0

    except ImportError:
        print("[red]Auto-generation requires litellm: pip install litellm[/red]")
        return 1
    except Exception as e:
        print(f"[red]Generation failed: {e}[/red]")
        return 1
