"""
Hybrid Workflow Executor for PraisonAI CLI.

Executes workflows with `type: hybrid` that combine:
- Deterministic steps (run, python, script, action) from JobWorkflowExecutor
- Agent-centric steps (agent, judge, approve) from JobWorkflowExecutor
- Multi-agent workflow steps (using praisonaiagents)

This provides a unified executor that can handle both paradigms in a single workflow.

Usage:
    praisonai workflow run hybrid-workflow.yaml
    praisonai workflow run hybrid-workflow.yaml --dry-run
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .job_workflow import JobWorkflowExecutor, _check_auto_approve, _check_step_condition


class HybridWorkflowExecutor:
    """
    Execute a `type: hybrid` workflow — combines job and agent workflow capabilities.

    Step types (detected by key):
        From JobWorkflowExecutor (deterministic + agent-centric):
            run:     Shell command via subprocess
            python:  Python script file
            script:  Inline Python code
            action:  Built-in or YAML-defined action
            agent:   Single AI agent execution
            judge:   AI quality gate with threshold
            approve: AI or human approval gate

        From Agent Workflows (multi-agent):
            workflow: Execute a multi-agent workflow step
            parallel: Execute multiple steps in parallel
    """

    def __init__(self, data: Dict[str, Any], file_path: str, approval: Any = None):
        self._data = data
        self._file_path = file_path
        self._name = data.get("name", Path(file_path).stem)
        self._description = data.get("description", "")
        self._steps = data.get("steps", [])
        self._agents = data.get("agents", {})
        self._vars = data.get("vars", {})
        self._flag_defs = data.get("flags", {})
        self._cwd = str(Path(file_path).parent.resolve())
        self._approval = approval
        
        # Lazy-loaded executors
        self._job_executor = None

    def _get_job_executor(self):
        """Lazy-load JobWorkflowExecutor for deterministic/agent-centric steps."""
        if self._job_executor is None:
            self._job_executor = JobWorkflowExecutor(
                self._data, self._file_path, approval=self._approval
            )
        else:
            self._job_executor._approval = self._approval
        return self._job_executor

    def run(self, args: List[str]) -> Optional[Dict[str, Any]]:
        """
        Execute the hybrid workflow.

        Args:
            args: Raw CLI args (may contain --dry-run, etc.)

        Returns:
            Result dict with status and step outcomes.
        """
        from .job_workflow import _extract_approval_from_args

        cli_approval = _extract_approval_from_args(args)
        prev_approval = self._approval
        if cli_approval is not None:
            self._approval = cli_approval
            if self._job_executor is not None:
                self._job_executor._approval = self._approval
        try:
            return self._run_impl(args)
        finally:
            self._approval = prev_approval
            if self._job_executor is not None:
                self._job_executor._approval = prev_approval

    def _run_impl(self, args: List[str]) -> Optional[Dict[str, Any]]:
        from rich.console import Console
        from rich.panel import Panel

        console = Console()
        dry_run = "--dry-run" in args
        _validate_job_workflow_steps(self._data, self._file_path, hybrid=self)
        flags = self._parse_flags(args)

        # Header
        mode = "[yellow]DRY RUN[/yellow]" if dry_run else "[green]EXECUTE[/green]"
        console.print(Panel(
            f"[bold]{self._name}[/bold]\n{self._description}",
            title=f"🔀 Hybrid Workflow — {mode}",
            border_style="magenta",
        ))

        if flags:
            flag_str = ", ".join(f"--{k}" for k, v in flags.items() if v)
            console.print(f"  [dim]Flags:[/dim] {flag_str}")
        console.print()

        results: List[Dict[str, Any]] = []
        failed = False

        for i, step in enumerate(self._steps, 1):
            step_name = step.get("name", f"Step {i}")

            # Conditional: if
            condition = step.get("if")
            try:
                if condition and not self._eval_condition(condition, flags, strict=True):
                    console.print(f"  [dim]⊘ {step_name} — skipped (condition false)[/dim]")
                    results.append({"name": step_name, "status": "skipped"})
                    continue
            except ValueError as exc:
                console.print(f"  [red]✗ {step_name}: {exc}[/red]")
                results.append({"name": step_name, "status": "error", "error": str(exc)})
                failed = True
                if not step.get("continue_on_error", False):
                    break
                continue

            # Detect step type and route to appropriate executor
            step_type = self._detect_step_type(step)

            if dry_run:
                display = self._format_dry_run_display(step_type, step)
                console.print(f"  [cyan]● {step_name}[/cyan] — [dim]{display}[/dim]")
                results.append({"name": step_name, "status": "dry-run", "type": step_type})
                continue

            # Execute
            console.print(f"  [bold]▸ {step_name}[/bold] ", end="")
            t0 = time.time()
            
            try:
                if step_type in ("shell", "python", "script", "action", "agent", "judge", "approve"):
                    # Route to JobWorkflowExecutor
                    result = self._execute_job_step(step_type, step, flags)
                elif step_type == "workflow":
                    # Execute multi-agent workflow step
                    result = self._execute_workflow_step(step, flags)
                elif step_type == "parallel":
                    # Execute parallel steps
                    result = self._execute_parallel_step(step, flags)
                else:
                    result = {"ok": False, "error": f"Unknown step type: {step_type}"}
            except Exception as e:
                result = {"ok": False, "error": str(e)}

            elapsed = time.time() - t0

            if result["ok"]:
                console.print(f"[green]✓[/green] [dim]({elapsed:.1f}s)[/dim]")
            else:
                console.print(f"[red]✗[/red] [dim]({elapsed:.1f}s)[/dim]")
                if result.get("error"):
                    console.print(f"    [red]{result['error']}[/red]")
                failed = True

            results.append({
                "name": step_name,
                "status": "ok" if result["ok"] else "error",
                "type": step_type,
                "elapsed": elapsed,
                **({k: v for k, v in result.items() if k not in ("ok",)}),
            })

            # Stop on failure unless continue_on_error
            if not result["ok"] and not step.get("continue_on_error", False):
                break

        # Summary
        console.print()
        if dry_run and not failed:
            console.print(f"[yellow]🔀 Dry run complete — {len(results)} steps planned[/yellow]")
        elif failed:
            console.print("[red]✗ Hybrid workflow failed[/red]")
        else:
            console.print(f"[green]✓ Hybrid workflow completed — {len(results)} steps[/green]")

        return {"name": self._name, "results": results, "ok": not failed, "dry_run": dry_run}

    def _detect_step_type(self, step: Dict) -> str:
        """Detect step type from keys."""
        # Job workflow step types
        if "run" in step:
            return "shell"
        if "python" in step:
            return "python"
        if "script" in step:
            return "script"
        if "action" in step:
            return "action"
        if "agent" in step:
            return "agent"
        if "judge" in step:
            return "judge"
        if "approve" in step:
            return "approve"
        # Hybrid-specific step types
        if "workflow" in step:
            return "workflow"
        if "parallel" in step:
            return "parallel"
        return "unknown"

    @staticmethod
    def _workflow_step_config(step: Dict) -> Any:
        config = step.get("workflow", {})
        return {"agent": config} if isinstance(config, str) else config

    def _format_dry_run_display(self, step_type: str, step: Dict) -> str:
        """Format dry-run display based on step type."""
        if step_type == "agent":
            agent_info = step.get("agent", {})
            if isinstance(agent_info, dict):
                role = agent_info.get("role", "Assistant")
                model = agent_info.get("model", "gpt-6-luna")
                return f"agent: {role} (model: {model})"
            return f"agent: {agent_info}"
        elif step_type == "judge":
            judge_info = step.get("judge", {})
            threshold = judge_info.get("threshold", 7.0) if isinstance(judge_info, dict) else 7.0
            return f"judge: threshold={threshold}"
        elif step_type == "approve":
            approve_info = step.get("approve", {})
            risk = approve_info.get("risk_level", "medium") if isinstance(approve_info, dict) else "medium"
            return f"approve: risk={risk}"
        elif step_type == "workflow":
            workflow_info = self._workflow_step_config(step)
            agent_ref = workflow_info.get("agent", "unknown") if isinstance(workflow_info, dict) else workflow_info
            return f"workflow: agent={agent_ref}"
        elif step_type == "parallel":
            parallel_steps = step.get("parallel", [])
            return f"parallel: {len(parallel_steps)} steps"
        elif step_type == "shell":
            cmd = step.get("run", "")
            return f"shell: {cmd[:60]}..." if len(cmd) > 60 else f"shell: {cmd}"
        else:
            return f"{step_type}"

    def _execute_job_step(self, step_type: str, step: Dict, flags: Dict) -> Dict:
        """Execute a step using JobWorkflowExecutor."""
        executor = self._get_job_executor()
        
        # Get the target based on step type
        type_to_key = {
            "shell": "run",
            "python": "python",
            "script": "script",
            "action": "action",
            "agent": "agent",
            "judge": "judge",
            "approve": "approve",
        }
        key = type_to_key.get(step_type)
        target = step.get(key)
        
        return executor._execute_step(step_type, target, step, flags)

    def _resolve_workflow_agent(self, step: Dict) -> tuple:
        config = self._workflow_step_config(step)
        reference = config.get("agent") if isinstance(config, dict) else None
        if not isinstance(reference, str) or not reference.strip():
            raise ValueError("Workflow step requires 'agent' reference")

        agent = self._agents.get(reference) if isinstance(self._agents, dict) else None
        if not isinstance(agent, dict) or not agent:
            raise ValueError(f"Agent not found: {reference}")
        return config, reference, agent

    def _execute_workflow_step(self, step: Dict, flags: Dict) -> Dict:
        """Execute a multi-agent workflow step."""
        try:
            workflow_config, agent_ref, agent_config = self._resolve_workflow_agent(step)
            from praisonaiagents import Agent
            from .job_workflow import _resolve_step_approval

            agent_kwargs: Dict[str, Any] = {
                "name": agent_config.get("name", agent_ref),
                "role": agent_config.get("role", "Assistant"),
                "instructions": agent_config.get("instructions", ""),
                "llm": agent_config.get("model", "gpt-6-luna"),
            }
            step_approval = (
                self._approval if self._approval is not None else agent_config.get("approval")
            )
            resolved_approval = _resolve_step_approval(step_approval)
            if resolved_approval is not None:
                agent_kwargs["approval"] = resolved_approval
            agent = Agent(**agent_kwargs)
            from ._approval_bridge import attach_file_permissions
            attach_file_permissions(agent, agent_config, self._data)
            
            action = workflow_config.get("action", agent_config.get("goal", ""))
            result = agent.chat(action)
            
            return {"ok": True, "output": str(result) if result else ""}
            
        except ImportError:
            return {"ok": False, "error": "praisonaiagents not installed"}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    def _execute_parallel_step(self, step: Dict, flags: Dict) -> Dict:
        """Execute multiple steps in parallel."""
        parallel_steps = step.get("parallel", [])
        
        if not parallel_steps:
            return {"ok": True, "output": "No parallel steps to execute"}
        
        # For now, execute sequentially (true parallelism would require asyncio)
        # This maintains compatibility while providing the parallel syntax
        results = []
        all_ok = True
        
        executed = 0
        for sub_step in parallel_steps:
            condition = sub_step.get("if")
            try:
                if condition and not self._eval_condition(condition, flags, strict=True):
                    results.append({"ok": True, "status": "skipped"})
                    continue
            except ValueError as exc:
                results.append({"ok": False, "error": str(exc)})
                all_ok = False
                continue
            step_type = self._detect_step_type(sub_step)
            executed += 1
            
            if step_type in ("shell", "python", "script", "action", "agent", "judge", "approve"):
                result = self._execute_job_step(step_type, sub_step, flags)
            elif step_type == "workflow":
                result = self._execute_workflow_step(sub_step, flags)
            else:
                result = {"ok": False, "error": f"Unknown step type in parallel: {step_type}"}
            
            results.append(result)
            if not result.get("ok"):
                all_ok = False
        
        return {
            "ok": all_ok,
            "results": results,
            "output": f"Executed {executed} parallel steps",
        }

    # Flags and conditions are read exactly as in a job workflow
    _parse_flags = JobWorkflowExecutor._parse_flags
    _eval_condition = JobWorkflowExecutor._eval_condition
    _safe_eval_ast = JobWorkflowExecutor._safe_eval_ast


def _validate_job_workflow_steps(
    data: dict, file_path: str, *,
    hybrid: Optional[HybridWorkflowExecutor] = None,
    job: Optional[JobWorkflowExecutor] = None,
) -> None:
    """Check job and hybrid step shapes using the same detectors as execution."""
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Workflow has no steps to run. Add a non-empty steps list.")

    if job is None:
        if hybrid is None and data.get("type") == "hybrid":
            hybrid = HybridWorkflowExecutor(data, file_path)
        job = hybrid._get_job_executor() if hybrid else JobWorkflowExecutor(data, file_path)

    def validate_step(step: object, label: str, *, allow_parallel: bool) -> None:
        if not isinstance(step, dict):
            raise ValueError(f"{label} must be a mapping.")
        try:
            _check_step_condition(step)
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc

        kind, target = job._detect_step_type(step)
        if kind in ("agent", "judge", "approve"):
            if not isinstance(target, (str, dict)):
                raise ValueError(f"{label} {kind} must be a string or mapping.")
            if kind == "approve":
                try:
                    _check_auto_approve(target)
                except ValueError as exc:
                    raise ValueError(f"{label}: {exc}") from exc
            return
        if kind is not None:
            if not isinstance(target, str):
                raise ValueError(f"{label} {kind} must be a string.")
            if kind == "shell" and not target.strip():
                raise ValueError(f"{label} run command must not be blank.")
            return

        hybrid_kind = hybrid._detect_step_type(step) if hybrid else "unknown"
        if hybrid_kind == "workflow":
            try:
                hybrid._resolve_workflow_agent(step)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
            return
        if hybrid_kind != "parallel" or not allow_parallel:
            raise ValueError(f"{label} has an unknown step type.")

        siblings = step["parallel"]
        if not isinstance(siblings, list):
            raise ValueError(f"{label} parallel steps must be a list.")
        for part, sibling in enumerate(siblings, 1):
            validate_step(sibling, f"{label}.{part}", allow_parallel=False)

    for index, step in enumerate(steps, 1):
        validate_step(step, f"Step {index}", allow_parallel=True)
