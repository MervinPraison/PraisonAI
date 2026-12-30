"""
Eval command group for PraisonAI CLI.

Provides evaluation commands.
"""

import json

import typer

app = typer.Typer(help="Evaluation and testing")


def _load_trace_spans(trace_path):
    """Load trace events from a JSON or JSONL trace artifact.

    Returns a list of event dicts. Raises ValueError on malformed content.
    """
    text = trace_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    # JSON array form
    if text[0] == "[":
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError("trace JSON must be a list of events")
        return data
    # JSONL form (one event per line)
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        events.append(json.loads(line))
    return events


def _spans_to_harness_trace(events):
    """Map trace events to the HarnessEvaluator trace shape.

    Counts one tool call per ``tool_start`` event (the start of each
    invocation) so repeated calls to the same tool are preserved and
    start/end pairs are not double-counted. Falls back to ``tool_end``
    only when a trace emits ends without starts.
    """
    starts = [
        {"name": ev["tool_name"]}
        for ev in events
        if isinstance(ev, dict)
        and ev.get("event_type") == "tool_start"
        and ev.get("tool_name")
    ]
    if starts:
        return {"tool_calls": starts}
    ends = [
        {"name": ev["tool_name"]}
        for ev in events
        if isinstance(ev, dict)
        and ev.get("event_type") == "tool_end"
        and ev.get("tool_name")
    ]
    return {"tool_calls": ends}


@app.command("last-trace")
def eval_last_trace(
    min_tool_calls: int = typer.Option(
        1,
        "--min-tool-calls",
        help="Minimum number of tool calls required to pass (default 1; 0 disables the gate)",
    ),
    json_out: bool = typer.Option(False, "--json", help="Emit result as JSON to stdout"),
):
    """Evaluate the last completed traced run.

    Loads the pointer written by a traced run and grades it with the existing
    harness evaluator. Exits 0 on pass, 1 on fail, 2 when no completed traced
    run is found.

    Examples:
        praisonai eval last-trace
        praisonai eval last-trace --min-tool-calls 1 --json
    """
    try:
        from praisonaiagents.trace import load_last_run_pointer
        from praisonaiagents.eval import HarnessEvaluator
    except ImportError:
        typer.echo("Error: praisonaiagents package required. Install with: pip install praisonaiagents")
        raise typer.Exit(1)

    from pathlib import Path

    pointer = load_last_run_pointer()
    if pointer is None:
        typer.echo(
            "Error: No completed traced run found. "
            "Re-run with a trace sink (e.g. output='actions' / trace config) first."
        )
        raise typer.Exit(2)

    trace_path = Path(pointer["path"])
    if not trace_path.exists():
        typer.echo(f"Error: Trace file no longer exists: {trace_path}")
        raise typer.Exit(2)

    try:
        events = _load_trace_spans(trace_path)
    except (OSError, ValueError) as exc:
        typer.echo(f"Error: Malformed trace file: {exc}")
        raise typer.Exit(1)

    harness_trace = _spans_to_harness_trace(events)
    evaluator = HarnessEvaluator(
        trace=harness_trace,
        min_tool_calls=min_tool_calls,
        name="last-trace",
    )
    result = evaluator.run(print_summary=not json_out)

    if json_out:
        typer.echo(
            json.dumps(
                {
                    "passed": result.passed,
                    "score": result.score,
                    "tool_call_count": result.tool_call_count,
                }
            )
        )

    raise typer.Exit(0 if result.passed else 1)


@app.command("accuracy")
def eval_accuracy(
    agent: str = typer.Argument(..., help="Agent file or name"),
    input_text: str = typer.Option(..., "--input", "-i", help="Input text"),
    expected: str = typer.Option(..., "--expected", "-e", help="Expected output"),
    iterations: int = typer.Option(3, "--iterations", "-n", help="Number of iterations"),
):
    """Run accuracy evaluation."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    # `--iterations` was declared and dropped, so every accuracy run used the
    # wrapper's default of 1 -- while the `performance` sibling below forwards
    # the identical option. `--agent` is a named option on the wrapper's parser,
    # not a positional, so it must be passed as one.
    argv = [
        'eval', 'accuracy',
        '--agent', agent,
        '--input', input_text,
        '--expected', expected,
        '--iterations', str(iterations),
    ]

    run_wrapper_command(argv, feature="eval")


@app.command("performance")
def eval_performance(
    agent: str = typer.Argument(..., help="Agent file or name"),
    iterations: int = typer.Option(50, "--iterations", "-n", help="Number of iterations"),
):
    """Run performance evaluation."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    argv = ['eval', 'performance', '--agent', agent, '--iterations', str(iterations)]
    
    run_wrapper_command(argv, feature="eval")


@app.command("judge")
def eval_judge(
    output: str = typer.Option(None, "--output", "-o", help="Output text to judge"),
    expected: str = typer.Option(None, "--expected", "-e", help="Expected output for accuracy mode"),
    criteria: str = typer.Option(None, "--criteria", "-c", help="Custom criteria for evaluation"),
    model: str = typer.Option(None, "--model", "-m", help="LLM model for judging"),
    threshold: float = typer.Option(7.0, "--threshold", "-t", help="Score threshold for passing"),
    input_file: str = typer.Option(None, "--file", "-f", help="File containing output to judge"),
):
    """
    Judge output using LLM-as-judge.
    
    Examples:
        praisonai eval judge --output "4" --expected "4"
        praisonai eval judge --output "Hello!" --criteria "Response is helpful"
        praisonai eval judge --file output.txt --criteria "Code is correct"
    """
    try:
        from praisonaiagents.eval import Judge, JudgeConfig
    except ImportError:
        typer.echo("Error: praisonaiagents package required. Install with: pip install praisonaiagents")
        raise typer.Exit(1)
    
    # Get output from file if specified
    if input_file:
        try:
            with open(input_file, 'r') as f:
                output = f.read()
        except FileNotFoundError:
            typer.echo(f"Error: File not found: {input_file}")
            raise typer.Exit(1)
    
    if not output:
        typer.echo("Error: Either --output or --file must be provided")
        raise typer.Exit(1)
    
    if not expected and not criteria:
        typer.echo("Error: Either --expected or --criteria must be provided")
        raise typer.Exit(1)
    
    # Create judge with config
    config = JudgeConfig(
        model=model,
        threshold=threshold,
        criteria=criteria,
    )
    judge = Judge(config=config)
    
    # Run evaluation
    typer.echo(f"Judging output (threshold: {threshold})...")
    result = judge.run(output=output, expected=expected, criteria=criteria, print_summary=True)
    
    # Exit with appropriate code
    if result.passed:
        raise typer.Exit(0)
    else:
        raise typer.Exit(1)


@app.command("list-judges")
def list_judges_cmd():
    """List all registered judge types."""
    try:
        from praisonaiagents.eval import list_judges
    except ImportError:
        typer.echo("Error: praisonaiagents package required. Install with: pip install praisonaiagents")
        raise typer.Exit(1)
    
    judges = list_judges()
    typer.echo("Registered Judge Types:")
    for name in judges:
        typer.echo(f"  - {name}")


@app.command("list")
def eval_list():
    """List registered judge types (alias for list-judges)."""
    list_judges_cmd()


def _names(text) -> list:
    return [name.strip() for name in (text or "").split(",") if name.strip()]


def _run_evaluation(method: str, **arguments) -> None:
    """Run one evaluation of the praisonai package and print its result as JSON."""
    import json
    import sys
    from contextlib import redirect_stdout

    from praisonai_code._wrapper_bridge import import_wrapper_module

    try:
        evaluation = import_wrapper_module("praisonai.cli.features.eval")
    except ImportError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)
    with redirect_stdout(sys.stderr):  # the evaluation prints a summary, and stdout is for the JSON
        result = getattr(evaluation.EvalHandler(), method)(**arguments)
    if "error" in result:
        typer.echo(f"Error: {result['error']}", err=True)
        raise typer.Exit(1)
    typer.echo(json.dumps(result, indent=2, default=str))
    outcomes = [case["result"] for case in result["results"]] if method == "run_batch" else [result]
    if any("error" in one or one.get("passed") is False or one.get("status") == "FAILED" for one in outcomes):
        raise typer.Exit(1)


@app.command("reliability")
def eval_reliability(
    agent: str = typer.Option("agents.yaml", "--agent", "-a", help="Agent file"),
    input_text: str = typer.Option(..., "--input", "-i", help="Input text"),
    expected_tools: str = typer.Option(..., "--expected-tools", help="Tools that must be called (comma-separated)"),
    forbidden_tools: str = typer.Option(None, "--forbidden-tools", help="Tools that must not be called (comma-separated)"),
    output: str = typer.Option(None, "--output", "-o", help="Write the result to this file"),
):
    """Check that an agent calls the right tools."""
    _run_evaluation(
        "run_reliability", agent_file=agent, input_text=input_text,
        expected_tools=_names(expected_tools), forbidden_tools=_names(forbidden_tools) or None,
        output_file=output,
    )


@app.command("criteria")
def eval_criteria(
    agent: str = typer.Option("agents.yaml", "--agent", "-a", help="Agent file"),
    input_text: str = typer.Option(..., "--input", "-i", help="Input text"),
    criteria: str = typer.Option(..., "--criteria", "-c", help="What a good answer looks like"),
    scoring: str = typer.Option("numeric", "--scoring", help="numeric or binary"),
    threshold: float = typer.Option(7.0, "--threshold", help="Lowest score that passes (numeric)"),
    iterations: int = typer.Option(1, "--iterations", "-n", min=1, help="Number of iterations"),
    model: str = typer.Option(None, "--model", "-m", help="Model of the judge"),
    output: str = typer.Option(None, "--output", "-o", help="Write the result to this file"),
):
    """Let a model judge an answer by your own criteria."""
    if scoring not in ("numeric", "binary"):
        raise typer.BadParameter("must be numeric or binary", param_hint="--scoring")
    _run_evaluation(
        "run_criteria", agent_file=agent, input_text=input_text, criteria=criteria, scoring_type=scoring,
        threshold=threshold, iterations=iterations, model=model, output_file=output,
    )


@app.command("batch")
def eval_batch(
    agent: str = typer.Option("agents.yaml", "--agent", "-a", help="Agent file"),
    test_file: str = typer.Option(..., "--test-file", "-t", help="JSON file with the test cases"),
    batch_type: str = typer.Option("accuracy", "--batch-type", help="accuracy or criteria"),
    output: str = typer.Option(None, "--output", "-o", help="Write the results to this file"),
):
    """Run the test cases of a file."""
    if batch_type not in ("accuracy", "criteria"):
        raise typer.BadParameter("must be accuracy or criteria", param_hint="--batch-type")
    _run_evaluation("run_batch", agent_file=agent, test_file=test_file, eval_type=batch_type, output_file=output)
