"""User-facing CLI literals must survive Rich rendering."""

import ast
import json
import sys
from argparse import Namespace
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from rich import get_console
from rich.console import Console

SRC = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize(
    ("module", "literals"),
    [
        (
            "praisonai-code/praisonai_code/cli/legacy/praison_ai.py",
            (
                'pip install "praisonai[ui]"',
                'pip install "praisonai[call]"',
                *(
                    f'pip install "praisonai-frameworks[{extra}]"'
                    for extra in ("crewai", "autogen", "openai-agents", "agno", "google-adk")
                ),
            ),
        ),
        (
            "praisonai/praisonai/cli/legacy/subcommand_handlers.py",
            (
                "memory clear [short|all]",
                "memory checkpoint [name]",
                "create <name> <command> [args...]",
                "create <name> <cmd> [args...]",
                "[c] Continue anyway",
                "[a] Abort commit",
                "[i] Ignore and add to .gitignore",
                "[y] Use this message and commit",
                "[e] Edit the message",
                "[n] Cancel",
            ),
        ),
        (
            "praisonai-code/praisonai_code/cli/app.py",
            ("pip install 'praisonai[api]'",),
        ),
        (
            "praisonai-code/praisonai_code/cli/commands/retrieval.py",
            ("pip install 'praisonaiagents[knowledge]'",),
        ),
        (
            "praisonai-code/praisonai_code/cli/commands/up.py",
            ("pip install 'praisonai[flow]'", "pip install 'praisonai[langfuse]'"),
        ),
        (
            "praisonai/praisonai/cli/commands/app.py",
            ("pip install 'praisonai[api]'",),
        ),
        (
            "praisonai/praisonai/cli/commands/dashboard.py",
            ("pip install 'praisonai[api]'", 'pip install "praisonai[ui]"'),
        ),
        (
            "praisonai/praisonai/cli/commands/flow.py",
            ("pip install 'praisonai[flow]'",),
        ),
        (
            "praisonai/praisonai/cli/commands/knowledge.py",
            ("pip install 'praisonaiagents[knowledge]'",),
        ),
        (
            "praisonai/praisonai/cli/commands/langfuse.py",
            ("pip install 'praisonai[langfuse]'",),
        ),
        (
            "praisonai/praisonai/cli/commands/rag.py",
            ("pip install 'praisonaiagents[knowledge]'", "pip install 'praisonai[api]'"),
        ),
    ],
)
def test_printed_cli_literals(module, literals):
    # Check each copy without loading optional backends.
    tree = ast.parse((SRC / module).read_text(encoding="utf-8"))
    messages = [
        node.args[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "print")
            or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "print"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "console"
            )
        )
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ]
    for literal in literals:
        matches = [msg for msg in messages if literal in msg.value.replace(r"\[", "[")]
        assert matches, literal
        for msg in matches:
            output = StringIO()
            Console(file=output, width=400, no_color=True).print(msg.value)
            assert literal in output.getvalue(), f"{module}:{msg.lineno}"


@pytest.mark.parametrize(
    "failure", [None, "extraction", "serialization"],
    ids=["success", "extraction-fallback", "serialization-fallback"],
)
def test_metrics_json_is_plain_text(monkeypatch, capsys, failure):
    import praisonaiagents
    from praisonai.cli.features.metrics import MetricsHandler
    from praisonai.cli.main import PraisonAI

    agent = Mock()
    agent.run.return_value = "done"
    agent.start.return_value = "done"
    monkeypatch.setattr(praisonaiagents, "Agent", Mock(return_value=agent))
    model = "provider/model[variant]"
    extract_metrics = Mock(return_value={"model": model, "llm_calls": 1})
    if failure == "extraction":
        detail = "unexpected field [name] and [/bold]"
        extract_metrics.side_effect = RuntimeError(detail)
    elif failure == "serialization":
        detail = "Object of type object is not JSON serializable"
        extract_metrics.return_value["model"] = object()
    monkeypatch.setattr(MetricsHandler, "extract_metrics_from_agent", extract_metrics)
    app = PraisonAI()
    app.args = Namespace(metrics_json=True, quiet=2, no_rules=True, llm=None)

    assert app.handle_direct_prompt("hello") == "done"

    captured = capsys.readouterr()
    if failure:
        assert f"[metrics-json] warning: could not extract metrics: {detail}" in captured.err
    assert json.loads(captured.out.splitlines()[-1]) == {
        "cost_usd": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "model": "unknown" if failure else model,
        "request_count": 0 if failure else 1,
    }


@pytest.mark.parametrize("output_mode", ["json", "jsonl"])
def test_legacy_cli_machine_output_preserves_literal_answer_and_save(
    monkeypatch, capsys, tmp_path, output_mode,
):
    import praisonaiagents
    from praisonai.cli.main import PraisonAI

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(get_console(), "width", 30)
    monkeypatch.setattr(sys, "argv", [
        "praisonai", "-p", "describe", "--output", output_mode, "--save", "--no-rules", "--no-tools",
    ])
    monkeypatch.setattr(PraisonAI, "read_stdin_if_available", lambda self: None)
    monkeypatch.setattr("praisonaiagents.main.register_display_callback", Mock())
    answer = "literal [green]tags[/green] " + "long result " * 8
    agent = Mock()
    agent.start.return_value = answer
    monkeypatch.setattr(praisonaiagents, "Agent", Mock(return_value=agent))

    assert PraisonAI().run() == answer

    captured = capsys.readouterr()
    if output_mode == "json":
        assert json.loads(captured.out)["result"] == answer
        assert "Output saved to:" in captured.err
    else:
        assert captured.out == answer + "\n"
        events = [json.loads(line) for line in captured.err.splitlines() if line.startswith("{")]
        assert [event["type"] for event in events] == ["init", "result"]
        assert "Output saved to:" not in captured.err
    saved, = (tmp_path / "output" / "prompts").glob("*.md")
    assert f"# Output\n\n{answer}\n" in saved.read_text()
