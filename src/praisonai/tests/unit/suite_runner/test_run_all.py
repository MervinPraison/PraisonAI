"""`praisonai docs run-all` and `praisonai examples run-all`: output, exit code and written files."""

import json

import pytest
from typer.testing import CliRunner

LINE = "=" * 80
DASH = "-" * 80
HEAD = "Group                   Total   Passed   Failed     Skip  Timeout    XFail"


def _block(code, directive=""):
    return f"{directive}\n```python\n{code}\n```\n"


@pytest.fixture
def docs(tmp_path):
    from praisonai.cli.commands.docs import app

    root = tmp_path / "docs"
    for name in ("alpha", "beta", "empty"):
        (root / name).mkdir(parents=True)
    (root / "alpha/a.md").write_text(
        _block("import os\nprint('ok')")
        + _block("x = 1")
        + _block("raise ValueError('boom')", "<!-- praisonai: runnable=true -->")
    )
    (root / "beta/b.md").write_text(_block("import os\nprint('ok')", "<!-- praisonai: skip=true -->"))
    (root / "empty/c.md").write_text("no code\n")
    return app, "--docs-path", root


@pytest.fixture
def examples(tmp_path):
    from praisonai.cli.commands.examples import app

    root = tmp_path / "examples"
    for name in ("alpha", "beta"):
        (root / name).mkdir(parents=True)
    (root / "alpha/a_ok.py").write_text("print('ok')\n")
    (root / "alpha/b_xfail.py").write_text("# praisonai: xfail=known\nraise SystemExit(1)\n")
    (root / "beta/ask.py").write_text("input('?')\n")
    return app, "--path", root


def _run(suite, *args):
    app, option, root = suite
    out = root.parent / "rep"
    result = CliRunner().invoke(app, ["run-all", option, str(root), "--report-dir", str(out), *args])
    return result, out


def _table(*rows):
    return "\n".join([DASH, *rows[:-1], DASH, rows[-1]]) + "\n"


DOCS_TABLE = _table(
    "alpha                       3        1        1        0        0        0",
    "beta                        1        0        0        1        0        0",
    "empty                       0        0        0        0        0        0",
    "TOTAL                       4        1        1        1        0        0",
)
EXAMPLES_TABLE = _table(
    "alpha                       2        1        0        0        0        1",
    "beta                        1        0        0        1        0        0",
    "TOTAL                       3        1        0        1        0        1",
)


def test_docs_sequential(docs):
    result, out = _run(docs, "--sequential")

    assert result.exit_code == 1
    rule = "=" * 60
    assert result.output == (
        f"Found 3 groups to process\nMode: sequential\n{rule}\n"
        f"\n{rule}\nGROUP: alpha\n{rule}\n"
        "  [1/3] a.md:0 ✅\n  [2/3] a.md:1 📝\n  [3/3] a.md:2 ❌\n"
        "\n  Summary: ✅1 ❌1 ⏭️0 ⏱️0 📝1 ⚠️0\n"
        f"\n{rule}\nGROUP: beta\n{rule}\n"
        "  [1/1] b.md:0 ⏭️\n"
        "\n  Summary: ✅0 ❌0 ⏭️1 ⏱️0 📝0 ⚠️0\n"
        f"\n{rule}\nGROUP: empty\n{rule}\n"
        "  No items found, skipping\n"
        f"\n{LINE}\nFINAL REPORT - ALL GROUPS\n{LINE}\n\n{HEAD}\n{DOCS_TABLE}"
        f"📄 Consolidated report.json: {out / 'report.json'}\n"
        f"📄 Consolidated report.md: {out / 'report.md'}\n"
        f"📄 Consolidated report.csv: {out / 'report.csv'}\n"
        f"\n📁 Final summary saved to: {out / 'final_summary.json'}\n"
        f"📁 Individual group reports in: {out}\n"
    )


def test_docs_parallel_ci(docs):
    result, out = _run(docs, "--ci", "--workers", "2", "--timeout", "50")

    assert result.exit_code == 1
    before, after = result.output.split("\n\n")
    start, *progress = before.rsplit("\n", 3)
    assert start == f"Found 3 groups to process\nMode: parallel\nWorkers: 2\nTimeout: 50s\n{'=' * 60}"
    assert sorted(progress) == [
        "PASS alpha: PASS:1 FAIL:1 SKIP:0 TIMEOUT:0 XFAIL:0",
        "PASS beta: PASS:0 FAIL:0 SKIP:1 TIMEOUT:0 XFAIL:0",
        "PASS empty: PASS:0 FAIL:0 SKIP:0 TIMEOUT:0 XFAIL:0",
    ]
    assert after == (
        f"{LINE}\nFINAL REPORT - ALL GROUPS\n{LINE}\n{HEAD}\n{DOCS_TABLE}"
        f"Consolidated report.json: {out / 'report.json'}\n"
        f"Consolidated report.md: {out / 'report.md'}\n"
        f"Consolidated report.csv: {out / 'report.csv'}\n"
        f"Final summary: {out / 'final_summary.json'}\n"
        f"Group reports: {out}\n"
    )


def test_docs_reports(docs):
    _, out = _run(docs, "--quiet")

    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("report.*")) == [
        f"{folder}report.{kind}" for folder in ("alpha/", "beta/", "") for kind in ("csv", "json", "md")
    ]
    combined = json.loads((out / "report.json").read_text())
    assert combined["metadata"]["groups_run"] == ["alpha", "beta", "empty"]
    assert [(r["item_id"], r["status"]) for r in combined["results"]] == [
        ("alpha__a__0", "passed"), ("alpha__a__1", "not_run"),
        ("alpha__a__2", "failed"), ("beta__b__0", "skipped"),
    ]
    assert combined["results"][2]["error_message"] == "ValueError: boom"
    summary = json.loads((out / "final_summary.json").read_text())
    assert summary["overall"] == {
        "passed": 1, "failed": 1, "skipped": 1, "timeout": 0, "not_run": 1, "total": 4, "xfail": 0,
    }
    assert sorted(g["group"] for g in summary["groups"]) == ["alpha", "beta", "empty"]


def test_examples_sequential(examples):
    result, out = _run(examples, "--sequential")

    assert result.exit_code == 0
    assert "  [1/2] a_ok.py ✅\n  [2/2] b_xfail.py ⚠️\n\n  Summary: ✅1 ❌0 ⏭️0 ⏱️0 📝0 ⚠️1\n" in result.output
    assert result.output.endswith(
        f"\n{HEAD}\n{EXAMPLES_TABLE}"
        f"\n📁 Final summary saved to: {out / 'final_summary.json'}\n"
        f"📁 Individual group reports in: {out}\n"
    )
    assert (out / "alpha/report.md").exists()
    assert not (out / "report.json").exists()


def test_examples_parallel(examples):
    result, _ = _run(examples)

    assert result.exit_code == 0
    assert "✅ alpha: ✅1 ❌0 ⏭️0 ⏱️0 ⚠️1\n" in result.output
    assert "✅ beta: ✅0 ❌0 ⏭️1 ⏱️0 ⚠️0\n" in result.output


def test_group_error_is_reported_and_counted_as_a_failure(examples, monkeypatch):
    from praisonai.suite_runner.executor import SuiteExecutor

    run = SuiteExecutor.run

    def fail_beta(self, items, **kwargs):
        if self.groups == ["beta"]:
            raise RuntimeError("boom")
        return run(self, items, **kwargs)

    monkeypatch.setattr(SuiteExecutor, "run", fail_beta)
    result, out = _run(examples, "--quiet", "--ci")

    assert result.exit_code == 1  # a group that stops is a failure
    assert "FAIL beta: Error - boom\n" in result.output
    groups = json.loads((out / "final_summary.json").read_text())["groups"]
    assert sorted((g["group"], g["failed"]) for g in groups) == [("alpha", 0), ("beta", 1)]


def test_stats_table(examples):
    app, option, root = examples
    (root / "beta/ask.py").write_text("input('?')\nAgent()\nPraisonAIAgents()\nWorkflow()\n")
    result = CliRunner().invoke(app, ["stats", option, str(root)])

    assert result.output == (
        f"\n📊 Examples Statistics\nPath: {root}\n{LINE}\n"
        "\nGroup                   Total   Runnable    Agent   Agents   Workflow\n"
        f"{DASH}\n"
        "alpha                       2          2        0        0          0\n"
        "beta                        1          0        1        1          1\n"
        f"{DASH}\n"
        "TOTAL                       3          2        1        1          1\n\n"
    )
