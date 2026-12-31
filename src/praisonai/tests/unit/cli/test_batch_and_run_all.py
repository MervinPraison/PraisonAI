"""Options of ``praisonai batch`` in parallel mode, and failed groups in ``run-all``."""
import json

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands import batch, docs, examples
from praisonai.suite_runner import RunItem, SuiteExecutor
from praisonai.suite_runner.runner import ScriptRunner

SCRIPT = """{directive}
if False:
    from praisonaiagents import Agent
open('ran_{name}', 'w').close()
raise SystemExit({code})
"""


@pytest.fixture
def scripts(tmp_path, monkeypatch):
    """Create scripts that leave a file ``ran_NAME`` behind, and run ``praisonai batch`` on them."""
    monkeypatch.delenv("MISSING_KEY", raising=False)
    folder = tmp_path / "scripts"
    folder.mkdir()

    def write(name, code=0, directive=""):
        (folder / f"{name}.py").write_text(SCRIPT.format(name=name, code=code, directive=directive))

    def run(*options):
        result = CliRunner().invoke(
            batch.app, ["--path", str(folder), "--report-dir", str(tmp_path / "report"), *options]
        )
        return result, sorted(path.name[4:] for path in folder.glob("ran_*"))

    return write, run


def test_max_items(scripts):
    write, run = scripts
    for name in "abc":
        write(name)
    result, ran = run("--max-items", "1")
    assert result.exit_code == 0, result.output
    assert ran == ["a"]


def test_fail_fast(scripts, tmp_path):
    write, run = scripts
    write("a", code=1)
    write("b")
    write("c")
    result, ran = run("--fail-fast", "--workers", "1")
    assert result.exit_code == 1
    assert ran == ["a"]
    report = json.loads((tmp_path / "report" / "report.json").read_text())
    assert [entry["status"] for entry in report["results"]] == ["failed", "skipped", "skipped"]


def test_sequential_fail_fast_stops_at_a_timeout(scripts, tmp_path):
    write, run = scripts
    write("a")
    write("b")
    (tmp_path / "scripts" / "a.py").write_text("import time\nfrom praisonaiagents import Agent\ntime.sleep(30)\n")
    result, ran = run("--fail-fast", "--sequential", "--timeout", "1", "--no-stream")
    assert result.exit_code == 1
    assert ran == []
    report = json.loads((tmp_path / "report" / "report.json").read_text())
    assert [entry["status"] for entry in report["results"]] == ["timeout", "skipped"]


def test_no_report(scripts, tmp_path):
    write, run = scripts
    write("a")
    result, ran = run("--no-report")
    assert (result.exit_code, ran) == (0, ["a"])
    assert not (tmp_path / "report").exists()
    assert "Reports" not in result.output


def test_settings_inside_a_script(scripts):
    write, run = scripts
    write("a", directive="# praisonai: require_env=MISSING_KEY")
    write("b", directive="# praisonai: timeout=1\nimport time; time.sleep(30)")
    result, ran = run()
    assert ran == []
    assert result.exit_code == 1  # b reached its own limit of one second


def test_a_report_is_still_written(scripts, tmp_path):
    write, run = scripts
    write("a")
    result, _ = run()
    assert result.exit_code == 0
    assert (tmp_path / "report" / "report.json").exists()


@pytest.mark.parametrize("module, option, suffix, text", [
    (examples, "--path", ".py", "print('x')\n"),
    (docs, "--docs-path", ".mdx", "```python\nprint('x')\n```\n"),
])
def test_run_all_counts_a_group_that_stops_with_an_error(tmp_path, monkeypatch, module, option, suffix, text):
    for group in ("good", "bad"):
        (tmp_path / "source" / group).mkdir(parents=True)
        (tmp_path / "source" / group / f"one{suffix}").write_text(text)
    paths = []
    real_run = SuiteExecutor.run

    def run(self, items, **kwargs):
        paths.append(self.pythonpath_additions)
        if self.groups == ["bad"]:
            raise RuntimeError("boom")
        return real_run(self, [], **kwargs)

    monkeypatch.setattr(SuiteExecutor, "run", run)
    source = {examples: "ExamplesSource", docs: "DocsSource"}[module]
    monkeypatch.setattr(f"praisonai.suite_runner.{source}.get_pythonpath", lambda self: ["/a/path"])
    report = tmp_path / "report"
    result = CliRunner().invoke(
        module.app, ["run-all", option, str(tmp_path / "source"), "--report-dir", str(report)]
    )
    assert result.exit_code == 1, result.output
    summary = json.loads((report / "final_summary.json").read_text())
    assert summary["overall"]["failed"] == 1
    assert {group["group"]: group.get("error") for group in summary["groups"]} == {"good": None, "bad": "boom"}
    assert paths == [["/a/path"], ["/a/path"]]


def test_timeout_while_streaming_has_a_message(tmp_path):
    script = tmp_path / "slow.py"
    script.write_text("import time\nprint('started', flush=True)\ntime.sleep(30)\n")
    item = RunItem(item_id="slow", suite="batch", group="root", source_path=script, script_path=script)
    result = ScriptRunner(timeout=1, stream_output=True).run(item, on_output=lambda line, stream: None)
    assert (result.status, result.error_message) == ("timeout", "Exceeded 1s timeout")
