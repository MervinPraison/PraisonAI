"""
Tests for the console summary shared by `praisonai batch|docs|examples`.
"""

import json
from pathlib import Path

from typer.testing import CliRunner


def _script(root: Path, name: str, body: str) -> None:
    (root / name).write_text("import praisonaiagents\n" + body, encoding="utf-8")


def _project(root: Path) -> None:
    """One passing, one failing and one expected-to-fail script."""
    _script(root, "a_ok.py", "print('ok')\n")
    _script(root, "b_fail.py", "raise SystemExit(1)\n")
    _script(root, "c_xfail.py", "# praisonai: xfail=known\nraise SystemExit(1)\n")


class TestSummaryLines:
    TOTALS = {
        "passed": 1, "failed": 2, "skipped": 3, "timeout": 4,
        "not_run": 5, "xfail": 6, "total": 21,
    }

    def test_rows_add_up_to_total(self):
        from praisonai.suite_runner.summary import summary_lines

        for ci in (False, True):
            lines = summary_lines(self.TOTALS, ci=ci)
            counts = [int(line.split()[-1]) for line in lines if line.split()[-1].isdigit()]
            assert counts[:-1] == [1, 2, 3, 4, 5, 6]
            assert sum(counts[:-1]) == counts[-1] == 21

    def test_ci_rows_have_no_icons(self):
        from praisonai.suite_runner.summary import summary_lines

        text = "\n".join(summary_lines(self.TOTALS, ci=True))
        assert text.isascii()
        assert "XFAIL:   6" in text and "NOT RUN: 5" in text and "TOTAL:   21" in text


class TestBatchSummary:
    """`praisonai batch` prints the real item count and every status."""

    def _run(self, root: Path, *extra: str):
        from praisonai.cli.commands.batch import app

        return CliRunner().invoke(
            app, ["--path", str(root), "--report-dir", str(root / "rep"), *extra]
        )

    def test_parallel_ci_total_and_xfail(self, tmp_path):
        _project(tmp_path)
        result = self._run(tmp_path, "--ci")

        assert result.exit_code == 1
        assert "  PASSED:  1" in result.output
        assert "  FAILED:  1" in result.output
        assert "  XFAIL:   1" in result.output
        assert "  TOTAL:   3" in result.output

    def test_sequential_total_and_xfail(self, tmp_path):
        _project(tmp_path)
        result = self._run(tmp_path, "--sequential", "--ci", "--no-stream")

        assert result.exit_code == 1
        assert "  XFAIL:   1" in result.output
        assert "  TOTAL:   3" in result.output

    def test_markdown_report_total(self, tmp_path):
        _project(tmp_path)
        self._run(tmp_path, "--ci")

        markdown = (tmp_path / "rep" / "report.md").read_text(encoding="utf-8")
        assert "| **Total** | **3** |" in markdown

    def test_report_command_shows_every_status(self, tmp_path):
        from praisonai.cli.commands.batch import app

        _project(tmp_path)
        self._run(tmp_path, "--ci")
        result = CliRunner().invoke(
            app, ["report", "--dir", str(tmp_path / "rep"), "--format", "full"]
        )

        assert result.exit_code == 0
        assert "XFail:   1" in result.output
        assert "Total:     3" in result.output
        assert "b_fail.py" in result.output.split("FAILURES:")[1]

    def test_report_failures_include_timeouts(self, tmp_path):
        from praisonai.cli.commands.batch import app

        report_dir = tmp_path / "rep"
        report_dir.mkdir()
        (report_dir / "report.json").write_text(
            json.dumps({
                "metadata": {"totals": {
                    "passed": 0, "failed": 0, "skipped": 0, "timeout": 1,
                    "not_run": 0, "xfail": 0, "total": 1,
                }},
                "results": [{
                    "source_path": "slow.py", "status": "timeout",
                    "error_message": "Exceeded 60s timeout",
                }],
            }),
            encoding="utf-8",
        )
        result = CliRunner().invoke(
            app, ["report", "--dir", str(report_dir), "--format", "failures"]
        )

        assert "slow.py" in result.output
        assert "Exceeded 60s timeout" in result.output


def test_report_command_supports_legacy_and_partial_totals(tmp_path):
    from praisonai.cli.commands.batch import app

    for raw in (
        {"totals": {"passed": 2, "total": 3}},
        {"metadata": {"totals": {"passed": 2, "timeout": 1}}},
        {"metadata": {"totals": {}}, "totals": {"passed": 2, "total": 3}},
    ):
        (tmp_path / "report.json").write_text(json.dumps(raw), encoding="utf-8")
        result = CliRunner().invoke(app, ["report", "--dir", str(tmp_path)])

        assert result.exit_code == 0, result.output
        assert result.output.split("Passed:", 1)[1].split()[0] == "2"
        assert result.output.split("XFail:", 1)[1].split()[0] == "0"
        assert "Total:     3" in result.output
