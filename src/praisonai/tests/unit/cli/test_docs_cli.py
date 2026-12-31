"""CLI integration tests for praisonai docs commands."""


class TestCLIIntegration:
    """Tests for CLI command integration."""

    def test_docs_list_command(self, tmp_path):
        """Test 'praisonai docs list' command."""
        from typer.testing import CliRunner

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "test.mdx").write_text("# Test\n```python\nprint(1)\n```")

        from praisonai.cli.commands.docs import app

        runner = CliRunner()
        result = runner.invoke(app, ["list", "--docs-path", str(docs_dir)])

        assert result.exit_code == 0
        assert "test.mdx" in result.stdout

    def test_docs_run_dry_run(self, tmp_path):
        """Test 'praisonai docs run --dry-run' command."""
        from typer.testing import CliRunner

        docs_dir = tmp_path / "docs"
        docs_dir.mkdir()
        (docs_dir / "test.mdx").write_text("""# Test
```python
from os import getcwd
print(getcwd())
```
""")

        from praisonai.cli.commands.docs import app

        runner = CliRunner()
        result = runner.invoke(
            app,
            [
                "run",
                "--docs-path",
                str(docs_dir),
                "--dry-run",
                "--report-dir",
                str(tmp_path / "reports"),
            ],
        )
        assert result.exit_code == 0

        report_path = tmp_path / "reports" / "report.json"
        assert report_path.exists()
        import json

        report = json.loads(report_path.read_text())
        dry_run_results = [
            r for r in report["results"] if r.get("skip_reason") == "Dry run"
        ]
        assert dry_run_results
        assert all(r["status"] == "not_run" for r in dry_run_results)


def _make_fake_docs_generator():
    """Build a lightweight stand-in for praisonai_tools.docs_generator.generator."""
    from enum import Enum
    from pathlib import Path
    from types import SimpleNamespace

    calls = {
        "ref_init": [],
        "parser_init": [],
        "mdx_init": [],
        "parsed": [],
        "used_by": [],
        "generated": [],
        "update_nav": [],
    }

    class LayoutType(Enum):
        LEGACY = "legacy"
        GRANULAR = "granular"

    class FakeReferenceDocsGenerator:
        def __init__(self, docs_root: str = "", source_root=None, layout=LayoutType.GRANULAR):
            calls["ref_init"].append((Path(docs_root), source_root, layout))
            self.docs_root = Path(docs_root)
            self.layout = layout
            self.paths = {
                "praisonaiagents": {
                    "source": Path("src/praisonai-agents/praisonaiagents"),
                    "output": self.docs_root / "docs/sdk/reference/praisonaiagents",
                    "import_prefix": "praisonaiagents",
                    "badge_color": "blue",
                    "badge_text": "AI Agent",
                    "title_suffix": " • AI Agent SDK",
                },
            }

        def update_docs_json(self, package_name: str, generated_pages):
            calls["update_nav"].append((package_name, list(generated_pages)))

    class FakePythonDocParser:
        def __init__(self, package_path: Path, package_name: str):
            calls["parser_init"].append((package_path, package_name))
            self.package_path = package_path
            self.package_name = package_name

        def get_modules(self):
            return [
                f"{self.package_name}.greet",
                f"{self.package_name}.other",
                f"{self.package_name}.__pycache__",
            ]

        def parse_module(self, module_path: str):
            calls["parsed"].append(module_path)
            short = module_path.split(".")[-1]
            return SimpleNamespace(name=module_path, short_name=short)

    class FakeMDXGenerator:
        def __init__(self, output_dir: Path, package_name: str, config, layout=LayoutType.GRANULAR, docs_root=None):
            calls["mdx_init"].append((output_dir, package_name, dict(config), layout, docs_root))
            self.output_dir = output_dir
            self.layout = layout
            self.docs_root = docs_root or output_dir
            self.generated_files = set()

        def _build_used_by_index(self, modules):
            calls["used_by"].append([m.name for m in modules])

        def generate_module_doc(self, info, dry_run: bool = False):
            calls["generated"].append((info.name, dry_run))
            mod_file = self.output_dir / "modules" / f"{info.short_name}.mdx"
            if not dry_run:
                mod_file.parent.mkdir(parents=True, exist_ok=True)
                mod_file.write_text(f"# {info.short_name}\n")
                rel = mod_file.relative_to(self.docs_root).with_suffix("").as_posix()
                self.generated_files.add(rel)
            return [mod_file]

    module = SimpleNamespace(
        LayoutType=LayoutType,
        ReferenceDocsGenerator=FakeReferenceDocsGenerator,
        PythonDocParser=FakePythonDocParser,
        MDXGenerator=FakeMDXGenerator,
        SKIP_MODULES=["__pycache__"],
    )
    return module, calls


class TestDocsGenerate:
    """Tests for 'praisonai docs generate' delegation to the present generator."""

    def test_docs_generate_delegates_to_present_generator(self, tmp_path, monkeypatch):
        """'praisonai docs generate' delegates to ReferenceDocsGenerator (granular) instead of the legacy script."""
        import subprocess

        from praisonai.cli.commands import docs as docs_cmd
        from typer.testing import CliRunner

        fake_gen, calls = _make_fake_docs_generator()
        monkeypatch.setattr(docs_cmd, "_load_reference_docs_generator", lambda: fake_gen)

        def _forbid_subprocess(*args, **kwargs):
            raise AssertionError("docs generate must not shell out to the legacy script")

        monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

        pkg_dir = tmp_path / "praisonaiagents"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text("")
        out_dir = tmp_path / "docs_repo" / "docs" / "sdk" / "reference" / "praisonaiagents"

        runner = CliRunner()
        result = runner.invoke(
            docs_cmd.app,
            [
                "generate",
                "--package", str(pkg_dir),
                "--output", str(out_dir),
                "--module", "greet",
                "--force",
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert len(calls["ref_init"]) == 1
        assert calls["ref_init"][0][2] == fake_gen.LayoutType.GRANULAR
        assert calls["parser_init"] == [(pkg_dir.resolve(), "praisonaiagents")]
        assert calls["parsed"] == ["praisonaiagents.greet"]
        assert calls["used_by"] == [["praisonaiagents.greet"]]
        assert calls["generated"] == [("praisonaiagents.greet", False)]
        assert calls["update_nav"] == []
        assert (out_dir / "modules" / "greet.mdx").exists()

    def test_docs_generate_update_nav_and_dry_run(self, tmp_path, monkeypatch):
        """--update-nav calls update_docs_json on writes, and skips it during --dry-run."""
        from praisonai.cli.commands import docs as docs_cmd
        from typer.testing import CliRunner

        fake_gen, calls = _make_fake_docs_generator()
        monkeypatch.setattr(docs_cmd, "_load_reference_docs_generator", lambda: fake_gen)

        pkg_dir = tmp_path / "praisonaiagents"
        pkg_dir.mkdir()
        docs_repo = tmp_path / "PraisonAIDocs"
        (docs_repo / "docs").mkdir(parents=True)
        (docs_repo / "docs" / "docs.json").write_text("{}")
        out_dir = docs_repo / "docs" / "sdk" / "reference" / "praisonaiagents"

        runner = CliRunner()

        dry_res = runner.invoke(
            docs_cmd.app,
            [
                "generate",
                "--package", str(pkg_dir),
                "--output", str(out_dir),
                "--dry-run",
                "--update-nav",
            ],
        )
        assert dry_res.exit_code == 0, dry_res.stdout
        assert calls["update_nav"] == []
        assert all(is_dry for _, is_dry in calls["generated"])
        assert not out_dir.exists()

        real_res = runner.invoke(
            docs_cmd.app,
            [
                "generate",
                "--package", str(pkg_dir),
                "--output", str(out_dir),
                "--update-nav",
            ],
        )
        assert real_res.exit_code == 0, real_res.stdout
        assert calls["ref_init"][-1][0] == docs_repo.resolve()
        assert calls["update_nav"] == [
            (
                "praisonaiagents",
                [
                    "docs/sdk/reference/praisonaiagents/modules/greet",
                    "docs/sdk/reference/praisonaiagents/modules/other",
                ],
            )
        ]

    def test_docs_generate_missing_praisonai_tools_shows_install_hint(self, tmp_path, monkeypatch):
        """Missing praisonai-tools reports an actionable install hint without hardcoded paths."""
        from praisonai.cli.commands import docs as docs_cmd
        from typer.testing import CliRunner

        def _raise_import_error():
            raise ImportError("No module named 'praisonai_tools'")

        monkeypatch.setattr(docs_cmd, "_load_reference_docs_generator", _raise_import_error)

        pkg_dir = tmp_path / "praisonaiagents"
        pkg_dir.mkdir()
        out_dir = tmp_path / "out"

        runner = CliRunner()
        result = runner.invoke(
            docs_cmd.app,
            ["generate", "--package", str(pkg_dir), "--output", str(out_dir)],
        )

        assert result.exit_code == 2
        assert "praisonai-tools" in result.stdout
        assert "/Users/praison" not in result.stdout

    def test_docs_generate_default_paths_not_hardcoded(self, tmp_path, monkeypatch):
        """Default package and output paths auto-detect dynamically instead of hardcoding /Users/praison."""
        from pathlib import Path

        from praisonai.cli.commands import docs as docs_cmd

        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

        pkg_path = docs_cmd._get_default_sdk_package_path()
        out_path = docs_cmd._get_default_sdk_output_path()

        assert pkg_path.exists()
        assert pkg_path.name == "praisonaiagents"
        assert out_path == tmp_path / "PraisonAIDocs" / "docs" / "sdk" / "reference" / "praisonaiagents"

    def test_docs_generate_writes_published_granular_reference_format(self, tmp_path):
        """End-to-end check against real praisonai_tools generator when installed."""
        import pytest
        from praisonai.cli.commands import docs as docs_cmd
        from typer.testing import CliRunner

        pytest.importorskip("praisonai_tools.docs_generator.generator")

        pkg_dir = tmp_path / "praisonaiagents"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text(
            "_LAZY_IMPORTS = {'Greeter': ('praisonaiagents.greet', 'Greeter')}\n"
        )
        (pkg_dir / "greet.py").write_text(
            '"""Greeting utilities."""\n\n'
            "class Greeter:\n"
            '    """Says hello."""\n'
            "    def __init__(self, name: str):\n"
            "        self.name = name\n\n"
            "    def hello(self) -> str:\n"
            '        """Return greeting."""\n'
            "        return f'Hello {self.name}'\n\n"
            "def say_hi(name: str) -> str:\n"
            '    """Quick greeting."""\n'
            "    return f'Hi {name}'\n"
        )

        out_dir = tmp_path / "docs_repo" / "docs" / "sdk" / "reference" / "praisonaiagents"

        runner = CliRunner()
        result = runner.invoke(
            docs_cmd.app,
            ["generate", "--package", str(pkg_dir), "--output", str(out_dir)],
        )

        assert result.exit_code == 0, result.stdout
        assert not (out_dir / "greet.mdx").exists()
        assert (out_dir / "modules" / "greet.mdx").exists()
        assert (out_dir / "classes" / "Greeter.mdx").exists()
        assert (out_dir / "functions" / "Greeter-hello.mdx").exists()
        assert (out_dir / "functions" / "say_hi.mdx").exists()

        class_mdx = (out_dir / "classes" / "Greeter.mdx").read_text()
        assert "sidebarTitle:" in class_mdx
        assert "<Badge" in class_mdx
        assert "<ParamField" in class_mdx
