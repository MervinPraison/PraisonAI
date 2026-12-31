"""
Unit tests for Documentation Parity Generator and Extractors.

Guards against overwriting DOCS_PARITY.md / DOCS_PARITY.json with zero counts
when PraisonAIDocs is missing, unreadable, empty, or incomplete.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest


def _make_parity_repo(root: Path) -> Path:
    """Create a minimal monorepo with Python, TypeScript, and Rust exports."""
    py_dir = root / "src" / "praisonai-agents" / "praisonaiagents"
    py_dir.mkdir(parents=True, exist_ok=True)
    (py_dir / "__init__.py").write_text(
        "_LAZY_IMPORTS = {\n"
        "    'Agent': ('praisonaiagents.agent.agent', 'Agent'),\n"
        "}\n"
        "__all__ = ['Agent']\n",
        encoding="utf-8",
    )

    ts_dir = root / "src" / "praisonai-ts" / "src"
    ts_dir.mkdir(parents=True, exist_ok=True)
    (ts_dir / "index.ts").write_text(
        "export { Agent } from './agent';\n",
        encoding="utf-8",
    )
    (ts_dir / "agent.ts").write_text("export class Agent {}\n", encoding="utf-8")

    rust_dir = root / "src" / "praisonai-rust" / "praisonai" / "src"
    rust_dir.mkdir(parents=True, exist_ok=True)
    (rust_dir / "lib.rs").write_text("pub use agent::{Agent};\n", encoding="utf-8")

    return root


def _substantial_mdx(title: str = "Agent") -> str:
    """Return an MDX page above MIN_DOC_LINES (50 lines)."""
    body = "\n".join(f"Line {i} documenting {title}." for i in range(60))
    return f"---\ntitle: {title}\n---\n\n# {title}\n\n{body}\n"


def _make_valid_docs(docs_root: Path) -> Path:
    """Create a minimal valid docs tree for Python, TypeScript, and Rust."""
    (docs_root / "features").mkdir(parents=True, exist_ok=True)
    (docs_root / "features" / "agent.mdx").write_text(
        _substantial_mdx("Agent"), encoding="utf-8"
    )
    (docs_root / "js").mkdir(parents=True, exist_ok=True)
    (docs_root / "js" / "agent.mdx").write_text(
        _substantial_mdx("Agent"), encoding="utf-8"
    )
    (docs_root / "rust").mkdir(parents=True, exist_ok=True)
    (docs_root / "rust" / "agent.mdx").write_text(
        _substantial_mdx("Agent"), encoding="utf-8"
    )
    return docs_root


def _seed_existing_outputs(repo: Path) -> dict[Path, str]:
    """Write sentinel parity files so tests can assert they are never overwritten."""
    sentinels = {
        repo / "src" / "praisonai-agents" / "DOCS_PARITY.md": "# Sentinel Python Parity 100%\n",
        repo / "src" / "praisonai-ts" / "DOCS_PARITY.md": "# Sentinel TS Parity 100%\n",
        repo / "src" / "praisonai-rust" / "DOCS_PARITY.md": "# Sentinel Rust Parity 100%\n",
        repo / "src" / "praisonai-agents" / "DOCS_PARITY.json": '{"sentinel": "python"}\n',
        repo / "src" / "praisonai-ts" / "DOCS_PARITY.json": '{"sentinel": "ts"}\n',
        repo / "src" / "praisonai-rust" / "DOCS_PARITY.json": '{"sentinel": "rust"}\n',
    }
    for path, content in sentinels.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return sentinels


def _assert_sentinels_untouched(sentinels: dict[Path, str]) -> None:
    for path, expected in sentinels.items():
        assert path.read_text(encoding="utf-8") == expected, f"{path} was overwritten!"


def _script_path() -> Path:
    return Path(__file__).resolve().parents[3] / "scripts" / "generate_docs_parity.py"


class TestDocsRootDiscovery:
    """Docs parity modules must not fall back to machine-specific home paths."""

    def test_no_personal_fallback_path_in_docs_parity_source(self):
        from praisonai._dev import parity

        pkg_dir = Path(parity.__file__).parent
        docs_modules = [
            "docs_extractor.py",
            "docs_generator.py",
            "python_docs_extractor.py",
            "ts_docs_extractor.py",
            "rust_docs_extractor.py",
        ]
        offenders = [
            name
            for name in docs_modules
            if "/Users/praison" in (pkg_dir / name).read_text(encoding="utf-8")
        ]
        assert offenders == []

    def test_default_docs_root_raises_when_checkout_absent(self, tmp_path):
        from praisonai._dev.parity.docs_generator import DocsParityGenerator

        repo = _make_parity_repo(tmp_path / "repo")
        with pytest.raises(FileNotFoundError, match="--docs-root"):
            DocsParityGenerator(docs_root=None, repo_root=repo)

    def test_default_docs_root_finds_sibling_and_nested_checkouts(self, tmp_path):
        from praisonai._dev.parity.docs_generator import DocsParityGenerator

        repo = _make_parity_repo(tmp_path / "repo")
        sibling_docs = _make_valid_docs(tmp_path / "PraisonAIDocs" / "docs")
        assert DocsParityGenerator(repo_root=repo).docs_root == sibling_docs.resolve()

        nested_docs = _make_valid_docs(repo / "PraisonAIDocs" / "docs")
        assert DocsParityGenerator(repo_root=repo).docs_root == nested_docs.resolve()


class TestMissingAndEmptyDocsRefused:
    """Missing, unreadable, or empty docs must fail fast and never overwrite files."""

    def test_missing_docs_dir_raises_and_preserves_existing_outputs(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        missing_docs = tmp_path / "does-not-exist" / "docs"

        with pytest.raises(FileNotFoundError):
            generate_docs_parity(
                docs_root=missing_docs,
                repo_root=repo,
                target="all",
                include_json=True,
            )

        _assert_sentinels_untouched(sentinels)

    def test_empty_docs_dir_raises_and_preserves_existing_outputs(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        empty_docs = tmp_path / "empty-docs"
        empty_docs.mkdir()

        with pytest.raises(RuntimeError, match="0 documentation topics"):
            generate_docs_parity(
                docs_root=empty_docs,
                repo_root=repo,
                target="python",
                include_json=True,
            )

        _assert_sentinels_untouched(sentinels)

    def test_empty_sdk_subdir_raises_and_does_not_partially_overwrite(self, tmp_path):
        """If Python & TS docs exist but Rust docs dir is empty, no file is written."""
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        partial_docs = tmp_path / "partial-docs"
        (partial_docs / "features").mkdir(parents=True)
        (partial_docs / "features" / "agent.mdx").write_text(
            _substantial_mdx("Agent"), encoding="utf-8"
        )
        (partial_docs / "js").mkdir(parents=True)
        (partial_docs / "js" / "agent.mdx").write_text(
            _substantial_mdx("Agent"), encoding="utf-8"
        )
        (partial_docs / "rust").mkdir(parents=True)  # exists, but empty

        with pytest.raises(RuntimeError, match="0 documentation topics"):
            generate_docs_parity(
                docs_root=partial_docs,
                repo_root=repo,
                target="all",
                include_json=True,
            )

        _assert_sentinels_untouched(sentinels)

    def test_missing_ts_or_rust_subdir_raises(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        docs = tmp_path / "py-only-docs"
        (docs / "features").mkdir(parents=True)
        (docs / "features" / "agent.mdx").write_text(
            _substantial_mdx("Agent"), encoding="utf-8"
        )

        with pytest.raises(FileNotFoundError):
            generate_docs_parity(docs_root=docs, repo_root=repo, target="ts")
        with pytest.raises(FileNotFoundError):
            generate_docs_parity(docs_root=docs, repo_root=repo, target="rust")

        _assert_sentinels_untouched(sentinels)

    def test_file_as_docs_root_raises_not_a_directory(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        not_a_dir = tmp_path / "docs.txt"
        not_a_dir.write_text("not a directory", encoding="utf-8")

        with pytest.raises(NotADirectoryError):
            generate_docs_parity(docs_root=not_a_dir, repo_root=repo, target="python")

        _assert_sentinels_untouched(sentinels)

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root bypasses chmod 000 permission checks",
    )
    def test_unreadable_docs_dir_raises_permission_error(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        unreadable = _make_valid_docs(tmp_path / "unreadable-docs")

        os.chmod(unreadable, 0o000)
        try:
            with pytest.raises(PermissionError):
                generate_docs_parity(
                    docs_root=unreadable, repo_root=repo, target="python"
                )
        finally:
            os.chmod(unreadable, 0o755)

        _assert_sentinels_untouched(sentinels)

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root bypasses chmod 000 permission checks",
    )
    def test_unreadable_mdx_file_raises_and_preserves_existing_outputs(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        docs = _make_valid_docs(tmp_path / "docs")
        unreadable_py = docs / "features" / "agent.mdx"
        unreadable_ts = docs / "js" / "agent.mdx"

        os.chmod(unreadable_py, 0o000)
        try:
            with pytest.raises(PermissionError):
                generate_docs_parity(
                    docs_root=docs, repo_root=repo, target="python", include_json=True
                )
        finally:
            os.chmod(unreadable_py, 0o644)

        os.chmod(unreadable_ts, 0o000)
        try:
            with pytest.raises(PermissionError):
                generate_docs_parity(
                    docs_root=docs, repo_root=repo, target="ts", include_json=True
                )
        finally:
            os.chmod(unreadable_ts, 0o644)

        _assert_sentinels_untouched(sentinels)

    @pytest.mark.skipif(
        hasattr(os, "geteuid") and os.geteuid() == 0,
        reason="root bypasses chmod 000 permission checks",
    )
    def test_unreadable_subdir_raises_and_preserves_existing_outputs(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        docs = _make_valid_docs(tmp_path / "docs")
        (docs / "index.mdx").write_text(_substantial_mdx("Index"), encoding="utf-8")
        nested_dir = docs / "features" / "nested"
        nested_dir.mkdir(parents=True)
        (nested_dir / "deep.mdx").write_text(_substantial_mdx("Deep"), encoding="utf-8")

        # Unreadable nested subdirectory during os.walk traversal
        os.chmod(nested_dir, 0o000)
        try:
            with pytest.raises(PermissionError):
                generate_docs_parity(
                    docs_root=docs, repo_root=repo, target="python", include_json=True
                )
        finally:
            os.chmod(nested_dir, 0o755)

        # Unreadable top-level PYTHON_DOC_DIRECTORIES entry with a readable root .mdx
        features_dir = docs / "features"
        os.chmod(features_dir, 0o000)
        try:
            with pytest.raises(PermissionError):
                generate_docs_parity(
                    docs_root=docs, repo_root=repo, target="python", include_json=True
                )
        finally:
            os.chmod(features_dir, 0o755)

        _assert_sentinels_untouched(sentinels)

    def test_lone_root_mdx_with_missing_python_subdirs_raises_and_preserves_outputs(
        self, tmp_path
    ):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        docs = tmp_path / "root-only-docs"
        docs.mkdir()
        (docs / "index.mdx").write_text(_substantial_mdx("Index"), encoding="utf-8")

        with pytest.raises(RuntimeError, match="0 documentation topics"):
            generate_docs_parity(
                docs_root=docs, repo_root=repo, target="python", include_json=True
            )

        _assert_sentinels_untouched(sentinels)

    def test_lone_root_mdx_with_empty_python_subdirs_raises_and_preserves_outputs(
        self, tmp_path
    ):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        docs = tmp_path / "empty-subdirs-docs"
        (docs / "features").mkdir(parents=True)
        (docs / "concepts").mkdir(parents=True)
        (docs / "index.mdx").write_text(_substantial_mdx("Index"), encoding="utf-8")

        with pytest.raises(RuntimeError, match="0 documentation topics"):
            generate_docs_parity(
                docs_root=docs, repo_root=repo, target="python", include_json=True
            )

        _assert_sentinels_untouched(sentinels)

    def test_check_mode_fails_on_missing_and_empty_docs(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        _seed_existing_outputs(repo)
        missing = tmp_path / "missing"
        empty = tmp_path / "empty"
        empty.mkdir()

        with pytest.raises(FileNotFoundError):
            generate_docs_parity(
                docs_root=missing, repo_root=repo, target="all", check=True
            )
        with pytest.raises(RuntimeError, match="0 documentation topics"):
            generate_docs_parity(
                docs_root=empty, repo_root=repo, target="python", check=True
            )

    def test_direct_writer_and_scaffold_methods_refuse_missing_and_empty_docs(self, tmp_path):
        from praisonai._dev.parity.docs_generator import DocsParityGenerator

        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        missing = tmp_path / "missing"
        gen_missing = DocsParityGenerator(docs_root=missing, repo_root=repo)

        with pytest.raises(FileNotFoundError):
            gen_missing.write_python_markdown()
        with pytest.raises(FileNotFoundError):
            gen_missing.write_python_json()
        with pytest.raises(FileNotFoundError):
            gen_missing.write_typescript_markdown()
        with pytest.raises(FileNotFoundError):
            gen_missing.write_rust_markdown()
        with pytest.raises(FileNotFoundError):
            gen_missing.scaffold_typescript_docs()

        assert not missing.exists()
        _assert_sentinels_untouched(sentinels)

    def test_cli_exits_nonzero_and_preserves_files_on_missing_or_empty_docs(self, tmp_path):
        repo = _make_parity_repo(tmp_path / "repo")
        sentinels = _seed_existing_outputs(repo)
        missing = tmp_path / "missing-docs"
        empty = tmp_path / "empty-docs"
        empty.mkdir()

        for docs_arg, extra_args in (
            (missing, []),
            (missing, ["--check"]),
            (empty, ["-t", "python"]),
            (empty, ["-t", "python", "--check"]),
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_script_path()),
                    "--docs-root",
                    str(docs_arg),
                    "--repo-root",
                    str(repo),
                    *extra_args,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode != 0, f"Expected non-zero for {docs_arg} {extra_args}"
            assert proc.stderr.strip(), "Expected a clear error message on stderr"

        _assert_sentinels_untouched(sentinels)


class TestValidDocsParityControl:
    """Control tests: normal generation and --check still work with valid docs."""

    def test_valid_docs_generates_and_check_passes(self, tmp_path):
        from praisonai._dev.parity.docs_generator import generate_docs_parity

        repo = _make_parity_repo(tmp_path / "repo")
        docs = _make_valid_docs(tmp_path / "PraisonAIDocs" / "docs")

        assert (
            generate_docs_parity(
                docs_root=docs, repo_root=repo, target="all", include_json=True
            )
            == 0
        )

        for rel in (
            "src/praisonai-agents/DOCS_PARITY.md",
            "src/praisonai-ts/DOCS_PARITY.md",
            "src/praisonai-rust/DOCS_PARITY.md",
        ):
            text = (repo / rel).read_text(encoding="utf-8")
            assert "**Documented:** 1" in text
            assert "**Parity:** 100.0%" in text

        py_json = json.loads(
            (repo / "src/praisonai-agents/DOCS_PARITY.json").read_text(encoding="utf-8")
        )
        assert py_json["summary"]["documentedCategories"] == 1
        assert py_json["summary"]["parityPercent"] == 100.0

        # --check passes when up to date
        assert (
            generate_docs_parity(
                docs_root=docs,
                repo_root=repo,
                target="all",
                check=True,
                include_json=True,
            )
            == 0
        )

        # --check detects drift
        py_md = repo / "src/praisonai-agents/DOCS_PARITY.md"
        py_md.write_text(py_md.read_text(encoding="utf-8") + "\ndrift\n", encoding="utf-8")
        assert (
            generate_docs_parity(
                docs_root=docs, repo_root=repo, target="python", check=True
            )
            == 1
        )

    def test_cli_succeeds_with_valid_docs(self, tmp_path):
        repo = _make_parity_repo(tmp_path / "repo")
        docs = _make_valid_docs(tmp_path / "docs")

        proc_write = subprocess.run(
            [
                sys.executable,
                str(_script_path()),
                "--docs-root",
                str(docs),
                "--repo-root",
                str(repo),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_write.returncode == 0, proc_write.stderr

        proc_check = subprocess.run(
            [
                sys.executable,
                str(_script_path()),
                "--docs-root",
                str(docs),
                "--repo-root",
                str(repo),
                "--check",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_check.returncode == 0, proc_check.stderr
