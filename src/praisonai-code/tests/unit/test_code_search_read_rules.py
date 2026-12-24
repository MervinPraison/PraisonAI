"""The text search behind the ``lsp_*`` tools follows the agent's read rules."""

import asyncio
import os
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features.agent_tools import _run_sync
from praisonai_code.cli.features.code_intelligence import CodeIntelligenceRouter, _grep_rn

path_safety = pytest.importorskip("praisonaiagents.tools.path_safety")
if not hasattr(path_safety, "read_filter_scope"):
    pytest.skip("the installed core has no read rules for searches", allow_module_level=True)


@pytest.fixture
def router(tmp_path):
    for name in ("open.py", "closed.py"):
        (tmp_path / name).write_text("def target():\n    return target\n")
    return CodeIntelligenceRouter(SimpleNamespace(config=SimpleNamespace(workspace=str(tmp_path))))


@pytest.mark.parametrize("search", [
    lambda r: r._fallback_find_definition("target"),
    lambda r: r._fallback_find_references("target"),
    lambda r: asyncio.to_thread(r._fallback_grep, "target", r.runtime.config.workspace),
])
def test_results_leave_out_covered_files(router, search):
    def files():
        result = _run_sync(search(router))
        return str(result if isinstance(result, list) else result.data)

    assert "closed.py" in files()
    with path_safety.read_filter_scope(lambda path: not path.endswith("closed.py")):
        shown = files()
    assert "open.py" in shown and "closed.py" not in shown


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX file names")
@pytest.mark.parametrize("name", [
    "closed:1:a.py", "closed:a.py", "open.py:1:closed.py", "x\nopen.py:1:closed.py"])
def test_paths_may_hold_colons_and_line_breaks(tmp_path, name):
    (tmp_path / "open.py").write_text("target a\rb: 4:\n")
    path = tmp_path / name
    path.write_text("target\n")
    with path_safety.read_filter_scope(lambda p: p != str(path)):
        found = _grep_rn("target", str(tmp_path), timeout=10)
    assert found == [{"file": str(tmp_path / "open.py"), "line": 1, "content": "target a\rb: 4:"}]
    with path_safety.read_filter_scope(lambda p: p == str(path)):
        found = _grep_rn("target", str(tmp_path), timeout=10)
    assert found == [{"file": str(path), "line": 1, "content": "target"}]


@pytest.mark.parametrize("rules", [None, lambda path: True])
def test_a_single_file_can_be_searched(router, rules):
    path = os.path.join(router.runtime.config.workspace, "open.py")
    with path_safety.read_filter_scope(rules):
        found = router._fallback_grep("return", path)
    assert found == [{"file": path, "line": 2, "content": "    return target"}]
