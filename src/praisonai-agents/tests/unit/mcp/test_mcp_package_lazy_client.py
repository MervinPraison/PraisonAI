"""Importing a lightweight MCP helper must not load the MCP client or the optional ``mcp`` SDK.

``praisonaiagents/mcp/__init__.py`` used to import ``MCP`` eagerly, so
``import praisonaiagents.mcp.trust`` (stdlib-only) pulled in ``mcp.py`` and the
external SDK. ``MCP`` is now served lazily like every other symbol.
"""

import json
import os
import subprocess
import sys
import textwrap

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_SCRIPT = textwrap.dedent('''
    import json, sys
    import praisonaiagents.mcp.trust
    import praisonaiagents.mcp.protocols
    import praisonaiagents.mcp as pkg
    visible = "MCP" in dir(pkg)
    before = {"client": "praisonaiagents.mcp.mcp" in sys.modules, "sdk": "mcp" in sys.modules}
    from praisonaiagents.mcp import MCP
    from praisonaiagents.mcp.mcp import MCP as real
    import praisonaiagents
    print(json.dumps({"before": before, "same": MCP is real and pkg.MCP is real
                      and praisonaiagents.MCP is real, "in_all": "MCP" in pkg.__all__,
                      "visible": visible}))
''')


def test_mcp_helpers_do_not_import_client_and_mcp_stays_importable(tmp_path):
    env = dict(os.environ, PYTHONPATH=PKG_ROOT, PRAISONAI_HOME=str(tmp_path))
    proc = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True,
                          cwd=str(tmp_path), env=env, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {"before": {"client": False, "sdk": False}, "same": True, "in_all": True,
                   "visible": True}
