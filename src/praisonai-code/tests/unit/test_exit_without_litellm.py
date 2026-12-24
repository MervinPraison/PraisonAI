"""After answering, a run must not import litellm for the cost line or the title.

That import held ``praisonai "say hi"`` open for seconds after the answer. The
cost figure and the title each imported it, so each one alone hides the other.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("litellm")


def _python(script, tmp_path, **env):
    inherited = {k: v for k, v in os.environ.items() if k != "LITELLM_MODEL_COST_MAP_URL"}
    env = {**inherited, "PRAISONAI_HOME": str(tmp_path / "home"), "NO_PROXY": "127.0.0.1",
           "LITELLM_LOCAL_MODEL_COST_MAP": "True", **env}
    done = subprocess.run([sys.executable, "-c", script], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4.1-mini",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "Friendly Greeting"}}],
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_usage_footer_and_title_do_not_import_litellm(server, tmp_path):
    out = _python("""
import sys, time
from praisonaiagents.telemetry.token_collector import TokenMetrics, get_token_collector
from praisonai_code.cli.commands.run import _record_session_usage
from praisonai_code.cli.state.project_sessions import get_project_session_store, maybe_auto_title_session
store = get_project_session_store()
for sid in ("s1", "s2"):
    store.add_message(sid, "user", "say hi")
    store.add_message(sid, "assistant", "hi")
get_token_collector().track_tokens("gpt-4.1-mini", None, TokenMetrics(input_tokens=1000000, output_tokens=1000000))
_record_session_usage("s1", "gpt-4.1-mini", None)
# The run leaves the title to a background process; s2 makes one in this process.
deadline = time.monotonic() + 60
while time.monotonic() < deadline and not store.get_session("s1").metadata.get("title"):
    time.sleep(0.05)
print("title:", store.get_session("s1").metadata.get("title"))
print("title here:", maybe_auto_title_session("s2"))
print("litellm loaded:", "litellm" in sys.modules)
""", tmp_path, OPENAI_API_KEY="test", OPENAI_BASE_URL=server, PRAISONAI_AUXILIARY_MODEL="gpt-4.1-mini",
                  OPENAI_MODEL_NAME="gpt-4.1-mini")
    assert "$2.0000" in out  # gpt-4.1-mini: $0.40 in, $1.60 out per 1M tokens
    assert "title: Friendly Greeting" in out
    assert "title here: Friendly Greeting" in out
    assert "litellm loaded: False" in out


def test_every_price_matches_litellm(tmp_path):
    """The data file gives the price litellm gives, or leaves the name to litellm."""
    out = _python("""
import sys
from praisonaiagents.context.budgeter import _bundled_model_cost
from praisonai_code.cli.features import cost_tracker as ct
names = [n.lower() for n in _bundled_model_cost()]
names += ["openai/" + n for n in names]
imported, ct._imported_entry = ct._imported_entry, lambda name: None
from_file = {n: ct._litellm_pricing(n) for n in names}
assert "litellm" not in sys.modules
ct._data_file_entry = lambda name: None
ct._imported_entry = imported
from_litellm = {n: ct._litellm_pricing(n) for n in names}
print(sum(p is not None for p in from_file.values()) > 1000,
      [n for n, p in from_file.items() if p is not None and p != from_litellm[n]])
""", tmp_path)
    assert out.strip() == "True []"


def test_price_missing_from_the_data_file_comes_from_litellm(monkeypatch):
    """litellm prices aliases while it loads; the file holds only ``alias_of``."""
    from praisonai_code.cli.features import cost_tracker as ct
    from praisonaiagents.context import budgeter

    monkeypatch.setattr(budgeter, "litellm_model_info", lambda name: {"alias_of": "x"})
    monkeypatch.setattr(ct, "_imported_entry", lambda name: {
        "input_cost_per_token": 4e-06, "output_cost_per_token": 2e-05})
    pricing = ct.get_pricing("some-alias-latest")
    assert pricing.priced
    assert (pricing.input_price_per_1m, pricing.output_price_per_1m) == (4.0, 20.0)


def test_custom_price_map_url_leaves_the_price_to_litellm(monkeypatch):
    """Only litellm reads LITELLM_MODEL_COST_MAP_URL; the bundled file has other prices."""
    from praisonai_code.cli.features import cost_tracker as ct

    monkeypatch.setenv("LITELLM_MODEL_COST_MAP_URL", "http://127.0.0.1:9/prices.json")
    monkeypatch.delitem(sys.modules, "litellm", raising=False)
    monkeypatch.setattr(ct, "_imported_entry", lambda name: {
        "input_cost_per_token": 9e-06, "output_cost_per_token": 9e-06})
    assert ct.get_pricing("gpt-4.1-mini").input_price_per_1m == 9.0
