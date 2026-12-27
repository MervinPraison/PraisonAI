"""One tool of agents.yaml that cannot be used must not stop the other tools and agents."""

import json
import logging
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from praisonai.agents_generator import AgentsGenerator
from praisonai_code.tool_resolver import ToolResolver

AGENTS_YAML = """
framework: praisonai
topic: scores
roles:
  scorer:
    role: Scorer
    goal: g
    backstory: b
    tools: [{tool}, probe_weather]
    tasks:
      score: {{description: score it, expected_output: text}}
  writer:
    role: Writer
    goal: g
    backstory: b
    tasks:
      write: {{description: write it, expected_output: text}}
"""


def probe_weather(city: str) -> str:
    """Tell the weather."""
    return city


class ProbeScore:
    def __init__(self):
        raise ImportError("requests is required. Install with: pip install requests")


class ProbeResult:
    """A public name of the package that is not a tool."""

    def __init__(self, output):
        self.output = output


@pytest.fixture
def tools_package(monkeypatch):
    """A stand-in for praisonai_tools."""
    package = types.ModuleType("praisonai_tools")
    package.ProbeScore = ProbeScore
    package.ProbeResult = ProbeResult
    package.probe_weather = probe_weather
    monkeypatch.setitem(sys.modules, "praisonai_tools", package)
    monkeypatch.setattr("praisonai_code._framework_availability.is_available", lambda name: True)
    return package


@pytest.fixture
def model(monkeypatch):
    """A local fake model that keeps the requests it gets."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            data = json.dumps({
                "id": "c1", "object": "chat.completion", "created": 1, "model": "local-model",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "DONE"}}],
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "placeholder")
    monkeypatch.setenv("PRAISONAI_TELEMETRY_DISABLED", "true")
    yield requests
    server.shutdown()
    server.server_close()


def _run(tmp_path, tool, *, tools=None):
    agents_file = tmp_path / "agents.yaml"
    agents_file.write_text(AGENTS_YAML.format(tool=tool))
    return AgentsGenerator(
        str(agents_file), "praisonai", [{"model": "openai/local-model"}],
        tools=tools,
        tool_resolver=ToolResolver(tools_py_path=str(tmp_path / "tools.py")),
    ).generate_crew_and_kickoff()


@pytest.mark.parametrize("tool, reason", [
    ("ProbeScore", "pip install requests"),
    ("ProbeResult", "missing 1 required positional argument: 'output'"),
])
def test_other_tools_and_agents_go_on(tools_package, model, tmp_path, caplog, tool, reason):
    with caplog.at_level(logging.WARNING):
        result = _run(tmp_path, tool)

    assert "DONE" in str(result)
    offered = [[t["function"]["name"] for t in r.get("tools", [])] for r in model]
    assert offered == [["probe_weather"], []]
    warnings = [r.getMessage() for r in caplog.records if tool in r.getMessage()]
    assert len(warnings) == 1
    assert warnings[0].startswith(f"Tool '{tool}' cannot be loaded: ") and reason in warnings[0]


def test_strict_validation_stops_with_the_reason(tools_package, model, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_VALIDATE_STRICT", "true")
    with pytest.raises(ValueError, match="'ProbeScore' cannot be loaded: .*pip install requests"):
        _run(tmp_path, "ProbeScore")
    assert model == []


def test_strict_validation_accepts_an_injected_override(tools_package, model, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_VALIDATE_STRICT", "true")

    def ProbeScore(value: int) -> int:
        """Return the supplied score."""
        return value

    result = _run(tmp_path, "ProbeScore", tools=[ProbeScore])

    assert "DONE" in str(result)
    offered = [{tool["function"]["name"] for tool in request.get("tools", [])} for request in model]
    assert offered == [{"ProbeScore", "probe_weather"}, set()]


def test_a_mistake_in_your_own_tools_file_stops_the_run(tools_package, model, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools.py").write_text("class OwnTool:\n    def __init__(self):\n        self.city = citty\n")
    with pytest.raises(NameError, match="citty"):
        _run(tmp_path, "OwnTool")
    assert model == []


@pytest.fixture
def doctor(monkeypatch):
    """A ToolsDoctor that has to scan the package itself."""
    from praisonai.templates.tools_doctor import ToolsDoctor

    monkeypatch.setattr("praisonai.templates._tool_sources.get_resolver", lambda: None)
    return ToolsDoctor()


def test_doctor_lists_the_other_tools(tools_package, doctor):
    def load(name):
        if name == "ArxivProbe":
            raise ImportError("pip install arxiv")
        raise AttributeError(name)

    tools_package.__getattr__ = load
    tools_package.__dir__ = lambda: ["ArxivProbe", "ProbeScore", "probe_weather"]
    assert doctor._get_praisonai_tools_list() == ["ProbeScore", "probe_weather"]


def test_doctor_survives_a_broken_package(doctor, monkeypatch, tmp_path, caplog):
    (tmp_path / "praisonai_tools.py").write_text("raise RuntimeError('broken install')\n")
    monkeypatch.delitem(sys.modules, "praisonai_tools", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    with caplog.at_level(logging.WARNING):
        assert doctor.diagnose()["praisonai_tools_available"] == []
    assert "broken install" in caplog.text
