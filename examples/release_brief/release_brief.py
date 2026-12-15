"""One project folder, one agent, one checked release brief.

First command (offline: no API key, no network):

    python examples/release_brief/release_brief.py

The agent reads ``sources/`` through a read-only tool that is scoped to that folder,
follows the ``release-brief`` skill and returns a JSON brief. A deterministic checker
then compares every field with the sources. The command exits 0 only when the check
passes. Offline runs use a scripted model in place of the LLM; ``--live`` uses the
model named in ``agents.yaml`` instead.
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
LIVE_MODEL = "openai/gpt-4o-mini"  # the model agents.yaml names
REQUEST = "Write a release brief. Use the release-brief skill and read the current project sources."
TEMPLATE = "skills/release-brief/SKILL.md"


def make_source_reader(project):
    """Return a read-only tool for the two source files and the playbook."""
    from praisonaiagents.tools.path_safety import resolve_inside

    root = Path(project).resolve()
    files = {
        "inventory.json": Path("sources/inventory.json"),
        "strategy.json": Path("sources/strategy.json"),
        "release-brief": Path(TEMPLATE),
    }

    def read_project_source(name: str) -> str:
        """Read the project's inventory, strategy or release-brief playbook.

        Args:
            name: "inventory.json", "strategy.json", or "release-brief" for the skill.
        """
        if name not in files:
            return json.dumps({"source": name, "error": "Unknown release-brief source"})
        try:
            relative = files[name]
            directory = resolve_inside(root, str(relative.parent))
            text = Path(resolve_inside(directory, relative.name)).read_text(encoding="utf-8")
        except (ValueError, OSError):
            return json.dumps({"source": name, "error": "Release-brief source is unavailable"})
        try:
            data = json.loads(text)
        except ValueError:
            data = text
        return json.dumps({"source": name, "data": data})

    return read_project_source


# ---- offline model: reads the tool results it was given, nothing else ----

def _latest_sources(request) -> Dict[str, Any]:
    found: Dict[str, Any] = {}
    for message in request.tool_results:  # oldest first, so a later read wins
        payload = message.get("content")
        for _ in range(2):  # a string tool result may arrive JSON-encoded once more
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except ValueError:
                    break
        if isinstance(payload, dict) and "source" in payload:
            found[payload["source"]] = payload.get("data")
    return found


def _write_brief(request) -> str:
    sources = _latest_sources(request)
    if not sources.get("release-brief"):
        return "The release-brief playbook could not be read."
    strategy = sources.get("strategy.json")
    strategy = strategy if isinstance(strategy, dict) else {}
    inventory = sources.get("inventory.json")
    products = inventory.get("products", []) if isinstance(inventory, dict) else []
    product = next((p for p in products if isinstance(p, dict)
                    and p.get("sku") == strategy.get("focus_sku")), {})
    brief = {
        "product_sku": product.get("sku", ""),
        "product_name": product.get("name", ""),
        "playbook": strategy.get("playbook", ""),
        "owner": strategy.get("owner", ""),
        "release_date": strategy.get("release_date", ""),
        "source_revision": strategy.get("revision", ""),
    }
    brief["missing_facts"] = [name for name, value in brief.items() if not value]
    return json.dumps(brief, indent=2)


def job_script() -> list:
    """Scripted turns for one brief: read both sources, then answer."""
    from praisonaiagents.model_harness import ScriptedModel

    return [
        ScriptedModel.tool_call("read_project_source", {"name": "release-brief"}),
        ScriptedModel.tool_call("read_project_source", {"name": "strategy.json"}),
        ScriptedModel.tool_call("read_project_source", {"name": "inventory.json"}),
        _write_brief,
    ]


def offline_model():
    from praisonaiagents.model_harness import ScriptedModel

    return ScriptedModel(job_script())


# ---- the agent, built from Python or from agents.yaml ----

def build_python_agent(project, llm=LIVE_MODEL):
    from praisonaiagents import Agent
    from praisonaiagents.config import RulesConfig, SkillsConfig

    project = Path(project).resolve()
    return Agent(
        name="Release Writer",
        instructions="You write short, factual release briefs from project records only.",
        model=llm,
        tools=[make_source_reader(project)],
        rules=RulesConfig(workspace_path=str(project)),
        skills=SkillsConfig(dirs=[str(project / "skills")], auto_discover=False),
    )


def build_yaml_agent(project, llm=None):
    """Build the agent with the praisonai YAML loader; ``llm`` replaces the YAML model."""
    import yaml
    from praisonai.agents_generator import AgentsGenerator
    from praisonai.tool_registry import ToolRegistry
    from praisonai.tool_resolver import ToolResolver

    project = Path(project).resolve()
    config = yaml.safe_load((project / "agents.yaml").read_text(encoding="utf-8"))
    for role in (config.get("roles") or {}).values():
        role["skills"] = [str(project / s) for s in role.get("skills") or []]
    registry = ToolRegistry()
    registry.register_function("read_project_source", make_source_reader(project))
    generator = AgentsGenerator(
        agent_file=None, framework="praisonai", config_list=[],
        agent_yaml=yaml.safe_dump(config, sort_keys=False),
        tool_resolver=ToolResolver(tools_py_path=str(project / "tools.py"), registry=registry),
    )
    try:
        (agent,) = generator.build_agents()
    finally:
        close = getattr(generator, "close", None)
        if callable(close):
            close()
    if llm is not None:
        agent.llm_instance = llm
    return agent


# ---- deterministic checker ----

@dataclass
class CheckResult:
    passed: bool
    problems: List[str] = field(default_factory=list)


def _load_source(project, name) -> Dict[str, Any]:
    try:
        data = json.loads((Path(project) / "sources" / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def parse_brief(text):
    """Return the JSON object in a reply (code fences allowed), or ``None``."""
    if not isinstance(text, str):
        return None
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def check_brief(text, project) -> CheckResult:
    """Compare every brief field with the project's sources as they are now."""
    brief = parse_brief(text)
    if brief is None:
        return CheckResult(False, ["the reply is not a JSON brief"])
    strategy = _load_source(project, "strategy.json")
    products = _load_source(project, "inventory.json").get("products") or []
    product = next((p for p in products if isinstance(p, dict)
                    and p.get("sku") == strategy.get("focus_sku")), {})
    expected = {
        "product_sku": product.get("sku"),
        "product_name": product.get("name"),
        "playbook": strategy.get("playbook"),
        "owner": strategy.get("owner"),
        "release_date": strategy.get("release_date"),
        "source_revision": strategy.get("revision"),
    }
    flagged = brief.get("missing_facts")
    problems = []
    if set(brief) != {*expected, "missing_facts"}:
        problems.append("brief fields do not match the template")
    missing = []
    for name, want in expected.items():
        if not want:
            missing.append(name)
            problems.append(f"sources are missing {name}")
            if brief.get(name) not in ("", None):
                problems.append(f"brief invents {name}")
        elif brief.get(name) != want:
            problems.append(f"{name} is {brief.get(name)!r}, sources say {want!r}")
    if not isinstance(flagged, list) or sorted(map(str, flagged)) != sorted(missing):
        problems.append("brief does not flag the correct missing facts")
    return CheckResult(not problems, problems)


def run_job(agent, project, request=REQUEST):
    # Skill discovery may add a generic file reader. This job uses its scoped
    # project reader for both the data and the playbook.
    tools = [tool for tool in agent.tools if getattr(tool, "__name__", "") == "read_project_source"]
    if not tools:
        return "", CheckResult(False, ["project reader is missing"])
    reply = agent.start(request, tools=tools)
    return reply, check_brief(reply, project)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write and check a release brief.")
    parser.add_argument("--project", default=str(HERE), help="project folder (default: this one)")
    parser.add_argument("--via", choices=("yaml", "python"), default="python",
                        help="build the agent from agents.yaml or from Python")
    parser.add_argument("--live", action="store_true",
                        help=f"call {LIVE_MODEL} instead of the offline scripted model")
    args = parser.parse_args(argv)
    project = Path(args.project).resolve()

    llm = None if args.live else offline_model()
    if args.via == "yaml":
        agent = build_yaml_agent(project, llm)
    else:
        agent = build_python_agent(project, llm or LIVE_MODEL)
    if args.live:
        reply, result = run_job(agent, project)
    else:
        from praisonaiagents.model_harness import no_model_requests

        print("Offline run: a scripted model stands in for the LLM (use --live for a real one).",
              file=sys.stderr)
        with no_model_requests():
            reply, result = run_job(agent, project)

    print(reply)
    if result.passed:
        print("CHECK PASSED")
        return 0
    print("CHECK FAILED")
    for problem in result.problems:
        print(f"  - {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
