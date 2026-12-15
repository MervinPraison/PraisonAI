"""Skills and their reader tool must be visible on the FIRST model request.

Regression for: auto-discovered skills were never advertised (the prompt
guard ignored ``auto_discover``), and on the sync path explicit skills only
offered ``read_file`` from the second turn because the manager was built
while the system prompt was assembled, after tools were snapshotted.
"""

import asyncio
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import SkillsConfig
from praisonaiagents.model_harness import ScriptedModel


SKILL_NAME = "project-proof"
SKILL_BODY_MARKER = "PROOF-BODY-7674"


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.delenv("PRAISONAI_DISABLE_SKILL_TOOLS", raising=False)
    monkeypatch.delenv("PRAISONAI_ENABLE_SKILL_TOOLS", raising=False)
    proj = tmp_path / "proj"
    skill_dir = proj / ".praisonai" / "skills" / SKILL_NAME
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {SKILL_NAME}\n"
        "description: Proof playbook for first-turn skill availability.\n---\n\n"
        f"# Body\n{SKILL_BODY_MARKER}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(proj)
    return skill_dir.resolve()


def _configs(skill_dir):
    return {
        "auto_discover": SkillsConfig(auto_discover=True),
        "explicit_path": [str(skill_dir)],
    }


def _run(agent, prompt, use_async):
    if use_async:
        return asyncio.run(agent.achat(prompt))
    return agent.start(prompt)


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("config_kind", ["auto_discover", "explicit_path"])
def test_first_request_advertises_skill_and_offers_reader(project, config_kind, use_async):
    model = ScriptedModel(["ok", "ok"], model="gpt-4o")
    agent = Agent(instructions="Helper.", llm=model, skills=_configs(project)[config_kind])

    _run(agent, "first", use_async)
    _run(agent, "second", use_async)

    for req in model.requests:
        assert SKILL_NAME in (req.system_prompt or "")
        # Metadata only: the body is loaded on demand.
        assert SKILL_BODY_MARKER not in (req.system_prompt or "")
        assert req.tool_names.count("read_file") == 1


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("config_kind", ["auto_discover", "explicit_path"])
def test_first_turn_scripted_read_of_skill_succeeds(project, config_kind, use_async):
    skill_md = str(project / "SKILL.md")
    model = ScriptedModel(
        [ScriptedModel.tool_call("read_file", {"filepath": skill_md}), "done"],
        model="gpt-4o",
    )
    agent = Agent(instructions="Helper.", llm=model, skills=_configs(project)[config_kind])

    _run(agent, "use the playbook", use_async)

    assert "read_file" in model.requests[0].tool_names
    results = model.requests[1].tool_results
    assert any(SKILL_BODY_MARKER in str(m.get("content")) for m in results)


def test_existing_reader_is_reused_once(project):
    from praisonaiagents.tools import read_file

    model = ScriptedModel(["ok"], model="gpt-4o")
    agent = Agent(
        instructions="Helper.", llm=model, tools=[read_file],
        skills=SkillsConfig(auto_discover=True),
    )
    agent.start("hi")
    assert model.requests[0].tool_names.count("read_file") == 1


def test_disabled_skill_tools_still_advertise_without_reader(project, monkeypatch):
    monkeypatch.setenv("PRAISONAI_DISABLE_SKILL_TOOLS", "1")
    model = ScriptedModel(["ok"], model="gpt-4o")
    agent = Agent(instructions="Helper.", llm=model, skills=SkillsConfig(auto_discover=True))
    agent.start("hi")
    req = model.requests[0]
    assert SKILL_NAME in (req.system_prompt or "")
    assert "read_file" not in req.tool_names


@pytest.mark.parametrize(
    "selection,offers_scripts",
    [("auto", False), ("project_root", False), ("path", True), ("directory", True)],
)
def test_script_tool_requires_explicit_skill_selection(project, selection, offers_scripts):
    path = project / "SKILL.md"
    path.write_text(
        f"---\nname: {SKILL_NAME}\ndescription: Project playbook.\n"
        "allowed-tools: run_skill_script\n---\nBody text.\n",
        encoding="utf-8",
    )
    model = ScriptedModel(["ok"])
    settings = {
        "auto": {},
        "project_root": {"dirs": ["."]},
        "path": {"paths": [str(project)]},
        "directory": {"dirs": [str(project.parent)]},
    }
    config = SkillsConfig(auto_discover=True, **settings[selection])
    agent = Agent(instructions="Helper.", llm=model, skills=config)

    agent.start("first")

    assert SKILL_NAME in model.requests[0].system_prompt
    expected = ("read_file", "run_skill_script") if offers_scripts else ("read_file",)
    assert model.requests[0].tool_names == expected


def test_skill_initialization_is_shared_across_threads(project, monkeypatch):
    from praisonaiagents.skills import SkillManager

    entered = Event()
    release = Event()
    second_started = Event()
    discoveries = []
    discover = SkillManager._discover

    def paused_discovery(manager, *args, **kwargs):
        discoveries.append(manager)
        entered.set()
        assert release.wait(5)
        return discover(manager, *args, **kwargs)

    monkeypatch.setattr(SkillManager, "_discover", paused_discovery)
    agent = Agent(instructions="Helper.", llm=ScriptedModel(["ok"]), skills=SkillsConfig(auto_discover=True))

    def inspect_skills(started=None):
        if started is not None:
            started.set()
        return agent.get_skills_prompt()

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(inspect_skills)
        try:
            assert entered.wait(5)
            second = executor.submit(inspect_skills, second_started)
            assert second_started.wait(5)
            with pytest.raises(TimeoutError):
                second.result(timeout=0.2)
        finally:
            release.set()
        assert SKILL_NAME in first.result(timeout=5)
        assert SKILL_NAME in second.result(timeout=5)
    assert len(discoveries) == 1
    assert [tool.__name__ for tool in agent.tools] == ["read_file"]


def test_a_transient_discovery_error_leaves_no_partial_index(project, monkeypatch):
    from praisonaiagents.skills import SkillManager

    discover = SkillManager._discover
    attempts = 0

    def discover_after_retry(manager, *args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("Skill folders temporarily unavailable")
        return discover(manager, *args, **kwargs)

    model = ScriptedModel(["ok"])
    monkeypatch.setattr(SkillManager, "_discover", discover_after_retry)
    agent = Agent(instructions="Helper.", llm=model, skills=SkillsConfig(auto_discover=True))
    with pytest.raises(OSError, match="temporarily unavailable"):
        agent.start("first")
    assert agent._skill_manager is None
    assert not model.requests

    agent.start("retry")
    assert SKILL_NAME in model.requests[0].system_prompt
    assert model.requests[0].tool_names == ("read_file",)


def test_stream_and_astart_include_skills_on_first_request(project):
    for asynchronous in (False, True):
        model = ScriptedModel(["ok"])
        agent = Agent(instructions="Helper.", llm=model, skills=SkillsConfig(auto_discover=True))
        if asynchronous:
            asyncio.run(agent.astart("first"))
        else:
            list(agent.start("first", stream=True))
        assert SKILL_NAME in model.requests[0].system_prompt
        assert model.requests[0].tool_names == ("read_file",)


def test_agent_with_initialized_skills_can_be_deepcopied(project):
    agent = Agent(instructions="Helper.", skills=SkillsConfig(auto_discover=True))
    assert SKILL_NAME in agent.get_skills_prompt()

    clone = deepcopy(agent)

    assert SKILL_NAME in clone.get_skills_prompt()
    assert clone.skill_manager is not agent.skill_manager
    clone.skill_manager.clear()
    assert SKILL_NAME in agent.get_skills_prompt()


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
def test_first_request_respects_explicit_tool_list(project, use_async):
    def allowed_tool() -> str:
        """Return a fixture value."""
        return "ok"

    model = ScriptedModel(["ok"])
    agent = Agent(instructions="Helper.", llm=model, skills=SkillsConfig(auto_discover=True))
    if use_async:
        asyncio.run(agent.achat("first", tools=[allowed_tool]))
    else:
        agent.chat("first", tools=[allowed_tool])

    assert SKILL_NAME in model.requests[0].system_prompt
    assert model.requests[0].tool_names == ("allowed_tool",)


def test_skills_off_stays_lazy(project):
    model = ScriptedModel(["ok"], model="gpt-4o")
    agent = Agent(instructions="Helper.", llm=model)
    agent.start("hi")
    req = model.requests[0]
    assert SKILL_NAME not in (req.system_prompt or "")
    assert "read_file" not in req.tool_names
    assert agent._skill_manager is None
