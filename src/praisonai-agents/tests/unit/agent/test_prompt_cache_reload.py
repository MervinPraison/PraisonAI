"""An explicit rules/skills reload reaches the next outgoing model request.

The base system prompt is cached per agent. Before the fix the cache key did
not change when ``rules_manager.reload()`` or ``skill_manager.reload()`` picked
up edits, so the agent kept sending the stale rules and skill metadata.
"""

import asyncio
import os
import shutil
from unittest.mock import patch

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import SkillsConfig
from praisonaiagents.model_harness import ScriptedModel


@pytest.fixture
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".git").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.chdir(proj)
    return proj


def _bump_mtime(path, step):
    st = path.stat()
    os.utime(path, (st.st_atime, st.st_mtime + step))


def _turn(agent, prompt, use_async):
    if use_async:
        return asyncio.run(agent.achat(prompt))
    return agent.start(prompt)


@pytest.mark.parametrize("use_async", [False, True])
def test_rules_reload_reaches_next_request(project, use_async):
    rules = project / "AGENTS.md"
    rules.write_text("Marker RULE_V1\n")
    model = ScriptedModel(["ok"] * 6)
    agent = Agent(name="a", instructions="Be brief.", llm=model)

    _turn(agent, "one", use_async)
    assert "RULE_V1" in model.requests[-1].system_prompt

    # Unchanged control: no reload, same rules, cached prompt still correct.
    _turn(agent, "two", use_async)
    assert "RULE_V1" in model.requests[-1].system_prompt

    rules.write_text("Marker RULE_V2\n")
    agent.rules_manager.reload()
    assert "RULE_V2" in agent.get_rules_context()
    _turn(agent, "three", use_async)
    prompt = model.requests[-1].system_prompt
    assert "RULE_V2" in prompt and "RULE_V1" not in prompt

    rules.unlink()
    agent.rules_manager.reload()
    assert agent.get_rules_context() == ""
    _turn(agent, "four", use_async)
    assert "RULE_V" not in model.requests[-1].system_prompt

    rules.write_text("Marker RULE_V3\n")
    agent.rules_manager.reload()
    _turn(agent, "five", use_async)
    prompt = model.requests[-1].system_prompt
    assert "RULE_V3" in prompt and "RULE_V2" not in prompt


def test_unchanged_turns_reuse_cached_prompt(project):
    (project / "AGENTS.md").write_text("Marker RULE_V1\n")
    model = ScriptedModel(["ok"] * 3)
    agent = Agent(name="a", instructions="Be brief.", llm=model)
    with patch.object(agent, "get_rules_context", wraps=agent.get_rules_context) as build_rules:
        agent.start("one")
        agent.rules_manager.reload()
        agent.start("two")
        build_rules.assert_called_once_with()
    assert all("RULE_V1" in r.system_prompt for r in model.requests)


def test_rules_disabled_stays_lazy_across_turns(project):
    (project / "AGENTS.md").write_text("Marker RULE_DISABLED\n", encoding="utf-8")
    model = ScriptedModel(["ok", "ok"])
    agent = Agent(instructions="Be brief.", llm=model, rules=False)

    agent.start("one")
    agent.start("two")

    assert not agent._rules_manager_initialized
    assert all("RULE_DISABLED" not in req.system_prompt for req in model.requests)


def _write_skill(skills_dir, name, description):
    skill = skills_dir / name
    skill.mkdir(parents=True, exist_ok=True)
    md = skill / "SKILL.md"
    md.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\nBody.\n"
    )
    return md


@pytest.mark.parametrize("use_async", [False, True])
def test_skill_reload_reaches_next_request(project, use_async):
    skills_dir = project / "skills"
    md = _write_skill(skills_dir, "alpha-skill", "DESC_V1 alpha")
    _write_skill(skills_dir, "beta-skill", "BETA_KEEP beta")
    model = ScriptedModel(["ok"] * 6)
    agent = Agent(
        name="a",
        instructions="Be brief.",
        llm=model,
        skills=SkillsConfig(dirs=[str(skills_dir)]),
    )

    # Warm two turns so the tool list (and cache key) is stable.
    _turn(agent, "one", use_async)
    _turn(agent, "two", use_async)
    assert "DESC_V1" in model.requests[-1].system_prompt

    md.write_text("---\nname: alpha-skill\ndescription: DESC_V2 alpha\n---\n\nBody.\n")
    _bump_mtime(md, 5)
    report = agent.skill_manager.reload()
    assert report["changed"] == ["alpha-skill"]
    assert "DESC_V2" in agent.get_skills_prompt()
    _turn(agent, "three", use_async)
    prompt = model.requests[-1].system_prompt
    assert "DESC_V2" in prompt and "DESC_V1" not in prompt

    shutil.rmtree(skills_dir / "alpha-skill")
    report = agent.skill_manager.reload()
    assert report["removed"] == ["alpha-skill"]
    _turn(agent, "four", use_async)
    prompt = model.requests[-1].system_prompt
    assert "alpha-skill" not in prompt and "DESC_V2" not in prompt
    assert "BETA_KEEP" in prompt

    agent.skill_manager.clear()
    _turn(agent, "five", use_async)
    assert "BETA_KEEP" not in model.requests[-1].system_prompt


def test_bundle_selection_and_clear_refresh_the_cached_prompt(project):
    from praisonaiagents.skills.bundles import BundleManifest

    skills_dir = project / "skills"
    skills_dir.mkdir()
    model = ScriptedModel(["ok"] * 4)
    agent = Agent(instructions="Be brief.", llm=model, skills=SkillsConfig(dirs=[str(skills_dir)]))
    agent.start("one")
    agent.start("two")
    manager = agent.skill_manager
    manager.add_bundle(BundleManifest("bundle", instruction="BUNDLE_MARKER"))

    manager.resolve(["@bundle"])
    agent.start("three")
    assert "BUNDLE_MARKER" in model.requests[-1].system_prompt

    manager.clear()
    agent.start("four")
    assert "BUNDLE_MARKER" not in model.requests[-1].system_prompt
