"""Recipe tool policy sees tools in every agent layout a workflow can use.

A dangerous tool declared by an agent must hit the denied-by-default check
whether the agents are a mapping, a list, or the classic ``roles:`` mapping.
The same goes for a tool of a task, inside an agent or in the file's own list.
"""
import pytest

from praisonai.recipe.core import _check_tool_policy
from praisonai.recipe.models import RecipeConfig

LAYOUTS = {
    "dict": "agents:\n  helper:\n    tools: [execute_command]\n",
    "list": "agents:\n  - name: helper\n    tools: [execute_command]\n",
    "roles": "roles:\n  helper:\n    tools: [execute_command]\n",
    "task": "agents:\n  helper:\n    tasks: {empty: , t: {tools: [execute_command]}}\n",
    "task of a listed agent": "agents:\n  - name: helper\n    tasks: [{name: t, tools: execute_command}]\n",
    "task of a role": "roles:\n  helper:\n    tasks: {t: {tools: [execute_command]}}\n",
    "top-level tasks": "agents:\n  - name: helper\ntasks: [{agent: helper, tools: [execute_command]}]\n",
    "top-level task mapping": "agents:\n  - name: helper\ntasks: {t: {tools: [execute_command]}}\n",
    "single": "name: helper\ntools: [execute_command]\n",
    "single text": "name: helper\ntools: execute_command\n",
}


def _recipe(tmp_path, text, **kw):
    (tmp_path / "workflow.yaml").write_text(text)
    return RecipeConfig(name="t", version="1.0.0", path=str(tmp_path),
                        raw={"workflow": "workflow.yaml"}, requires={}, **kw)


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_dangerous_tool_is_denied_in_every_layout(tmp_path, monkeypatch, layout):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    message = _check_tool_policy(_recipe(tmp_path, LAYOUTS[layout]), {})
    assert message and "execute_command" in message


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_explicit_allow_still_works(tmp_path, monkeypatch, layout):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    recipe = _recipe(tmp_path, LAYOUTS[layout], tools={"allow": ["execute_command"]})
    assert _check_tool_policy(recipe, {}) is None


# Spellings that tool resolution accepts for one and the same tool.
SPELLINGS = {
    "execute_command": ["execute-command", "Execute_Command", "EXECUTE-COMMAND", "' execute_command '"],
    "shell_tool": ["shell", "shell-tool"],
}


@pytest.mark.parametrize("denied, declared", [(t, s) for t, names in SPELLINGS.items() for s in names])
def test_policy_covers_every_spelling_of_a_tool(tmp_path, monkeypatch, denied, declared):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    text = f"agents:\n  helper:\n    tools: [{declared}]\n"
    assert "denied by default" in _check_tool_policy(_recipe(tmp_path, text), {})
    # Allowing the tool counts for every spelling too, in either direction.
    for allowed in (denied, declared.strip("' ")):
        assert _check_tool_policy(_recipe(tmp_path, text, tools={"allow": [allowed]}), {}) is None


def test_allowing_a_longer_name_does_not_allow_another_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    text = "agents:\n  helper:\n    tools: [execute_command]\n"
    recipe = _recipe(tmp_path, text, tools={"allow": ["execute_command_tool"]})
    assert "denied by default" in _check_tool_policy(recipe, {})


def test_a_recipe_deny_list_covers_every_spelling(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    text = "agents:\n  helper:\n    tools: [send-mail, web_search]\n"
    message = _check_tool_policy(_recipe(tmp_path, text, tools={"deny": ["send_mail"]}), {})
    assert message == "Tool 'send-mail' is explicitly denied by recipe policy."


def test_other_tools_are_not_denied(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    text = "agents:\n  helper:\n    tools: [search_tool, execute_code, shellcheck]\n"
    # `search_tool` is not a spelling of `search`: resolution adds the ending, never removes it.
    assert _check_tool_policy(_recipe(tmp_path, text, tools={"deny": ["search"]}), {}) is None


def test_spellings_match_the_tool_resolver():
    """The names above do resolve to the denied tool."""
    from praisonai.templates.tool_override import resolve_tools

    def tool():
        """A stand-in."""

    for name, spellings in SPELLINGS.items():
        for spelling in spellings:
            if spelling not in ("EXECUTE-COMMAND",):  # case and dash together do not resolve
                assert resolve_tools([spelling.strip("'")], registry={name: tool}) == [tool], spelling
