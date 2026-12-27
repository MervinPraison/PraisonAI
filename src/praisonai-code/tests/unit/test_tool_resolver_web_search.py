"""The name `web_search` in an agents file gives the function, not the submodule."""
import pytest

import praisonaiagents.tools.clarify as clarify_module
import praisonaiagents.tools.web_search as search_module  # loaded, as in a real run
from praisonai_code.tool_resolver import ToolResolver


@pytest.mark.parametrize("name, tool", [
    ("web_search", search_module.search_web),
    ("clarify", clarify_module.clarify),
])
def test_name_gives_the_tool(name, tool):
    assert ToolResolver().resolve(name) is tool


def test_name_of_a_whole_module_still_gives_the_module():
    assert ToolResolver().resolve("jira_tools").__name__ == "praisonaiagents.tools.jira_tools"
