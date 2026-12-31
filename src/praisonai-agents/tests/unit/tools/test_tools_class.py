"""``Tools.internet_search`` tells the model its parameters.

It was a wrapper with ``*args, **kwargs``, so the tool went to the model without
any parameter. The model could not pass a search text and every call failed with
"missing 1 required positional argument: 'query'".
"""

import subprocess
import sys

from praisonaiagents import Agent, Tools
from praisonaiagents.tools import internet_search


def test_the_tools_class_offers_the_same_schema_as_the_function():
    agent = Agent(instructions="You search", llm="gpt-4o-mini")
    [old] = agent._format_tools_for_completion([Tools.internet_search])
    [new] = agent._format_tools_for_completion([internet_search])
    assert old == new
    assert old["function"]["parameters"]["required"] == ["query"]
    assert old["function"]["description"].startswith("Perform an internet search")


def test_the_tools_class_does_not_load_the_search_package():
    code = ("import sys; from praisonaiagents import Tools; Tools.internet_search; "
            "sys.exit('ddgs' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
