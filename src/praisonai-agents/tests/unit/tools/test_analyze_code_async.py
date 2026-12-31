"""``analyze_code`` reports ``async def`` functions and ``async for`` loops."""

import textwrap

from praisonaiagents.tools.python_tools import analyze_code

CODE = textwrap.dedent(
    """
    import asyncio


    def load(path):
        return path


    @staticmethod
    async def fetch(url, retries):
        async for chunk in stream(url):
            print(chunk)


    class Client:
        async def close(self):
            await asyncio.sleep(0)
    """
)


def test_async_functions_are_listed():
    analysis = analyze_code(CODE)

    assert [f["name"] for f in analysis["functions"]] == ["load", "fetch", "close"]
    fetch = analysis["functions"][1]
    assert fetch["args"] == ["url", "retries"]
    assert fetch["decorators"] == ["staticmethod"]
    assert analysis["complexity"]["functions"] == 3


def test_async_for_counts_as_a_branch():
    analysis = analyze_code(CODE)

    assert analysis["complexity"]["branches"] == 1
