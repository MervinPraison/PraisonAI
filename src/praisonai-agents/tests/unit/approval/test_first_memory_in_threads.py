"""The memory adapters may be loaded by several threads at once, as the approval package may."""
import subprocess
import sys

import pytest

from .test_first_agents_in_threads import SCRIPT


@pytest.mark.parametrize("second", [
    'Agent(instructions="hi", memory=True)',
    '__import__("praisonaiagents").MemoryConfig(backend="sqlite")',
    '__import__("praisonaiagents").add_memory_adapter',
])
def test_first_use_of_memory_in_two_threads(second):
    script = SCRIPT
    for old, new in (("praisonaiagents.approval", "praisonaiagents.memory.adapters"),
                     ('"backends"', '"sqlite_adapter"'),
                     ('Agent(instructions="hi")', '__import__("praisonaiagents.memory.adapters")'),
                     ("SECOND", second)):
        assert old in script
        script = script.replace(old, new)
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
