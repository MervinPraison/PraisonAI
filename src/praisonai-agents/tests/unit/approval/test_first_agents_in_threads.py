"""The first agents of a process may be created in several threads at once.

``Agent()`` imports packages such as ``approval`` on first use. One thread is held in the middle
of such an import until the other one waits for it, which used to end in an import deadlock.
"""
import subprocess
import sys

import pytest

SCRIPT = """
import builtins, sys, threading, time
import praisonaiagents

assert PACKAGE not in sys.modules  # importing the core stays light
importing, errors = threading.Event(), []

real_import = builtins.__import__

def hold(name, globals=None, locals=None, fromlist=(), level=0):
    if not importing.is_set() and globals and globals.get("__name__") == PACKAGE:
        importing.set()  # the package is half imported
        end = time.monotonic() + 30
        while second.is_alive() and time.monotonic() < end:
            frame = sys._current_frames().get(second.ident)
            if frame and frame.f_code.co_name == "acquire" and "importlib" in frame.f_code.co_filename:
                break  # it waits for an import
            time.sleep(0.01)
    return real_import(name, globals, locals, fromlist, level)

def use(what):
    try:
        what()
    except BaseException as e:
        errors.append(repr(e))

def use_second():
    importing.wait(30)
    use(lambda: SECOND)

first = threading.Thread(target=use, args=(lambda: __import__(PACKAGE),))
second = threading.Thread(target=use_second)
builtins.__import__ = hold
second.start(); first.start()
first.join(60); second.join(60)
assert importing.is_set() and not first.is_alive() and not second.is_alive()
assert not errors, errors
"""


@pytest.mark.parametrize("package, second", [
    ("approval", 'praisonaiagents.Agent(instructions="hi")'),
    ("approval", 'praisonaiagents.Agent(instructions="hi", approval="read_only")'),
    ("approval", "praisonaiagents.AutoApproveBackend"),
    ("memory.adapters", 'praisonaiagents.Agent(instructions="hi", memory=True)'),
    ("memory.adapters", 'praisonaiagents.MemoryConfig(backend="sqlite")'),
    ("memory.adapters", "praisonaiagents.add_memory_adapter"),
    ("utils", 'praisonaiagents.Agent(instructions="hi")'),
    ("tools", 'praisonaiagents.Agent(instructions="hi", tools=[print])'),
    ("tools", 'praisonaiagents.Agent(instructions="hi", toolsets=["files"])'),
])
def test_first_use_while_another_thread_imports_the_package(package, second):
    script = SCRIPT.replace("PACKAGE", repr(f"praisonaiagents.{package}")).replace("SECOND", second)
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
