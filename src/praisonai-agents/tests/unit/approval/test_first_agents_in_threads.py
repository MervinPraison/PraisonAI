"""The first agents of a process may be created in several threads at once.

``Agent()`` imports the approval package on first use. One thread is held in the middle of
that import until the other one waits for it, which used to end in an import deadlock.
"""
import subprocess
import sys

import pytest

SCRIPT = """
import builtins, sys, threading, time
from praisonaiagents import Agent

assert "praisonaiagents.approval" not in sys.modules  # importing the core stays light
importing, errors = threading.Event(), []

real_import = builtins.__import__

def hold(name, globals=None, locals=None, fromlist=(), level=0):
    if (name == "backends" and globals["__name__"] == "praisonaiagents.approval"
            and threading.current_thread() is first):
        importing.set()  # the package is half imported, its protocols module is done
        end = time.monotonic() + 30
        while second.is_alive() and time.monotonic() < end:
            frame = sys._current_frames().get(second.ident)
            if frame and frame.f_code.co_name == "acquire" and "importlib" in frame.f_code.co_filename:
                break  # it waits for an import
            time.sleep(0.01)
    return real_import(name, globals, locals, fromlist, level)

def create(make):
    try:
        make()
    except BaseException as e:
        errors.append(repr(e))

def create_second():
    importing.wait(30)
    create(lambda: SECOND)

first = threading.Thread(target=create, args=(lambda: Agent(instructions="hi"),))
second = threading.Thread(target=create_second)
builtins.__import__ = hold
second.start(); first.start()
first.join(60); second.join(60)
assert importing.is_set() and not first.is_alive() and not second.is_alive()
assert not errors, errors
"""


@pytest.mark.parametrize("second", [
    'Agent(instructions="hi")',
    'Agent(instructions="hi", approval="read_only")',
    '__import__("praisonaiagents").AutoApproveBackend',
])
def test_first_use_in_two_threads(second):
    done = subprocess.run([sys.executable, "-c", SCRIPT.replace("SECOND", second)],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
