"""Cold-start probe, timed externally by pyperf: process launch -> agent ready.

Exits with os._exit(0) the moment the agent exists so interpreter teardown
is not counted. No model call is made.
"""
import importlib.util
import os
import sys

spec = importlib.util.spec_from_file_location("bench_adapter", sys.argv[1])
ad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ad)
ad.BASE_URL = sys.argv[2]
ad.do_import()
ad.make_agent("You are a concise assistant.")
os._exit(0)
