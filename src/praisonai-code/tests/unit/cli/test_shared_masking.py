"""The reports of ``doctor`` and the profiler mask every kind of key that the core knows."""

import json
import sys

import pytest

from praisonai_code.cli.features.doctor.formatters import redact_dict, redact_secrets
from praisonai_code.cli.features.profiler.core import (
    ProfilerConfig, ProfilerResult, TimingBreakdown, format_profile_report,
)

X = "a1B2" * 8
KEYS = [f"sk-{X}", f"sk-proj-{X}", f"sk-svcacct-{X}", f"sk-ant-{X}", f"gho_{X}", f"xoxb-{X}", f"tvly-{X}", f"Bearer {X}", f"AIza{X}a1B", f"AIza{X}a1-",
        f"xai-{X}", f"gsk_{X}", f"hf_{X}"]


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("ends", [False, True])
def test_doctor(key, ends):
    text = f"the server answered: {key} is wrong"
    assert X not in redact_secrets(text, ends)
    shown = json.dumps(redact_dict({"details": text, "list": [text, {"deep": text}]}, ends))
    assert X not in shown and "is wrong" in shown


def test_doctor_reports_without_the_core_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "praisonaiagents.secrets", None)
    assert redact_secrets(f"praisonaiagents is missing, key sk-{X}") == "praisonaiagents is missing, key ***REDACTED***"


def test_doctor_leaves_its_own_words():
    for text in ("OPENAI_API_KEY is set", "token: not configured", "No API key found. Set OPENAI_API_KEY=...",
                 "Token variable not set: TELEGRAM_BOT_TOKEN_2"):
        assert redact_secrets(text) == text


@pytest.mark.parametrize("key", KEYS)
def test_profiler(key):
    # The key lies across the place where the preview ends.
    text = "x" * 180 + f" {key} " + "y" * 600
    result = ProfilerResult(prompt=text, response="x" * 480 + f" {key} ok", timing=TimingBreakdown(),
                            function_stats=[], file_stats=[])
    shown = json.dumps(result.to_dict()) + format_profile_report(result, ProfilerConfig())
    assert key[:12] not in shown and "a1B2" not in shown
