"""The nightly provider tests are one matrix job with a row per paid provider."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

WORKFLOW = Path(__file__).resolve().parents[4] / ".github" / "workflows" / "test-optimized.yml"

# provider -> (secret, value of PRAISONAI_TEST_PROVIDERS and of the marker)
PROVIDERS = {
    "anthropic": ("ANTHROPIC_API_KEY", "anthropic"),
    "google": ("GOOGLE_API_KEY", "google"),
    "groq": ("GROQ_API_KEY", "groq"),
    "xai": ("XAI_API_KEY", "grok_xai"),
    "cohere": ("COHERE_API_KEY", "cohere"),
}


@pytest.fixture(scope="module")
def jobs():
    if not WORKFLOW.exists():
        pytest.skip("needs a repository checkout")
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]


def test_one_job_runs_every_paid_provider(jobs):
    job = jobs["extended-provider"]
    rows = {r["provider"]: (r["key"], r["tests"]) for r in job["strategy"]["matrix"]["include"]}
    assert rows == PROVIDERS
    assert job["strategy"]["fail-fast"] is False
    assert "extended-provider" in jobs["test-summary"]["needs"]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_each_row_gets_its_own_key_or_nothing(jobs, provider):
    values = [
        step["env"]["KEY"]
        for step in jobs["extended-provider"]["steps"]
        if "KEY" in step.get("env", {})
    ]
    assert len(values) == 2  # the key check and the test run

    def evaluate(value, secrets):
        # GitHub's && and || return an operand, as Python's and/or do.
        expression = re.fullmatch(r"\$\{\{(.*)\}\}", value.strip(), re.S).group(1)
        expression = expression.replace("&&", " and ").replace("||", " or ")
        names = {"matrix": SimpleNamespace(provider=provider), "secrets": SimpleNamespace(**secrets)}
        return eval(" ".join(expression.split()), {"__builtins__": {}}, names)

    own = PROVIDERS[provider][0]
    secrets = {key: f"value-of-{key}" for key, _ in PROVIDERS.values()}
    for value in values:
        assert evaluate(value, secrets) == f"value-of-{own}"
        # A missing secret reads as empty, so the job skips its steps.
        assert evaluate(value, {**secrets, own: ""}) == ""
