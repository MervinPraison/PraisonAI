"""Task(guardrails=) takes the same guardrail objects as Agent(guardrails=)."""
import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.config.loader import clear_config_cache
from praisonaiagents.guardrails import GuardrailChain, LLMGuardrail
from praisonaiagents.main import TaskOutput
from praisonaiagents.policy import PolicyConfig, PolicyEngine


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.chdir(tmp_path)  # a praisonai.toml in the current folder sets defaults
    clear_config_cache()
    yield
    clear_config_cache()


class NoSecrets:
    def validate_output(self, content, **kwargs):
        return (False, "no secrets") if "secret" in content else (True, content)


class Upper:
    def validate_output(self, content, **kwargs):
        return True, content.upper()


class ToolsOnly:
    def validate_tool_call(self, tool_name, arguments, **kwargs):
        return True, arguments


def verdict(guardrails, text):
    result = Task(description="d", guardrails=guardrails)._process_guardrail(
        TaskOutput(description="d", raw=text, agent="a"))
    return result.success, result.result if result.success else result.error


def test_an_object_or_a_list_of_them_checks_the_output():
    assert verdict(NoSecrets(), "a secret") == (False, "no secrets")
    assert verdict([NoSecrets(), Upper()], "fine") == (True, "FINE")
    assert verdict((NoSecrets(), Upper()), "a secret") == (False, "no secrets")


def test_an_llm_guardrail_checks_the_output():
    assert verdict(LLMGuardrail("polite", llm=lambda prompt: "FAIL: rude"), "x") == (
        False, "Guardrail validation failed: rude")


@pytest.mark.parametrize("as_list", [False, True], ids=["alone", "list"])
def test_an_llm_with_only_chat_works_alone_and_in_a_list(as_list):
    class ChatOnly:
        def chat(self, prompt, **kwargs):
            return "FAIL: rude" if "swear" in prompt else "PASS"

    guardrail = LLMGuardrail("polite", llm=ChatOnly())
    guardrails = [guardrail] if as_list else guardrail
    assert verdict(guardrails, "hello")[0]
    success, error = verdict(guardrails, "swear")
    assert not success and "rude" in error


@pytest.mark.parametrize("value", [
    42, [], ["policy:strict"], ToolsOnly(), [Upper(), ToolsOnly()],
    [GuardrailChain([ToolsOnly()])], [GuardrailChain([])],
], ids=["int", "empty", "strings", "tools_only", "one_tools_only", "chain_of_tools_only", "empty_chain"])
def test_a_guardrail_that_would_never_run_is_refused(value):
    with pytest.raises(ValueError, match="validate_output"):
        Task(description="d", guardrails=value)


def test_in_a_list_a_callable_llm_that_also_has_chat_is_called_as_before():
    class Both:
        def __call__(self, prompt):
            return "PASS"

        def chat(self, prompt):  # takes no temperature
            raise AssertionError("not this one")

    assert verdict([LLMGuardrail("polite", llm=Both())], "x")[0]


def test_a_chain_in_a_list_checks_the_output():
    assert verdict([GuardrailChain([NoSecrets()]), Upper()], "a secret") == (False, "no secrets")


def test_a_mixed_list_is_refused():
    with pytest.raises(TypeError, match="may not mix guardrail objects"):
        Task(description="d", guardrails=[Upper(), lambda output: True])


def test_the_policy_that_the_error_recommends_is_enforced():
    with pytest.raises(ValueError, match=r"Set agent\.policy = PolicyEngine\(\.\.\.\)"):
        Agent(name="a", instructions="x", guardrails=["policy:strict"])
    agent = Agent(name="a", instructions="x")
    agent.policy = PolicyEngine(PolicyConfig(rules=[{"resource": "tool:rm*", "action": "deny"}]))
    assert "error" in agent._check_tool_policy_and_guardrails("rm", {})
    assert agent._check_tool_policy_and_guardrails("ls", {}) == (None, {})
