"""Inkling 2 (thinkingmachines/Inkling-2-Mini, -Small): reasoning_effort and turn markers.

fixtures/inkling2_chat_template.jinja is the repo's chat_template.jinja. The test
renders it, so the allowed efforts are whatever the template itself accepts.
"""

import json
import pathlib

import jinja2
import pytest
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from praisonai_train.train.llm import model_compat as mc
from praisonai_train.train.llm.trainer import resolve_response_markers

TEMPLATE = (pathlib.Path(__file__).parent / "fixtures" / "inkling2_chat_template.jinja").read_text()


class _Generation(Extension):
    """transformers' {% generation %} block, here just its body."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_run"), [], [], body).set_lineno(1)

    def _run(self, caller):
        return caller()


def _tojson(x, **kw):
    return json.dumps(x, ensure_ascii=False, sort_keys=kw.get("sort_keys", False),
                      separators=kw.get("separators"))


def _renders(effort):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[_Generation])
    env.filters["tojson"] = _tojson

    def fail(msg):
        raise jinja2.TemplateError(msg)
    try:
        env.from_string(TEMPLATE).render(
            messages=[{"role": "user", "content": "hi"}], raise_exception=fail,
            reasoning_effort=effort)
        return True
    except jinja2.TemplateError:
        return False


MODEL = "thinkingmachines/Inkling-2-Mini"
CANDIDATES = ["none", "minimal", "low", "medium", "high", "xhigh", "max", "off", "super",
              "0.5", 0.0, 0.5, 0.99, 1.0, -0.1, 2]


@pytest.mark.parametrize("effort", CANDIDATES)
def test_validation_agrees_with_the_template(effort):
    try:
        mc.chat_template_kwargs({"model_name": MODEL, "reasoning_effort": effort})
        ours = True
    except ValueError:
        ours = False
    assert ours == _renders(effort), effort


def test_refusal_lists_the_allowed_efforts_and_the_number_range():
    with pytest.raises(ValueError) as e:
        mc.chat_template_kwargs({"model_name": MODEL, "reasoning_effort": "off"})
    assert "xhigh" in str(e.value) and "0.99" in str(e.value)


def test_both_sizes_are_recognised_and_other_models_are_not():
    for name in ("thinkingmachines/Inkling-2-Small", "unsloth/Inkling-2-Mini-GGUF"):
        with pytest.raises(ValueError):
            mc.chat_template_kwargs({"model_name": name, "reasoning_effort": "off"})
    # "off" is a valid Qwen4 effort and means nothing to other families.
    assert mc.chat_template_kwargs({"model_name": "Qwen/Qwen4-35B-A3B",
                                    "reasoning_effort": "off"}) == {"reasoning_effort": "off"}
    assert mc.chat_template_kwargs({"model_name": "org/Linkling-3", "reasoning_effort": "off"})


def test_unset_effort_is_left_to_the_template_default():
    assert mc.chat_template_kwargs({"model_name": MODEL}) == {}


def test_response_markers_are_the_message_openers():
    assert resolve_response_markers(None, MODEL) == ("<|message_user|>", "<|message_model|>")
