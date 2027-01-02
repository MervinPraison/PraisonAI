# praisonai/cli/main.py — thin re-export layer (C8.4)

import sys
import argparse
import warnings
import os
import json
import logging
import importlib

from ._warnings import install_warning_filters, _uninstall_warning_filters, _SUPPRESSED_PATTERNS
from praisonai_code._version import get_package_version

__version__ = get_package_version()

if os.environ.get('LOGLEVEL', 'INFO').upper() != 'DEBUG':
    warnings.filterwarnings(
        "ignore",
        message=".*found in sys.modules after import of package.*",
        category=RuntimeWarning
    )

from .legacy.env_security import (
    _BLOCKED_ENV_KEYS,
    _BLOCKED_ENV_KEYS_UPPER,
    _load_env_once,
    _validate_env_key,
)
from .legacy.praison_ai import (
    PraisonAI,
    _AVAILABILITY_FLAGS,
    _compute_availability_flag,
    _fw_registry_module,
    _fw_validators_module,
    _fw_workflow_module,
    _get_agents_generator,
    _get_auto_generator,
    _get_call_module,
    _get_generate_config,
    _get_inbuilt_tools,
    stream_subprocess,
)

from praisonai_code._framework_availability import is_available


def _ensure_availability_flags():
    g = globals()
    for flag in (*_AVAILABILITY_FLAGS, "CALL_MODULE_AVAILABLE"):
        if flag not in g:
            g[flag] = _compute_availability_flag(flag)


def __getattr__(name):
    if name in _AVAILABILITY_FLAGS or name == "CALL_MODULE_AVAILABLE":
        value = _compute_availability_flag(name)
        globals()[name] = value
        return value
    raise AttributeError(name)


def _provider_preflight_message(*, model: str | None = None):
    try:
        from praisonai_code.llm.credentials import inject_credentials_into_env, is_configured
        inject_credentials_into_env()
        runtime_model = model or os.environ.get("MODEL_NAME") or os.environ.get("OPENAI_MODEL_NAME")
        if is_configured(model=runtime_model):
            return None
    except Exception:
        return None
    return (
        "No LLM provider is configured.\n\n"
        "PraisonAI supports OpenAI, Anthropic, Google/Gemini, Groq, "
        "Cohere, Ollama, OpenRouter and 100+ models via LiteLLM.\n\n"
        "Easiest setup (interactive, no shell 'export' needed):\n"
        "    praisonai setup\n\n"
        "Or set a provider API key, for example:\n"
        "    export OPENAI_API_KEY=...        # OpenAI\n"
        "    export ANTHROPIC_API_KEY=...     # Anthropic Claude\n"
        "    export GEMINI_API_KEY=...        # Google Gemini\n"
    )


if __name__ == "__main__":
    install_warning_filters()
    praison_ai = PraisonAI()
    praison_ai.main()
