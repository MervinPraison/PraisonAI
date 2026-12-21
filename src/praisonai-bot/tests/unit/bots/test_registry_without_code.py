"""The channel registry must work without praisonai-code installed."""

import subprocess
import sys


def test_channel_registry_loads_without_praisonai_code():
    # A fresh interpreter where importing praisonai_code fails, as on a plain
    # `pip install praisonai-bot`.
    code = (
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'praisonai_code' or name.startswith('praisonai_code.'):\n"
        "            raise ImportError('blocked')\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from praisonai_bot.bots._registry import list_platforms\n"
        "assert 'telegram' in list_platforms(), list_platforms()\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_registry_is_core_registry():
    from praisonaiagents.plugins import registry as core_registry

    from praisonai_bot import _registry

    assert _registry.PluginRegistry is core_registry.PluginRegistry
    assert _registry.create_lazy_getattr is core_registry.create_lazy_getattr
