"""Plugin registry for praisonai-code: an alias of the shared core module.

``praisonai_code._registry`` and ``praisonaiagents.plugins.registry`` are the
same module object, so patching a name on either one affects both.
"""

import sys as _sys

from praisonaiagents.plugins import registry as _impl
# A thread that waits while another one imports this file gets this module
# object, not the alias, so the public names must exist here too.
from praisonaiagents.plugins.registry import (  # noqa: F401
    PluginRegistry,
    create_lazy_getattr,
    logger,
)

_sys.modules[__name__] = _impl
