"""Plugin registry for praisonai-code: an alias of the shared core module.

``praisonai_code._registry`` and ``praisonaiagents.plugins.registry`` are the
same module object, so patching a name on either one affects both.
"""

import sys as _sys

from praisonaiagents.plugins import registry as _impl

_sys.modules[__name__] = _impl
