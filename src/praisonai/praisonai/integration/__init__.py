"""Deprecated compatibility alias for :mod:`praisonai.ui_host`.

``praisonai.integration`` (singular) hosts the PraisonAIUI bootstrap layer and
has been renamed to :mod:`praisonai.ui_host`. It is unrelated to
:mod:`praisonai.integrations` (plural), which manages external CLI tools and
managed agents.
"""

from __future__ import annotations

import sys as _sys
import warnings as _warnings
from importlib import import_module as _import_module
from importlib.machinery import ModuleSpec as _ModuleSpec

_NEW_NAME = "praisonai.ui_host"

try:
    _warnings.warn(
        "praisonai.integration has been renamed to praisonai.ui_host. "
        "Update imports to praisonai.ui_host; praisonai.integration is unrelated "
        "to praisonai.integrations (external CLI tools and managed agents).",
        DeprecationWarning,
        stacklevel=2,
    )
except DeprecationWarning:
    # Under ``-W error::DeprecationWarning`` the notice would raise before the
    # compatibility alias is installed, breaking a caller importing the old
    # path (praisonai-bot's bridge imports catch ImportError and silently skip
    # scheduler / approval setup). The rename must not defeat the alias.
    pass


def _is_initializing(module) -> bool:
    """True while another thread is executing the module's import."""
    spec = getattr(module, "__spec__", None)
    return bool(getattr(spec, "_initializing", False))


class _RedirectLoader:
    """Loader returning the canonical module without re-executing it.

    The canonical module is resolved in ``create_module`` (not in the finder)
    so the normal import lock waits for any in-flight canonical import to finish
    instead of observing a half-initialized module object.
    """

    def __init__(self, mapped_name: str):
        self._mapped_name = mapped_name
        self._canonical_spec = None

    def create_module(self, spec):
        module = _import_module(self._mapped_name)
        self._canonical_spec = getattr(module, "__spec__", None)
        return module

    def exec_module(self, module):
        # The import machinery calls ``_init_module_attrs`` between
        # ``create_module`` and ``exec_module``, overwriting the target's
        # ``__spec__`` with the deprecated alias name. Restore the canonical
        # spec so ``importlib.reload``/introspection stay canonical while the
        # module object remains shared between both import paths.
        if self._canonical_spec is not None:
            module.__spec__ = self._canonical_spec
        return None


class _AliasFinder:
    """Redirect ``praisonai.integration.*`` to the identical ``praisonai.ui_host.*`` module."""

    def __init__(self, old_name: str, new_name: str):
        self.old_name = old_name
        self.new_name = new_name
        self.old_prefix = old_name + "."
        self._praisonai_shim_for = old_name

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(self.old_prefix):
            return None
        mapped = self.new_name + fullname[len(self.old_name):]
        module = _sys.modules.get(mapped)
        search_locations = None
        if module is not None and not _is_initializing(module):
            search_locations = getattr(module, "__path__", None)
        # Do NOT import or wait here (``find_spec`` runs under the import lock),
        # and do NOT pre-populate ``sys.modules[fullname]``: on Python 3.12+
        # ``importlib._bootstrap._find_spec`` sees the entry and swaps the
        # returned spec for ``module.__spec__`` (the canonical name), which
        # would make the import machinery re-execute the target module under
        # its canonical name. Let ``create_module`` resolve the canonical module
        # and ``_load_unlocked`` install the alias entry.
        spec = _ModuleSpec(fullname, _RedirectLoader(mapped))
        if search_locations is not None:
            spec.submodule_search_locations = search_locations
        return spec


_impl = _import_module(_NEW_NAME)

if not any(
    getattr(finder, "_praisonai_shim_for", None) == __name__
    for finder in _sys.meta_path
):
    _sys.meta_path.insert(0, _AliasFinder(__name__, _NEW_NAME))

# Alias whatever canonical submodules are already loaded without walking the
# package eagerly: ``gateway_host`` must stay lazy until first attribute access.
# Skip modules still initializing in another thread; the alias loader resolves
# them after their canonical import completes.
_new_prefix = _NEW_NAME + "."
_snapshot = list(_sys.modules.items())
for _name, _module in _snapshot:
    if _module is None or _is_initializing(_module):
        continue
    if _name == _NEW_NAME or _name.startswith(_new_prefix):
        _old_name = __name__ + _name[len(_NEW_NAME):]
        _sys.modules.setdefault(_old_name, _module)

_sys.modules[__name__] = _impl
