"""Private root for wrapper exceptions.

Joins every ``praisonai.*`` error to the core SDK hierarchy so downstream code
can catch them all with ``except praisonaiagents.PraisonAIError``. Concrete
classes keep their stdlib parents (``ValueError``, ``RuntimeError``,
``TimeoutError``) via multiple inheritance, so existing ``except`` sites are
unaffected.
"""

import importlib.abc
import sys
import threading

_JOIN_LOCK = threading.Lock()
_SDK_BASE_JOINED = False


class _WrapperErrorBase(Exception):
    """Pure-Python intermediate base giving identical C slot layout to PraisonAIError."""


class _WrapperError(_WrapperErrorBase):
    """Base for wrapper errors; keeps plain ``str(e)`` and original ``args``."""

    agent_id = "unknown"
    run_id = None
    error_category = "unknown"
    is_retryable = False

    def __init__(self, *args):
        super().__init__(str(args[0]) if args else "")
        self.message = str(args[0]) if args else ""
        self.args = args

    def __getattr__(self, name):
        if name == "context":
            self.context = {}
            return self.context
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    # Core's __str__ decorates with category/agent/run id; wrapper errors are
    # shown verbatim to CLI users, so keep the stdlib formatting even after
    # PraisonAIError is spliced into __bases__.
    __str__ = Exception.__str__


def _join_sdk_hierarchy() -> None:
    """Splice ``praisonaiagents.errors.PraisonAIError`` into ``_WrapperError.__bases__``
    once ``praisonaiagents.errors`` is already loaded in ``sys.modules``.
    """
    global _SDK_BASE_JOINED
    if _SDK_BASE_JOINED:
        return
    with _JOIN_LOCK:
        if _SDK_BASE_JOINED:
            return
        sdk_errors = sys.modules.get("praisonaiagents.errors")
        sdk_cls = getattr(sdk_errors, "PraisonAIError", None)
    if sdk_cls is None:
        return
    if sdk_cls not in _WrapperError.__mro__:
        _WrapperError.__bases__ = (sdk_cls,)
    _SDK_BASE_JOINED = True


class _SdkErrorsFinder(importlib.abc.MetaPathFinder):
    """One-shot import hook that joins _WrapperError when praisonaiagents.errors loads."""

    def find_spec(self, fullname, path, target=None):
        if fullname != "praisonaiagents.errors" or _SDK_BASE_JOINED:
            return None
        for finder in list(sys.meta_path):
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                orig_exec = spec.loader.exec_module

                def _exec_and_join(module, _orig=orig_exec):
                    _orig(module)
                    _join_sdk_hierarchy()
                    if _SDK_BASE_JOINED:
                        try:
                            sys.meta_path.remove(self)
                        except ValueError:
                            pass

                spec.loader.exec_module = _exec_and_join
                return spec
        return None


# if ``praisonaiagents.errors``` was already imported before `praisonai._errors`
# join immediately without the extra import cost
_join_sdk_hierarchy()
if not _SDK_BASE_JOINED:
    sys.meta_path.insert(0, _SdkErrorsFinder())
