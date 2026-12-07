"""Private root for wrapper exceptions.

Joins every ``praisonai.*`` error to the core SDK hierarchy so downstream code
can catch them all with ``except praisonaiagents.PraisonAIError``. Concrete
classes keep their stdlib parents (``ValueError``, ``RuntimeError``,
``TimeoutError``) via multiple inheritance, so existing ``except`` sites are
unaffected.
"""

import abc
import sys


class _WrapperError(Exception, metaclass=abc.ABCMeta):
    """Base for wrapper errors; keeps plain ``str(e)`` and original ``args``."""

    def __init__(self, *args):
        super().__init__(str(args[0]) if args else "")
        self.args = args


_SDK_BASE_JOINED = False


def _join_sdk_hierarchy() -> None:
    global _SDK_BASE_JOINED
    if _SDK_BASE_JOINED:
        return
    sdk_errors = sys.modules.get("praisonaiagents.errors")
    if sdk_errors is None:
        return
    sdk_errors.PraisonAIError.register(_WrapperError)
    _SDK_BASE_JOINED = True


# if ``praisonaiagents.errors``` was already imported before `praisonai._errors`
# join immediately without the extra import cost
_join_sdk_hierarchy()
