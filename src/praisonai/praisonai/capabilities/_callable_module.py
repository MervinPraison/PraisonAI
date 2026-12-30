"""Lets a capability module be called like the function it is named after."""

import inspect
import sys
import types


def make_callable(module_name: str, function) -> None:
    """Make ``capabilities.<name>`` callable when it is both a module and a function.

    Importing ``capabilities/ocr.py`` puts the module on the package as ``ocr``,
    which hides the function ``ocr``. With this, ``from praisonai.capabilities
    import ocr`` can be called, and ``ocr.ocr`` and ``ocr.OCRResult`` still work.
    """
    name = function.__name__

    class CallableModule(types.ModuleType):
        def __call__(self, *args, **kwargs):
            # Looked up at the call, so a test can replace the function.
            return getattr(self, name)(*args, **kwargs)

    module = sys.modules.get(module_name)
    if module is None:  # run from its file path, not imported
        return
    module.__class__ = CallableModule
    module.__signature__ = inspect.signature(function)
