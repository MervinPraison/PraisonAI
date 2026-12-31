"""The ``Tools`` class, kept for code that passes ``Tools.internet_search``."""

from .duckduckgo_tools import internet_search


class Tools:
    """Tools class for backward compatibility"""
    # The function itself, not a ``*args, **kwargs`` wrapper: the model is told
    # the parameters it can see here.
    internet_search = staticmethod(internet_search)


__all__ = ['Tools', 'internet_search']
