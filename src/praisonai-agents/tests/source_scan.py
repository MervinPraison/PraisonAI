"""Text checks that let the source-scan guards skip files that cannot match.

Building and walking a syntax tree for every file is nearly all of a guard's
run time. Each guard therefore first asks whether the text could hold what it
looks for. The check may keep a file that turns out clean; it must never drop
one the tree walk would flag.
"""

import ast
import gc
import unicodedata

# What may stand between two tokens of one expression: white space, a line
# continuation, a closing bracket as in ``(logging).info``, or a comment.
GAP = r"(?:[\s\\)]|#[^\n]*\n)*"


def names_text(source: str) -> str:
    """``source`` with its names spelled as they appear in the syntax tree.

    Python reads the full-width ``ｒｕｎ`` as ``run`` (NFKC), so a plain
    substring check on the raw text could miss it.
    """
    return source if source.isascii() else unicodedata.normalize("NFKC", source)


def parse(source, filename="<unknown>"):
    """``ast.parse`` with the garbage collector paused.

    A tree is a burst of new objects, which starts collector passes over
    everything earlier tests imported. They took longer than the parsing.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        return ast.parse(source, filename=filename)
    finally:
        if enabled:
            gc.enable()
