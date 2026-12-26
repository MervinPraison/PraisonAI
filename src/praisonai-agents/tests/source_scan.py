"""Text checks that let the source-scan guards skip files that cannot match.

Building and walking a syntax tree for every file is nearly all of a guard's
run time. Each guard therefore first asks whether the text could hold what it
looks for. The check may keep a file that turns out clean; it must never drop
one the tree walk would flag.
"""

import ast
import gc
import re
import unicodedata
from pathlib import Path

import praisonaiagents

PACKAGE = Path(praisonaiagents.__file__).parent

# What may stand between two tokens of one expression: white space, a line
# continuation, a closing bracket as in ``(logging).info``, or a comment.
GAP = r"(?:[\s\\)]|#[^\n]*\n)*"
MAY_BE_SILENT = re.compile(rf":{GAP}pass\b")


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


def silent_handlers(place=""):
    """``(file, function, line)`` of each handler that is only ``pass``.

    Counts ``except Exception``, ``except BaseException`` and a bare ``except``.
    ``place`` is a file or a folder of ``praisonaiagents``, and ``file`` is
    relative to that package. ``function`` is the innermost one around the
    handler, or ``<module>``.
    """
    found = []

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            if (isinstance(child, ast.ExceptHandler) and len(child.body) == 1
                    and isinstance(child.body[0], ast.Pass)):
                caught = child.type.elts if isinstance(child.type, ast.Tuple) else [child.type]
                if child.type is None or any(
                        getattr(e, "id", None) in ("Exception", "BaseException") for e in caught):
                    found.append((file, function, child.lineno))
            named = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            visit(child, child.name if named else function)

    target = PACKAGE / place
    for path in sorted(target.rglob("*.py")) if target.is_dir() else [target]:
        text = path.read_text(encoding="utf-8")
        if "except" in text and MAY_BE_SILENT.search(text):
            file = path.relative_to(PACKAGE).as_posix()
            visit(parse(text), "<module>")
    return found
