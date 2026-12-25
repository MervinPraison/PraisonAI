"""The number of silent ``except Exception: pass`` blocks may only go down (T-08).

A failure in one of these blocks leaves no trace, which is how several
"setting accepted and ignored" findings stayed hidden (X-01, X-13, D-11). New
code must at least log at debug with ``exc_info=True``. When you convert
blocks, lower CEILING to the new count.
"""

import pytest

from tests import source_scan

CEILING = 41  # T-08 PRs (#6600-#6630) + agent.py __init__ local descriptor (T-05 2c)


def test_silent_except_blocks_do_not_grow():
    found = source_scan.silent_handlers()
    assert len(found) <= CEILING, (
        f"{len(found)} silent 'except Exception: pass' blocks, ceiling {CEILING}. "
        "Log the error (logger.debug(..., exc_info=True)) instead of passing. "
        f"Newest candidates: {found[-5:]}"
    )


def test_silent_handlers_finds_every_scope(tmp_path, monkeypatch):
    (tmp_path / "planted.py").write_text(
        "try: a()\nexcept Exception: pass\n"
        "def outer():\n"
        "    try: b()\n    except (KeyError, BaseException): pass\n"
        "    def inner():\n"
        "        try: c()\n        except: pass\n"
        "        try: d()\n        except KeyError: pass\n"
        "        try: e()\n        except Exception: log()\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(source_scan, "PACKAGE", tmp_path)
    expected = [("planted.py", "<module>", 2), ("planted.py", "outer", 5), ("planted.py", "inner", 8)]
    assert source_scan.silent_handlers() == source_scan.silent_handlers("planted.py") == expected
    with pytest.raises(FileNotFoundError):
        source_scan.silent_handlers("moved.py")
