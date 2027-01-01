"""Character terms shared by memory, tool and knowledge keyword search."""

import re
from typing import Iterator


# Han ideographs, Hiragana/Katakana and Hangul (syllables and jamo).
CJK_RUN_RE = re.compile(
    "[\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u3400-\u4dbf"
    "\u4e00-\u9fff\uac00-\ud7a3\uf900-\ufaff]+"
)


def cjk_terms(run: str) -> Iterator[str]:
    """Yield one standalone character or the overlapping bigrams in a run."""
    if len(run) == 1:
        yield run
    else:
        for index in range(len(run) - 1):
            yield run[index:index + 2]
