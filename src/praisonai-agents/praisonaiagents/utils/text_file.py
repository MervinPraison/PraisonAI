"""Read a text file that an older release may have saved in the platform's encoding."""


def read_text(path) -> str:
    """Read UTF-8 text (with or without a BOM), or else text in the platform's encoding.

    Raises ``UnicodeDecodeError`` when the file is neither.
    """
    try:
        with open(path, encoding="utf-8-sig") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, encoding="locale") as f:
            return f.read()
