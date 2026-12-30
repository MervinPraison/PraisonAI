"""Read a text file that an older release may have saved in the platform's encoding."""
import io


def open_text(path) -> io.StringIO:
    """Open UTF-8 text (with or without a BOM), or else text in the platform's encoding.

    The stream's ``name`` is the path, so a YAML error still names the file.
    Raises ``UnicodeDecodeError`` when the file is neither.
    """
    try:
        with open(path, encoding="utf-8-sig") as f:
            stream = io.StringIO(f.read())
    except UnicodeDecodeError:
        with open(path, encoding="locale") as f:
            stream = io.StringIO(f.read())
    stream.name = str(path)
    return stream


def read_text(path) -> str:
    """The text of ``open_text(path)``."""
    return open_text(path).getvalue()
