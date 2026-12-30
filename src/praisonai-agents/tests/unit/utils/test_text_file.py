import pytest

from praisonaiagents.utils import text_file


@pytest.fixture(autouse=True)
def cp1252(monkeypatch):
    def windows_open(path, encoding):
        return open(path, encoding="cp1252" if encoding == "locale" else encoding)

    monkeypatch.setattr(text_file, "open", windows_open, raising=False)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_text_comes_back_whole(tmp_path, encoding):
    path = tmp_path / "f"
    path.write_bytes("un café\r\nà Noël\n".encode(encoding))
    assert text_file.read_text(path) == "un café\nà Noël\n"


def test_bytes_in_neither_encoding_raise(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"\x81\xe9")
    with pytest.raises(UnicodeDecodeError):
        text_file.read_text(path)
