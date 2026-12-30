"""What ocr() tells the provider about the document it sends."""

import importlib

import pytest

ocr = importlib.import_module("praisonai.capabilities.ocr")


@pytest.mark.parametrize("name, mime", [
    ("a.png", "image/png"), ("a.jpg", "image/jpeg"), ("A.JPEG", "image/jpeg"),
    ("a.gif", "image/gif"), ("a.webp", "image/webp"),
])
def test_local_picture_has_its_own_type(tmp_path, name, mime):
    (tmp_path / name).write_bytes(b"abc")
    assert ocr._to_document(str(tmp_path / name)) == {
        "type": "image_url", "image_url": f"data:{mime};base64,YWJj"}


@pytest.mark.parametrize("name", ["a.pdf", "a", "a#1.pdf"])
def test_other_local_files_are_sent_as_pdf(tmp_path, name):
    (tmp_path / name).write_bytes(b"abc")
    assert ocr._to_document(str(tmp_path / name)) == {
        "type": "document_url", "document_url": "data:application/pdf;base64,YWJj"}


@pytest.mark.parametrize("url, kind", [
    ("https://h/a.png", "image_url"),
    ("https://h/a.PNG?signature=x.y#z", "image_url"),
    ("https://h/a.pdf?preview=a.png", "document_url"),
    ("https://h/a", "document_url"),
    ("data:image/webp;base64,YWJj", "image_url"),
    ("data:application/pdf;base64,YWJj", "document_url"),
])
def test_urls_are_sent_as_they_are(url, kind):
    assert ocr._to_document(url) == {"type": kind, kind: url}
