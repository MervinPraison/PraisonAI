"""smtp_read_inbox(folder=...) reads the folder it is given."""
import imaplib
from unittest import mock

import pytest

from praisonaiagents.tools import email_tools

RAW = b"From: a@example.com\r\nSubject: Hello\r\nDate: Mon, 1 Jan 2024 00:00:00 +0000\r\n\r\nbody\r\n"


class _FakeIMAP:
    selected = []

    def __init__(self, host, port):
        pass

    def login(self, user, password):
        return "OK", [b""]

    def select(self, mailbox="INBOX", readonly=False):
        type(self).selected.append(mailbox)
        if mailbox.strip('"') not in ("INBOX", "Sent Items", "Envoy&AOk-s"):
            return "NO", [b"Mailbox does not exist"]
        return "OK", [b"1"]

    def search(self, charset, *criteria):
        return "OK", [b"1"]

    def fetch(self, uid, parts):
        return "OK", [(b"1 (RFC822 {1}", RAW)]

    def logout(self):
        return "BYE", [b""]


@pytest.fixture
def fake_imap(monkeypatch):
    monkeypatch.setenv("EMAIL_ADDRESS", "me@example.com")
    monkeypatch.setenv("EMAIL_PASSWORD", "secret")
    _FakeIMAP.selected = []
    with mock.patch.object(imaplib, "IMAP4_SSL", _FakeIMAP):
        yield _FakeIMAP


def test_reads_the_given_folder(fake_imap):
    result = email_tools.smtp_read_inbox(limit=5, folder="Sent Items")
    assert fake_imap.selected == ['"Sent Items"']
    assert "Subject: Hello" in result


def test_default_folder_is_inbox(fake_imap):
    result = email_tools.smtp_read_inbox()
    assert [m.strip('"') for m in fake_imap.selected] == ["INBOX"]
    assert "Subject: Hello" in result


def test_missing_folder_is_reported(fake_imap):
    result = email_tools.smtp_read_inbox(folder="Nope")
    assert result == "Could not open mailbox folder: Nope"


def test_non_ascii_folder_is_sent_as_modified_utf7(fake_imap):
    result = email_tools.smtp_read_inbox(folder="Envoyés")
    assert fake_imap.selected == ['"Envoy&AOk-s"']
    assert "Subject: Hello" in result


def test_ampersand_in_folder_is_escaped(fake_imap):
    email_tools.smtp_read_inbox(folder="R&D")
    assert fake_imap.selected == ['"R&-D"']


def test_folder_error_survives_failed_logout(fake_imap, monkeypatch):
    def broken_logout(self):
        raise imaplib.IMAP4.abort("socket error: EOF")

    monkeypatch.setattr(fake_imap, "logout", broken_logout)
    monkeypatch.setattr(fake_imap, "shutdown", lambda self: None, raising=False)
    result = email_tools.smtp_read_inbox(folder="Nope")
    assert result == "Could not open mailbox folder: Nope"
