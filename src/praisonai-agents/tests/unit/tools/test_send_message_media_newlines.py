"""send_message keeps the message's line breaks when it carries MEDIA: directives."""

from praisonaiagents.tools.messaging_tools import _parse_media


def test_line_breaks_survive_a_media_directive():
    message = "Weekly report:\n- sales up\n- costs down\n\nMEDIA:/tmp/report.pdf"
    text, media = _parse_media(message)
    assert text == "Weekly report:\n- sales up\n- costs down"
    assert media == ["/tmp/report.pdf"]


def test_indentation_outside_the_directive_line_is_kept():
    message = "Run this:\n\n    pip install foo\n\nLog attached MEDIA:/tmp/log.txt"
    text, media = _parse_media(message)
    assert text == "Run this:\n\n    pip install foo\n\nLog attached"
    assert media == ["/tmp/log.txt"]


def test_media_line_between_paragraphs_leaves_one_blank_line():
    text, media = _parse_media("Hello\n\nMEDIA:/tmp/a.png\n\nWorld")
    assert text == "Hello\n\nWorld"
    assert media == ["/tmp/a.png"]


def test_crlf_media_line_between_paragraphs_leaves_one_blank_line():
    text, media = _parse_media("Hello\r\n\r\nMEDIA:/tmp/a.png\r\n\r\nWorld")
    assert text == "Hello\r\n\r\nWorld"
    assert media == ["/tmp/a.png"]


def test_first_line_keeps_its_indentation():
    text, media = _parse_media("    step one\n    step two\nMEDIA:/tmp/report.pdf")
    assert text == "    step one\n    step two"
    assert media == ["/tmp/report.pdf"]


def test_blank_lines_away_from_the_directive_are_kept():
    text, _ = _parse_media("Intro\n\n\nCode\nMEDIA:/x")
    assert text == "Intro\n\n\nCode"


def test_trailing_spaces_on_the_last_line_are_kept():
    text, _ = _parse_media("A\nMEDIA:/x\nB  ")
    assert text == "A\nB  "


def test_crlf_text_before_a_trailing_directive_has_no_stray_cr():
    text, media = _parse_media("Hello\r\nMEDIA:/x")
    assert text == "Hello"
    assert media == ["/x"]
    text, _ = _parse_media("Hello\r\nLog MEDIA:/x\r\n")
    assert text == "Hello\r\nLog"
