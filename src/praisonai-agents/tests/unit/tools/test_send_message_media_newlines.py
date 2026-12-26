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
