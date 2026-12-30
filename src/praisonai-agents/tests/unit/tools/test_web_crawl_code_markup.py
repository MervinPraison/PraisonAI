"""Markup inside <pre>/<code> stays in the code instead of leaking around it."""

from praisonaiagents.tools.web_crawl_tools import _html_to_markdown


def md(html):
    return _html_to_markdown(html, base_url="https://example.com/")[0]


def test_br_inside_pre_is_a_line_break():
    assert md("<pre>line1<br>line2</pre>") == "```\nline1\nline2\n```"


def test_bold_inside_pre_keeps_only_text():
    assert md("<pre>x = <b>1</b></pre>") == "```\nx = 1\n```"


def test_link_inside_pre_keeps_only_text():
    assert md('<pre><a href="/f">foo</a>()</pre>') == "```\nfoo()\n```"


def test_link_inside_inline_code_keeps_only_text():
    assert md('<p>Call <code><a href="/f">foo</a></code> now</p>') == "Call `foo` now"


def test_link_around_inline_code_still_works():
    assert md('<p>Call <a href="/f"><code>foo</code></a> now</p>') == "Call [`foo`](https://example.com/f) now"


def test_link_opened_before_code_and_closed_inside_it_is_closed():
    assert md('<p><a href="/f">x<code>y</a></code></p>') == "[x](https://example.com/f)`y`"


def test_bold_opened_before_code_and_closed_inside_it_is_closed():
    assert md("<p><b>x<code>y</b></code> z</p>") == "**x**`y` z"


def test_bold_opened_inside_code_and_closed_after_it_adds_nothing():
    assert md("<p><code><b>x</code></b> <b>y</b></p>") == "`x` **y**"
