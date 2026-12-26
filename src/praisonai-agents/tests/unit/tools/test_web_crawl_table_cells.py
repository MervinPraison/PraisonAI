"""Adjacent table cells are kept apart in the crawled Markdown."""

from praisonaiagents.tools.web_crawl_tools import _html_to_markdown


def md(html):
    return _html_to_markdown(html, base_url="https://example.com/")[0]


def test_adjacent_cells_are_separated():
    html = (
        "<table><tr><th>Name</th><th>Score</th></tr>"
        "<tr><td>Bob</td><td>3</td></tr></table>"
    )
    out = md(html)
    assert "Name | Score" in out
    assert "Bob | 3" in out
    assert "Bob3" not in out


def test_whitespace_between_cells_keeps_row_on_one_line():
    html = "<table>\n  <tr>\n    <td>Bob</td>\n    <td>3</td>\n  </tr>\n</table>"
    assert md(html) == "Bob | 3"


def test_rows_stay_on_separate_lines():
    html = "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>"
    lines = [line for line in md(html).split("\n") if line]
    assert lines == ["a | b", "c | d"]


def test_cell_with_link_and_block_content():
    html = '<table><tr><td><p>a</p></td><td><a href="/q">b</a></td></tr></table>'
    assert md(html) == "a | [b](https://example.com/q)"
