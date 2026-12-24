"""CSV scenario loading for ``praisonai browser benchmark run --csv``."""
from praisonai_browser.benchmark import BrowserBenchmark

HEADER = "name,goal,url,ideal_steps,max_steps,category\n"
ROW = "Simple Google,Open google.com,https://www.google.com,1,10,simple\n"


def test_load_from_csv_reads_scenarios(tmp_path):
    path = tmp_path / "tests.csv"
    path.write_text(HEADER + ROW, encoding="utf-8")

    [case] = BrowserBenchmark.load_from_csv(str(path))

    assert case.name == "Simple Google"
    assert case.goal == "Open google.com"
    assert case.ideal_steps == 1
    assert case.max_steps == 10


def test_load_from_csv_accepts_utf8_bom(tmp_path):
    # Spreadsheet "CSV UTF-8" exports start with a BOM; it must not be
    # glued onto the first header and hide the ``name`` column.
    path = tmp_path / "tests.csv"
    path.write_bytes(b"\xef\xbb\xbf" + (HEADER + ROW).encode("utf-8"))

    [case] = BrowserBenchmark.load_from_csv(str(path))

    assert case.name == "Simple Google"
    assert case.category == "simple"
