"""Script purity is opt-in: no language is assumed.

``validate`` used to check every output against the Tamil block unless the
config said otherwise, so an English (or Hindi, or Spanish) dataset run through
``praisonai-train validate data.jsonl`` lost every row as ``low_script_purity``.
"""

import json

from typer.testing import CliRunner

from praisonai_train.cli.commands import data as data_cmd  # noqa: F401  (registers cmds)
from praisonai_train.cli.commands.train import app
from praisonai_train.data import score

runner = CliRunner()

ENGLISH = [{"instruction": f"Question number {i} about topic {i * 7}?", "input": "",
            "output": f"A complete English answer, number {i}, that ends properly."}
           for i in range(5)]
TAMIL = "இது ஒரு முழுமையான தமிழ் பதில். இது நன்றாக முடிகிறது."


def test_an_english_corpus_keeps_its_rows_by_default():
    res = score(ENGLISH, {"near_dup": False})
    assert "low_script_purity" not in res["drops"]
    assert "script_review" not in res["flags"]
    assert res["kept_n"] == len(ENGLISH)


def test_a_configured_script_is_still_enforced():
    res = score(ENGLISH, {"near_dup": False, "script_range": [0x0B80, 0x0BFF]})
    assert res["drops"].get("low_script_purity") == len(ENGLISH)


def test_the_configured_script_keeps_its_own_rows():
    rows = [{"instruction": "கேள்வி", "input": "", "output": TAMIL}]
    res = score(rows, {"near_dup": False, "script_range": [0x0B80, 0x0BFF]})
    assert res["kept_n"] == 1


def test_validate_without_a_config_does_not_drop_english(tmp_path):
    src = tmp_path / "english.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in ENGLISH))
    out = tmp_path / "clean.jsonl"
    result = runner.invoke(app, ["validate", str(src), "--out", str(out),
                                 "--no-near-dup"])
    assert result.exit_code == 0, result.output
    assert len(out.read_text().splitlines()) == len(ENGLISH)


def test_the_help_no_longer_claims_a_tamil_default():
    result = runner.invoke(app, ["validate", "--help"])
    assert "default is" not in result.output.lower()
    assert "script_range" in result.output


def test_the_shipped_validate_template_assumes_no_language():
    """setup/validate.yaml is the template people copy; it named Tamil."""
    import yaml
    from pathlib import Path

    import praisonai_train

    template = Path(praisonai_train.__file__).parent / "setup" / "validate.yaml"
    cfg = yaml.safe_load(template.read_text())
    res = score(ENGLISH, {**cfg, "near_dup": False})
    assert "low_script_purity" not in res["drops"]
    assert res["kept_n"] == len(ENGLISH)
