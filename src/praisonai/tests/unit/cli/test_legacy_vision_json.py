"""The legacy vision CLI owns its explicit JSON stdout envelope."""

import json
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def legacy_vision(monkeypatch, tmp_path):
    from praisonai.cli.main import PraisonAI

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(PraisonAI, "read_stdin_if_available", lambda self: None)
    image = tmp_path / "scene.png"

    def run(*flags):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setattr(sys, "argv", [
            "praisonai", "-p", "Describe", "--image", str(image),
            "--output", "json", "-v", "--no-rules", "--no-tools", *flags,
        ])
        return PraisonAI().run()

    return run, image


def fake_completion(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_vision_json_keeps_answer_literal_and_diagnostics_on_stderr(monkeypatch, capsys, legacy_vision):
    import litellm
    from praisonai.cli.features.guardrail import GuardrailHandler
    from praisonai.cli.main import PraisonAI

    run, image = legacy_vision
    image.write_bytes(b"mocked image input")
    description = f"Error: Image file not found: {image} [literal]"
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: fake_completion(description))
    monkeypatch.setattr(GuardrailHandler, "validate_output", lambda self, *args: (True, "Checked"))

    def preprocess(self, prompt):
        print("Prompt diagnostic")
        return prompt

    monkeypatch.setattr(PraisonAI, "_rewrite_query_if_enabled", preprocess)
    assert run("--guardrail", "Check description", "--save") == description
    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope["result"] == description
    assert envelope["status"] == "ok"
    assert envelope["model"]
    assert "Prompt diagnostic" in captured.err
    assert "Checked" in captured.err
    assert "Output saved to:" in captured.err
    saved, = (image.parent / "output" / "prompts").glob("*.md")
    assert description in saved.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", ["missing", "provider", "empty"])
def test_vision_json_distinguishes_failure(monkeypatch, capsys, legacy_vision, failure):
    import litellm

    run, image = legacy_vision
    if failure != "missing":
        image.write_bytes(b"mocked image input")

    def complete(**kwargs):
        if failure == "provider":
            raise RuntimeError("Synthetic provider failure")
        return fake_completion("")

    monkeypatch.setattr(litellm, "completion", complete)
    with pytest.raises(SystemExit) as exit_info:
        run()
    assert exit_info.value.code == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "failed"
    assert envelope["result"] is None
    expected_errors = {
        "missing": "Image file not found",
        "provider": "Synthetic provider failure",
        "empty": "returned no text",
    }
    assert expected_errors[failure] in envelope["error"]


def test_older_code_retains_string_api_and_reports_missing_json_capability(monkeypatch, capsys, legacy_vision):
    from praisonai.cli.features.image import ImageHandler

    run, image = legacy_vision
    monkeypatch.delattr(ImageHandler, "execute_result", raising=False)
    assert ImageHandler().execute(prompt="Describe", image_path=str(image)).startswith("Error:")
    with pytest.raises(SystemExit) as exit_info:
        run()
    assert exit_info.value.code == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["status"] == "failed"
    assert "Upgrade praisonai-code" in envelope["error"]


def test_modern_vision_caller_keeps_stdout_ownership(monkeypatch, capsys, tmp_path):
    from praisonai.cli.features.image import ImageHandler
    from praisonai.cli.main import PraisonAI

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(ImageHandler, "execute", lambda self, **kwargs: "modern description")
    app = PraisonAI()
    app.args = SimpleNamespace(image="scene.png", llm=None, no_rules=True, no_tools=True)
    app._resolve_display_mode = lambda: "json"
    assert app.handle_direct_prompt("Describe") == "modern description"
    assert capsys.readouterr().out == ""


def test_typed_multi_image_result_preserves_legacy_string_callers(monkeypatch, tmp_path):
    import litellm
    from praisonai_code.cli.features.image import ImageHandler

    handler = ImageHandler()
    first, second = tmp_path / "one.png", tmp_path / "two.png"
    first.write_bytes(b"first mocked image")
    images = f"{first}, {second}"
    failed = handler.execute_result("Describe", images)
    assert failed.text is None
    assert failed.error == handler.execute("Describe", images)
    second.write_bytes(b"second mocked image")
    monkeypatch.setattr(litellm, "completion", lambda **kwargs: fake_completion(failed.error))
    succeeded = handler.execute_result("Read the error visible in the images", images)
    assert succeeded.error is None
    assert succeeded.text == failed.error
    assert handler.execute("Describe", images) == failed.error
