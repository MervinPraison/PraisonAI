"""Recipe prompt text must not recommend deprecated video model IDs (#5180)."""

from pathlib import Path

import pytest

FEATURES = Path(__file__).resolve().parents[2] / "praisonai_code" / "cli" / "features"
# runwayml/gen4_turbo needs input_reference, so it is not valid for text-only recipes.
# Google shut down the gemini/veo-3.1 preview ids on Oct 22, 2026.
# OpenAI shut down sora-2 on Sep 24, 2026, with no one-to-one replacement.
DISALLOWED = ("veo-3.0-generate-preview", "runway/gen-3", "runwayml/gen4_turbo", "openai/sora-2",
              "gemini/veo-3.1-generate-preview")


@pytest.mark.parametrize("name", ["recipe_creator.py", "recipe_prompts.py"])
def test_recipe_prompts_use_current_video_ids(name):
    text = (FEATURES / name).read_text(encoding="utf-8")
    for stale in DISALLOWED:
        assert stale not in text
    assert "vertex_ai/veo-3.1-generate-001" in text
