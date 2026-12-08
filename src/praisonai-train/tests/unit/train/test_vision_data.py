"""vision_data: dataset rows -> chat messages for any vision-language model."""
import copy
from pathlib import Path

import pytest

from praisonai_train.train import vision_data as vd

DEFAULT = "Describe the image."


def conv(row, **config):
    return vd.to_messages(row, config, DEFAULT)["messages"]


def user_parts(messages, kind):
    user = next(m for m in messages if m["role"] == "user")
    return [p for p in user["content"] if p["type"] == kind]


class TestColumns:

    @pytest.mark.parametrize("prompt_col", vd.PROMPT_ALIASES)
    def test_prompt_column_aliases_are_per_row(self, prompt_col):
        msgs = conv({"image": "I", prompt_col: "What is the total?", "answer": "42"})
        assert user_parts(msgs, "text") == [{"type": "text", "text": "What is the total?"}]

    @pytest.mark.parametrize("answer_col", vd.ANSWER_ALIASES)
    def test_answer_column_aliases(self, answer_col):
        msgs = conv({"image": "I", answer_col: "A"})
        assert msgs[-1] == {"role": "assistant", "content": [{"type": "text", "text": "A"}]}
        # no prompt column -> the fixed instruction is the fallback
        assert user_parts(msgs, "text")[0]["text"] == DEFAULT

    def test_explicit_columns_win_over_aliases(self):
        row = {"img": "I", "q": "Q?", "a": "yes", "question": "other", "answer": "no"}
        msgs = conv(row, image_column="img", prompt_column="q", answer_column="a")
        assert user_parts(msgs, "text")[0]["text"] == "Q?"
        assert msgs[-1]["content"][0]["text"] == "yes"

    def test_caption_column_is_still_read(self):
        msgs = conv({"photo": "P", "label": "cat"}, image_column="photo", caption_column="label")
        assert msgs[-1]["content"][0]["text"] == "cat"

    def test_fixed_instruction_and_old_key(self):
        assert user_parts(conv({"image": "I", "caption": "c"}, instruction="Read it."),
                          "text")[0]["text"] == "Read it."
        assert user_parts(conv({"image": "I", "caption": "c"}, vision_instruction="Old."),
                          "text")[0]["text"] == "Old."

    def test_json_answer_is_serialised(self):
        msgs = conv({"image": "I", "answer": {"total": 42, "vendor": "ACME"}})
        assert msgs[-1]["content"][0]["text"] == '{"total": 42, "vendor": "ACME"}'

    def test_several_image_columns_and_list_column(self):
        msgs = conv({"front": "F", "back": ["B1", "B2"], "answer": "a"},
                    image_column=["front", "back"])
        assert [p["image"] for p in user_parts(msgs, "image")] == ["F", "B1", "B2"]
        msgs = conv({"images": ["X", "Y"], "answer": "a"})
        assert [p["image"] for p in user_parts(msgs, "image")] == ["X", "Y"]

    def test_missing_columns_name_the_config_keys(self):
        with pytest.raises(KeyError, match="image_column"):
            conv({"img": "x", "answer": "y"})
        with pytest.raises(KeyError, match="prompt_column"):
            conv({"image": "x", "answer": "y"}, prompt_column="q")

    def test_empty_image_list_is_refused(self):
        with pytest.raises(ValueError, match="no image"):
            conv({"images": [], "answer": "y"})


class TestChatRows:

    def test_images_column_fills_placeholders_in_order(self):
        row = {"messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Compare"},
                                         {"type": "image"}]},
            {"role": "assistant", "content": "Left is bigger."}],
            "images": ["L", "R"]}
        before = copy.deepcopy(row)
        msgs = conv(row)
        assert [p["image"] for p in user_parts(msgs, "image")] == ["L", "R"]
        assert msgs[1]["content"] == [{"type": "text", "text": "Left is bigger."}]
        assert row == before

    def test_inline_images_and_openai_style(self):
        row = {"messages": [
            {"role": "user", "content": [
                {"type": "image", "image": "a.png"},
                {"type": "image_url", "image_url": {"url": "https://x/b.png"}},
                "What changed?"]},
            {"role": "assistant", "content": [{"type": "text", "text": "Colour."}]}]}
        msgs = conv(row)
        assert [p["image"] for p in user_parts(msgs, "image")] == ["a.png", "https://x/b.png"]
        assert user_parts(msgs, "text") == [{"type": "text", "text": "What changed?"}]

    def test_images_without_placeholders_go_first_in_the_user_turn(self):
        row = {"messages": [{"role": "user", "content": "Read it"},
                            {"role": "assistant", "content": "ok"}], "images": ["I"]}
        assert conv(row)[0]["content"] == [{"type": "image", "image": "I"},
                                           {"type": "text", "text": "Read it"}]

    def test_count_mismatch_is_refused(self):
        row = {"messages": [{"role": "user", "content": [{"type": "image"}, {"type": "image"}]},
                            {"role": "assistant", "content": "x"}], "images": ["one"]}
        with pytest.raises(ValueError, match="2 image placeholder"):
            conv(row)
        with pytest.raises(ValueError, match="no images"):
            conv({"messages": row["messages"]})

    def test_conversations_key_and_multi_turn(self):
        row = {"conversations": [
            {"role": "user", "content": [{"type": "image", "image": "I"}, {"type": "text", "text": "a?"}]},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "b?"},
            {"role": "assistant", "content": "B"}]}
        msgs = conv(row)
        assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
        prompt, ref = vd.split_for_generation(msgs)
        assert ref == "B" and len(prompt) == 3

    def test_bad_message_is_refused(self):
        with pytest.raises(ValueError, match="role"):
            conv({"messages": [{"content": "x"}]})


class TestSystemAndPaths:

    def test_system_prompt_added_once(self):
        msgs = conv({"image": "I", "answer": "a"}, system_prompt="Reply in JSON.")
        assert msgs[0] == {"role": "system", "content": [{"type": "text", "text": "Reply in JSON."}]}
        row = {"messages": [{"role": "system", "content": "Own."},
                            {"role": "user", "content": [{"type": "image", "image": "I"}]},
                            {"role": "assistant", "content": "a"}]}
        msgs = conv(row, system_prompt="Reply in JSON.")
        assert [m["role"] for m in msgs].count("system") == 1
        assert msgs[0]["content"][0]["text"] == "Own."

    def test_image_root_joins_relative_paths_only(self):
        msgs = conv({"images": ["a.png", "/abs/b.png", "https://h/c.png"], "answer": "x"},
                    image_root="/data")
        assert [p["image"] for p in user_parts(msgs, "image")] == [
            "/data/a.png", "/abs/b.png", "https://h/c.png"]

    @pytest.mark.parametrize("uses_placeholder", [True, False], ids=["placeholder", "inserted"])
    def test_chat_image_root_is_applied_once(self, uses_placeholder, tmp_path):
        absolute = str(tmp_path / "absolute.png")
        images = ["a.png", absolute]
        content = [{"type": "image"} for _ in images] if uses_placeholder else []
        row = {"messages": [{"role": "user", "content": content}], "images": images}

        assert vd.images_in(conv(row, image_root="assets")) == [
            str(Path("assets") / "a.png"), absolute]


class TestEvalHelpers:

    def test_split_for_generation_and_images(self):
        msgs = conv({"image": "I", "question": "Q", "answer": "A"})
        prompt, ref = vd.split_for_generation(msgs)
        assert ref == "A" and prompt == msgs[:-1]
        assert vd.images_in(prompt) == ["I"]
        with pytest.raises(ValueError):
            vd.split_for_generation(prompt)

    def test_holdout_split(self):
        rows = list(range(20))
        assert vd.holdout_split(rows, 0) == (rows, [])
        train, held = vd.holdout_split(rows, 0.25, seed=1)
        assert len(held) == 5 and len(train) == 15
        assert sorted(train + held) == rows
        assert vd.holdout_split(rows, 0.25, seed=1) == (train, held)  # deterministic
        assert len(vd.holdout_split(rows, 3)[1]) == 3
        with pytest.raises(ValueError, match="no training rows"):
            vd.holdout_split(rows, 20)
