"""
TDD tests for bot markdown-aware message chunking.

Smart chunking splits long bot responses at paragraph boundaries
while preserving code fences and markdown structure.
"""

import pytest


class TestChunkMessage:
    """Tests for chunk_message function."""

    def _chunk(self, text, max_length=100, preserve_fences=True):
        from praisonai_bot.bots._chunk import chunk_message
        return chunk_message(text, max_length=max_length, preserve_fences=preserve_fences)

    def test_short_message_no_split(self):
        """Short messages are returned as single chunk."""
        chunks = self._chunk("Hello world!", max_length=100)
        assert len(chunks) == 1
        assert chunks[0] == "Hello world!"

    def test_empty_message(self):
        """Empty message returns single empty chunk."""
        chunks = self._chunk("")
        assert len(chunks) == 1
        assert chunks[0] == ""

    def test_split_at_paragraph_boundary(self):
        """Long text splits at paragraph boundaries (blank lines)."""
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        chunks = self._chunk(text, max_length=30)
        assert len(chunks) >= 2
        # Each chunk should contain complete paragraphs
        combined = "\n\n".join(chunks)
        assert "Paragraph one." in combined
        assert "Paragraph two." in combined
        assert "Paragraph three." in combined

    def test_never_split_inside_code_fence(self):
        """Code fences are kept intact even if they exceed max_length."""
        text = "Before\n\n```python\ndef hello():\n    print('Hello world!')\n    return True\n```\n\nAfter"
        chunks = self._chunk(text, max_length=50, preserve_fences=True)
        # The code fence should be in a single chunk
        fence_chunk = [c for c in chunks if "```python" in c]
        assert len(fence_chunk) == 1
        assert "```" in fence_chunk[0]
        # Fence must be properly closed
        assert fence_chunk[0].count("```") == 2

    def test_code_fence_with_blank_lines_stays_whole(self):
        """A blank line inside a code fence is not a split point."""
        code = "```python\nimport os\n\n\ndef cwd():\n    return os.getcwd()\n```"
        text = f"Use this helper to read the folder:\n{code}\nThen call it from main."
        chunks = self._chunk(text, max_length=90)
        assert chunks == [
            "Use this helper to read the folder:",
            f"{code}\nThen call it from main.",
        ]

    def test_deeper_indented_fence_line_is_code(self):
        """Backticks indented four spaces do not close a top-level fence."""
        code = "```text\n" + "x" * 50 + "\n    ```\n\nstill code\n```"
        text = f"{code}\n\nThis is prose after the block."
        assert self._chunk(text, max_length=90) == [code, "This is prose after the block."]

    @pytest.mark.parametrize(
        "before, opening, inner, whole",
        [
            # Outside a list a close has at most three spaces, also for an indented opening.
            ("", "  ```text", "    ```", True),
            ("- item\n\nIntro.\n\n", "  ```text", "    ```", True),
            ("", "  ```text", "   ```", False),
            # In a list item the three spaces count from the content of the item.
            ("- item\n\n", "  ```text", "     ```", False),
            ("- item\n\n", "  ```text", "      ```", True),
            ("", "- ```text", "     ```", False),
            ("", "- ```text", "      ```", True),
        ],
    )
    @pytest.mark.parametrize("cap", [90, 60])
    def test_close_is_measured_from_the_list_item(self, before, opening, inner, whole, cap):
        """A backtick line that is too deep is code, so the block goes on."""
        from praisonai_bot.bots._chunk import _split_blocks, enforce_hard_cap

        code = "\n".join([opening, "  " + "x" * 40, inner])
        text = f"{before}{code}\n  still code\n  ```\n\n" + "Prose here. " * 6
        blocks = [block for _, block in _split_blocks(text, True)]
        assert (f"{code}\n  still code\n  ```" in blocks) is whole
        assert (code in blocks) is not whole
        if whole:
            chunks = enforce_hard_cap(self._chunk(text, max_length=cap), cap)
            assert "```" not in chunks[-1]
            assert all(len(piece) <= cap for piece in chunks)

    @pytest.mark.parametrize(
        "opening, indent",
        [("   ```sh", "   "), ("      ```sh", "      "), ("- ```sh", "  "), ("10. ```sh", "    ")],
    )
    def test_fence_in_a_list_ends_at_its_own_close(self, opening, indent):
        """The indented close is found, so the prose after it stays prose."""
        from praisonai_bot.bots._chunk import enforce_hard_cap

        code = [f"{indent}echo step {i}" for i in range(12)]
        text = "\n".join([opening, *code, f"{indent}```", "", "This is prose. " * 5])
        chunks = enforce_hard_cap(self._chunk(text, max_length=80), 80)

        assert chunks[-1] == ("This is prose. " * 5).strip()
        lines = [line for piece in chunks[:-1] for line in piece.split("\n")]
        assert [line.strip() for line in lines if "```" not in line] == [c.strip() for c in code]
        assert all(len(piece) <= 80 and piece.count("```") == 2 for piece in chunks[:-1])

    @pytest.mark.parametrize(
        "opening, indent, in_list",
        [("- ```python", 2, 2), ("10. ```python", 4, 4), ("  - ```python", 4, 2), ("  ```python", 2, 0)],
    )
    def test_indented_python_can_be_copied_from_every_piece(self, opening, indent, in_list):
        """A piece shows the code without the indentation of the list it was in."""
        from praisonai_bot.bots._chunk import enforce_hard_cap

        code = [line for i in range(8) for line in (f"def step_{i}():", f"    return {i}")]
        body = [" " * indent + line for line in code]
        text = "\n".join([opening, *body, " " * indent + "```"])
        first, *rest = enforce_hard_cap(self._chunk(text, max_length=80), 80)

        shown = [line[in_list:] for line in first.split("\n")[1:-1]]
        assert rest
        for piece in rest:
            lines = piece.split("\n")
            assert lines[0] == "```python" and lines[-1] == "```" and len(piece) <= 80
            shown += lines[1:-1]
        assert shown == code

    @pytest.mark.parametrize("opening", ["-\t```python", "1.\t```python", "  -\t```python"])
    @pytest.mark.parametrize("indent", ["    ", "\t"])
    def test_tab_after_a_list_marker_counts_as_columns(self, opening, indent):
        """The code and the close stay in the list item, at column four."""
        from praisonai_bot.bots._chunk import enforce_hard_cap

        code = [line for i in range(8) for line in (f"def step_{i}():", f"    return {i}")]
        text = "\n".join([opening, *(indent + line for line in code), indent + "```"])
        first, *rest = enforce_hard_cap(self._chunk(text, max_length=80), 80)

        start, *shown, end = first.split("\n")
        assert (start, end) == (opening.lstrip(), "    ```")
        assert all(line.startswith("    ") for line in shown)
        shown = [line[4:] for line in shown]
        assert rest
        for piece in rest:
            lines = piece.split("\n")
            assert lines[0] == "```python" and lines[-1] == "```" and len(piece) <= 80
            shown += lines[1:-1]
        assert shown == code

    def test_tab_in_code_is_kept(self):
        """Only the indentation of the list is removed, not a tab in the code."""
        from praisonai_bot.bots._chunk import enforce_hard_cap

        text = "\n".join(["- ```make", *(f"  step{i}:\n  \techo {i}" for i in range(8)), "  ```"])
        _, *rest = enforce_hard_cap(self._chunk(text, max_length=60), 60)
        assert rest
        assert all(line == "\t" + line.strip() for p in rest for line in p.split("\n") if "echo" in line)

    def test_long_code_fence_with_blank_lines_is_split_into_valid_fences(self):
        """A fence over the cap keeps its lines, and every piece is a fence."""
        from praisonai_bot.bots._chunk import enforce_hard_cap

        code = "\n\n".join(
            f"def step_{i}():\n    # Run step {i}.\n    return {i}" for i in range(8)
        )
        text = f"Here are the steps.\n\n```python\n{code}\n```\n\nDone."
        chunks = enforce_hard_cap(self._chunk(text, max_length=120), 120)

        assert chunks[0] == "Here are the steps."
        assert chunks[-1] == "Done."
        pieces = chunks[1:-1]
        for piece in pieces:
            assert len(piece) <= 120
            assert piece.startswith("```python\n") and piece.endswith("\n```")
        body = "\n".join(p[len("```python\n"):-len("\n```")] for p in pieces)
        assert body == code

    def test_split_at_sentence_boundary_fallback(self):
        """If no paragraph breaks, split at sentence boundaries."""
        text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
        chunks = self._chunk(text, max_length=40)
        assert len(chunks) >= 2
        # No chunk should start mid-sentence (roughly)
        for chunk in chunks:
            assert len(chunk) <= 80  # Some tolerance

    def test_preserves_all_content(self):
        """All original content is preserved across chunks."""
        text = "A" * 50 + "\n\n" + "B" * 50 + "\n\n" + "C" * 50
        chunks = self._chunk(text, max_length=60)
        combined = "\n\n".join(chunks)
        assert "A" * 50 in combined
        assert "B" * 50 in combined
        assert "C" * 50 in combined

    def test_max_length_respected(self):
        """Chunks respect max_length (except for indivisible blocks)."""
        text = "Short.\n\n" + "Medium paragraph here.\n\n" + "Another one."
        chunks = self._chunk(text, max_length=30)
        for chunk in chunks:
            # Allow some tolerance for indivisible blocks
            assert len(chunk) <= 60 or "```" in chunk

    def test_multiple_code_fences(self):
        """Multiple code fences are each kept intact."""
        text = "Intro\n\n```js\nconsole.log('a');\n```\n\nMiddle\n\n```py\nprint('b')\n```\n\nEnd"
        chunks = self._chunk(text, max_length=40, preserve_fences=True)
        combined = "\n\n".join(chunks)
        assert combined.count("```js") == 1
        assert combined.count("```py") == 1

    def test_preserve_fences_false_allows_splitting(self):
        """With preserve_fences=False, code blocks can be split."""
        text = "```\n" + "x\n" * 100 + "```"
        chunks = self._chunk(text, max_length=50, preserve_fences=False)
        # Should be split since fences aren't preserved
        assert len(chunks) >= 2

    def test_single_long_line_gets_hard_split(self):
        """A single very long line with no breaks gets hard-split."""
        text = "A" * 500
        chunks = self._chunk(text, max_length=100)
        assert len(chunks) >= 5
        for chunk in chunks:
            assert len(chunk) <= 100


class TestEnforceHardCap:
    """Tests for enforce_hard_cap — the outbound over-cap guard (Issue #4319)."""

    def _cap(self, chunks, max_length):
        from praisonai_bot.bots._chunk import enforce_hard_cap
        return enforce_hard_cap(chunks, max_length)

    def test_under_cap_chunks_unchanged(self):
        """Chunks already within the cap pass through untouched."""
        chunks = ["short one", "short two"]
        assert self._cap(chunks, 100) == chunks

    def test_over_cap_prose_is_split(self):
        """An over-cap plain chunk is split so every piece fits."""
        big = "word " * 200  # ~1000 chars
        result = self._cap([big], 100)
        assert len(result) >= 2
        for piece in result:
            assert len(piece) <= 100

    def test_over_cap_fence_is_split_and_rebalanced(self):
        """An over-cap code fence is split with each piece a valid fence."""
        body = "\n".join(f"line {i}" for i in range(400))
        fence = "```python\n" + body + "\n```"
        assert len(fence) > 100
        result = self._cap([fence], 100)
        assert len(result) >= 2
        for piece in result:
            assert len(piece) <= 100
            # Each emitted piece is a balanced, valid fence.
            assert piece.count("```") == 2
            assert piece.startswith("```")
            assert piece.rstrip().endswith("```")

    def test_over_cap_fence_preserves_language_hint(self):
        """The language hint is carried onto every re-opened fence piece."""
        body = "\n".join(f"row{i}" for i in range(300))
        fence = "```json\n" + body + "\n```"
        result = self._cap([fence], 80)
        assert len(result) >= 2
        for piece in result:
            assert piece.startswith("```json")

    def test_no_content_lost_across_split_fence(self):
        """The source characters all survive the fence split (order preserved)."""
        body = "".join(f"payload-{i}\n" for i in range(50)).rstrip()
        fence = "```\n" + body + "\n```"
        result = self._cap([fence], 40)
        # Reassemble the inner bodies (strip the ``` wrappers each piece adds).
        inner = "".join(
            piece[3:].split("\n", 1)[1].rsplit("\n```", 1)[0]
            for piece in result
        )
        # Every non-whitespace character of the body is delivered, in order.
        assert inner.replace("\n", "") == body.replace("\n", "")

    def test_matches_the_reported_pure_fence_failure(self):
        """A ~9.8k pure fence is delivered as multiple capped chunks."""
        body = "\n".join("x" * 60 for _ in range(160))
        fence = "```\n" + body + "\n```"
        assert len(fence) > 4096
        result = self._cap([fence], 4096)
        assert len(result) >= 2
        for piece in result:
            assert len(piece) <= 4096

    def test_over_cap_fence_around_other_fences_keeps_its_lines(self):
        """A longer fence is repeated as is; the fences inside it are code."""
        body = "\n".join(f"```sh\n# Step {i}.\nrun {i}\n```" for i in range(10))
        result = self._cap([f"````markdown\n{body}\n````"], 80)
        for piece in result:
            assert len(piece) <= 80
            assert piece.startswith("````markdown\n") and piece.endswith("\n````")
        assert "\n".join(p[len("````markdown\n"):-len("\n````")] for p in result) == body

    def test_blank_line_between_full_pieces_is_kept(self):
        """A blank line is not dropped when both lines around it fill a piece."""
        result = self._cap(["```\n" + "a" * 12 + "\n\n" + "b" * 12 + "\n```"], 20)
        assert all(len(piece) <= 20 for piece in result)
        assert "".join(p[len("```\n"):-len("\n```")] for p in result) == "a" * 12 + "\n" + "b" * 12

    def test_spaces_inside_a_code_line_are_kept(self):
        """A piece can be all spaces when they come from the middle of a line."""
        line = "a" * 12 + " " * 12 + "b" * 12
        result = self._cap([f"```\n{line}\n```"], 20)
        assert "".join(p[len("```\n"):-len("\n```")] for p in result) == line

    @pytest.mark.parametrize("line", ["x" * 12 + "  y", "x" * 30 + "  y" * 9])
    def test_list_indentation_is_not_cut_from_the_middle_of_a_line(self, line):
        """Only the start of a code line has the indentation of the list."""
        first, *rest = self._cap([f"- ```text\n  {line}\n  next()\n  ```"], 30)
        assert first.startswith("- ```text\n  x") and first.endswith("\n  ```")
        shown = first[len("- ```text\n  "):-len("\n  ```")]
        shown += "".join(p[len("```text\n"):-len("\n```")] for p in rest)
        assert shown.replace("\n", "") == line + "next()"
        assert all(len(piece) <= 30 for piece in [first, *rest])

    def test_leading_blank_lines_over_the_cap_keep_the_code_in_the_list(self):
        """The first piece that is sent has the marker, so its code is indented."""
        first, *_ = self._cap(["- ```\n" + "\n" * 40 + "  a = 1\n  b = 2\n  ```"], 24)
        assert first.startswith("- ```\n") and "\n  a = 1" in first

    def test_empty_fence_over_the_cap_returns_an_empty_fence(self):
        """Callers use the first chunk, so there is always one."""
        assert self._cap(["```\n" + "`" * 200], 100) == ["```\n\n```"]

    def test_fence_with_room_for_one_character_stays_balanced(self):
        """The pieces are fences as long as every character fits."""
        assert self._cap(["```\nab\n```"], 9) == ["```\na\n```", "```\nb\n```"]

    def test_character_wider_than_the_room_left_stays_under_the_cap(self):
        """An emoji takes two UTF-16 units, so it does not fit in a fence with room for one."""
        from praisonai_bot.bots._chunk import _calculate_length, enforce_hard_cap

        result = enforce_hard_cap(["```\n\U0001f600\U0001f600\n```"], 9, "utf16")
        assert all(_calculate_length(piece, "utf16") <= 9 for piece in result)
        assert "".join(result).count("\U0001f600") == 2

    @pytest.mark.parametrize("unit", ["codepoints", "utf16"])
    def test_split_lines_fill_each_piece(self, unit):
        """The running length counts the newlines, so a piece is full but never over."""
        from praisonai_bot.bots._chunk import _calculate_length, _split_lines

        lines = ["\U0001f600" * (i % 7) + "x" for i in range(200)]
        pieces = _split_lines("\n".join(lines), 40, unit)

        assert "\n".join(pieces) == "\n".join(lines)
        for piece, following in zip(pieces, pieces[1:]):
            assert _calculate_length(piece, unit) <= 40
            next_line = following.split("\n", 1)[0]
            assert _calculate_length(f"{piece}\n{next_line}", unit) > 40

    @pytest.mark.parametrize("opening", ["```", "- ```"])
    def test_over_cap_blank_block_still_gives_one_piece(self, opening):
        """Callers send or edit the first piece, so there is always one."""
        result = self._cap([f"{opening}\n" + "\n" * 100 + "```"], 20)
        assert len(result) == 1
        assert result[0].startswith(f"{opening}\n") and len(result[0]) <= 20

    def test_long_code_block_is_split_in_one_pass(self, monkeypatch):
        """Each line is measured a fixed number of times, however long the block."""
        from praisonai_bot.bots import _chunk

        measured = 0
        real = _chunk._calculate_length

        def counting(text, unit="codepoints"):
            nonlocal measured
            measured += len(text)
            return real(text, unit)

        monkeypatch.setattr(_chunk, "_calculate_length", counting)
        text = "```\n" + "x\n" * 5000 + "```"
        assert len(self._cap([text], 9000)) == 2
        assert measured < 5 * len(text)

    def test_over_cap_line_starting_with_backticks_is_not_lost(self):
        """Backticks with the whole text on the same line are split as text."""
        text = "```" + "x = 1; " * 60 + "```"
        result = self._cap([text], 100)
        assert "".join(result) == text

    def test_mixed_fence_and_prose_not_corrupted(self):
        """A closed fence followed by prose must NOT be re-wrapped as code.

        Greptile P1: ``_is_fence_block`` matched anything starting with ``` so a
        chunk of "closed fence + trailing prose" was wrapped in a fresh fence,
        rendering the prose as code. The chunk must instead be hard-split as
        plain text (Issue #4319).
        """
        prose = "This is prose that must stay prose. " * 10
        chunk = "```python\nprint('hi')\n```\n\n" + prose
        assert len(chunk) > 100
        result = self._cap([chunk], 100)
        combined = "\n".join(result)
        # The original prose survives verbatim somewhere in the output.
        assert "This is prose that must stay prose." in combined
        # No fabricated language-tagged fence wraps the prose.
        assert combined.count("```python") <= 1
        for piece in result:
            assert len(piece) <= 100

    def test_multiple_fences_in_one_chunk_not_rewrapped(self):
        """Two fences in one over-cap chunk are hard-split, not merged as code."""
        chunk = (
            "```\n" + ("a" * 60) + "\n```\n\n"
            "prose between fences\n\n"
            "```\n" + ("b" * 60) + "\n```"
        )
        result = self._cap([chunk], 50)
        combined = "\n".join(result)
        assert "prose between fences" in combined
        for piece in result:
            assert len(piece) <= 50


class TestUtf16LengthUnit:
    """Telegram measures length in UTF-16 units, not codepoints (Issue #4319)."""

    def test_emoji_chunks_respect_utf16_cap(self):
        """Emoji-heavy text is capped by UTF-16 units so Telegram won't reject it."""
        from praisonai_bot.bots._chunk import (
            chunk_message,
            enforce_hard_cap,
            _calculate_length,
        )

        # Each 😀 is 1 codepoint but 2 UTF-16 units. 200 emoji = 400 UTF-16.
        text = "😀" * 200
        max_len = 100
        chunks = chunk_message(text, max_length=max_len, length_unit="utf16")
        chunks = enforce_hard_cap(chunks, max_len, length_unit="utf16")
        for chunk in chunks:
            assert _calculate_length(chunk, "utf16") <= max_len

    def test_calculate_length_utf16_counts_surrogate_pairs(self):
        """A supplementary-plane char counts as 2 UTF-16 units, 1 codepoint."""
        from praisonai_bot.bots._chunk import _calculate_length

        assert _calculate_length("😀", "codepoints") == 1
        assert _calculate_length("😀", "utf16") == 2
