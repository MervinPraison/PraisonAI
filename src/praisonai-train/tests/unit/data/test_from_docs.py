"""``from-docs``: documents -> Q&A / SFT rows, the model call stubbed."""
import json

import pytest
from typer.testing import CliRunner

from praisonai_train.data import from_docs as fd

TEXT = (
    "The Zephyr pump moves water at 40 litres per minute. It is powered by a "
    "12 volt battery.\n\n"
    "To prime the Zephyr pump, fill the intake hose with water and open the "
    "relief valve before starting the motor.\n\n"
    "The relief valve must be closed again once water flows steadily."
)


def _chat_returning(pairs):
    seen = []

    def chat(messages):
        seen.append(messages)
        return json.dumps({"pairs": pairs})
    chat.seen = seen
    return chat


def _write(tmp_path, name="pump.md", text=TEXT):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


class TestReading:
    def test_text_and_markdown_read(self, tmp_path):
        assert "Zephyr" in fd.read_document(_write(tmp_path))

    def test_html_tags_removed(self, tmp_path):
        p = _write(tmp_path, "a.html", "<html><script>x=1</script><p>Hello <b>world</b></p></html>")
        out = fd.read_document(p)
        assert "Hello world" in out and "<b>" not in out and "x=1" not in out

    def test_unknown_extension_refused_with_supported_list(self, tmp_path):
        with pytest.raises(ValueError, match=r"\.xyz.*\.md"):
            fd.read_document(_write(tmp_path, "a.xyz"))

    def test_empty_document_refused(self, tmp_path):
        with pytest.raises(ValueError, match="no text"):
            fd.read_document(_write(tmp_path, "e.txt", "  \n"))

    def test_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            fd.read_document(str(tmp_path / "nope.txt"))

    def test_pdf_without_reader_names_the_install(self, tmp_path, monkeypatch):
        import sys
        monkeypatch.setitem(sys.modules, "pypdf", None)
        p = tmp_path / "a.pdf"
        p.write_bytes(b"%PDF-1.4")
        with pytest.raises(RuntimeError, match="pip install pypdf"):
            fd.read_document(str(p))


class TestChunks:
    def test_chunks_respect_size_and_keep_every_word(self):
        text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
        chunks = fd.chunk_text(text, size=500, overlap=0)
        assert len(chunks) > 1 and all(len(c) <= 500 for c in chunks)
        assert "".join(chunks).replace("\n", "").replace(" ", "") == text.replace("\n", "").replace(" ", "")

    def test_small_text_is_one_chunk(self):
        assert fd.chunk_text(TEXT, size=4000, overlap=100) == [TEXT.strip()]

    def test_overlap_repeats_the_tail(self):
        text = " ".join(f"w{i}" for i in range(400))
        chunks = fd.chunk_text(text, size=300, overlap=60)
        assert set(chunks[0].split()[-3:]) <= set(chunks[1].split()[:20])
        assert all(w.startswith("w") and w[1:].isdigit() for c in chunks for w in c.split())

    def test_bad_size(self):
        with pytest.raises(ValueError, match="overlap"):
            fd.chunk_text("x", size=100, overlap=100)


class TestParsing:
    def test_pairs_from_object_list_or_fenced(self):
        raw = '```json\n{"pairs": [{"question": "Q?", "answer": "A."}]}\n```'
        assert fd.parse_pairs(raw) == [("Q?", "A.")]
        assert fd.parse_pairs('[{"question":"Q","answer":"A"}]') == [("Q", "A")]

    def test_rows_missing_a_field_dropped(self):
        assert fd.parse_pairs('{"pairs":[{"question":"Q"},{"answer":"A"}]}') == []

    def test_garbage_gives_nothing(self):
        assert fd.parse_pairs("sorry, I cannot") == []


class TestBuild:
    PAIRS = [{"question": "How fast does the Zephyr pump move water?",
              "answer": "It moves water at 40 litres per minute."},
             {"question": "What powers it?", "answer": "A 12 volt battery."}]

    def test_qa_rows_load_as_alpaca(self, tmp_path):
        rows, stats = fd.build_rows([_write(tmp_path)], fmt="qa", chat=_chat_returning(self.PAIRS))
        assert rows[0] == {"instruction": self.PAIRS[0]["question"], "input": "",
                           "output": self.PAIRS[0]["answer"]}
        assert stats["rows"] == 2 and stats["chunks"] == 1

    def test_sft_rows_are_messages_with_optional_system(self, tmp_path):
        rows, _ = fd.build_rows([_write(tmp_path)], fmt="sft", system="You answer pump questions.",
                                chat=_chat_returning(self.PAIRS))
        assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
        assert rows[0]["messages"][2]["content"] == self.PAIRS[0]["answer"]
        rows, _ = fd.build_rows([_write(tmp_path)], fmt="sft", chat=_chat_returning(self.PAIRS))
        assert [m["role"] for m in rows[0]["messages"]] == ["user", "assistant"]

    def test_unknown_format(self, tmp_path):
        with pytest.raises(ValueError, match="qa.*sft"):
            fd.build_rows([_write(tmp_path)], fmt="chatml", chat=_chat_returning([]))

    def test_duplicate_questions_across_chunks_dropped(self, tmp_path):
        big = "\n\n".join(TEXT for _ in range(8))
        rows, stats = fd.build_rows([_write(tmp_path, text=big)], fmt="qa", chunk_size=400,
                                    overlap=0, chat=_chat_returning(self.PAIRS))
        assert stats["chunks"] > 1 and len(rows) == 2 and stats["duplicates"] > 0

    def test_answer_not_in_the_document_is_dropped(self, tmp_path):
        made_up = [{"question": "Who invented it?", "answer": "Napoleon invented sparkling submarines in Paris."},
                   self.PAIRS[1]]
        rows, stats = fd.build_rows([_write(tmp_path)], fmt="qa", chat=_chat_returning(made_up))
        assert [r["instruction"] for r in rows] == ["What powers it?"]
        assert stats["ungrounded"] == 1

    def test_ask_for_n_pairs_and_show_the_chunk(self, tmp_path):
        chat = _chat_returning(self.PAIRS)
        fd.build_rows([_write(tmp_path)], fmt="qa", pairs_per_chunk=5, chat=chat)
        prompt = " ".join(m["content"] for m in chat.seen[0])
        assert "5" in prompt and "Zephyr" in prompt and "full sentences" in prompt

    def test_max_rows_caps_and_stops_calling(self, tmp_path):
        big = "\n\n".join(TEXT for _ in range(8))
        chat = _chat_returning(self.PAIRS)
        rows, _ = fd.build_rows([_write(tmp_path, text=big)], fmt="qa", chunk_size=400, overlap=0,
                                max_rows=1, chat=chat)
        assert len(rows) == 1 and len(chat.seen) == 1

    def test_model_failure_on_one_chunk_is_counted_not_fatal(self, tmp_path):
        big = "\n\n".join(TEXT for _ in range(4))
        calls = {"n": 0}

        def chat(messages):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("connection refused")
            return json.dumps({"pairs": [{"question": f"Q{calls['n']}?", "answer": "Zephyr pump water."}]})
        rows, stats = fd.build_rows([_write(tmp_path, text=big)], fmt="qa", chunk_size=400,
                                    overlap=0, chat=chat)
        assert rows and stats["failed_chunks"] == 1

    def test_every_chunk_failing_raises_so_the_cause_is_seen(self, tmp_path):
        def chat(messages):
            raise OSError("connection refused")
        with pytest.raises(RuntimeError, match="connection refused"):
            fd.build_rows([_write(tmp_path)], fmt="qa", chat=chat)


def test_default_chat_posts_to_the_openai_compatible_endpoint(monkeypatch):
    sent = {}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()

    def urlopen(req, timeout=None):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        sent["auth"] = req.get_header("Authorization")
        return Resp()

    monkeypatch.setattr(fd.urllib.request, "urlopen", urlopen)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chat = fd.make_chat(model="llama3.2")
    assert chat([{"role": "user", "content": "hi"}]) == "{}"
    assert sent["url"] == "http://localhost:11434/v1/chat/completions"
    assert sent["body"]["model"] == "llama3.2"
    assert sent["auth"].startswith("Bearer ")


class TestCli:
    def _run(self, tmp_path, monkeypatch, *extra, pairs=None):
        from praisonai_train.cli.app import app
        pairs = TestBuild.PAIRS if pairs is None else pairs
        monkeypatch.setattr(fd, "make_chat", lambda **kw: _chat_returning(pairs))
        out = tmp_path / "out.jsonl"
        res = CliRunner().invoke(app, ["from-docs", _write(tmp_path), "--out", str(out), *extra])
        return res, out

    def test_writes_jsonl_and_provenance(self, tmp_path, monkeypatch):
        res, out = self._run(tmp_path, monkeypatch, "--format", "qa")
        assert res.exit_code == 0, res.output
        rows = [json.loads(l) for l in out.read_text().splitlines()]
        assert len(rows) == 2 and set(rows[0]) == {"instruction", "input", "output"}
        meta = json.loads((tmp_path / "out.jsonl.meta.json").read_text())
        assert meta["rows"] == 2 and meta["format"] == "qa"

    def test_nothing_generated_exits_nonzero_and_writes_nothing(self, tmp_path, monkeypatch):
        res, out = self._run(tmp_path, monkeypatch, pairs=[])
        assert res.exit_code == 1 and not out.exists()
