"""ContextTraceWriter must not drop events silently."""

import json
import logging

from praisonai.replay import writer as writer_mod
from praisonai.replay.writer import ContextTraceWriter


class _Event:
    def __init__(self, n):
        self.n = n

    def to_dict(self):
        return {"n": self.n}


class _BadEvent:
    def to_dict(self):
        raise RuntimeError("boom")


def test_unserialisable_event_logs_warning(tmp_path, caplog):
    w = ContextTraceWriter("s1", traces_dir=tmp_path)
    with caplog.at_level(logging.WARNING, logger="praisonai.replay.writer"):
        w.emit(_BadEvent())
    w.close()
    assert "dropping unserialisable event" in caplog.text


def test_flush_failure_warns_once_keeps_buffer_and_recovers(tmp_path, caplog, monkeypatch):
    w = ContextTraceWriter("s2", traces_dir=tmp_path, buffer_size=1)

    def failing_open(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(writer_mod, "open", failing_open, raising=False)
    with caplog.at_level(logging.WARNING, logger="praisonai.replay.writer"):
        w.emit(_Event(1))
        w.emit(_Event(2))
    assert caplog.text.count("flush to") == 1
    assert not w.path.exists()

    # Volume recovers: retained events are delivered in order.
    monkeypatch.delattr(writer_mod, "open")
    w.emit(_Event(3))
    w.close()
    lines = [json.loads(line) for line in w.path.read_text().splitlines()]
    assert [e["n"] for e in lines] == [1, 2, 3]


def test_close_with_unwritten_events_warns(tmp_path, caplog, monkeypatch):
    w = ContextTraceWriter("s3", traces_dir=tmp_path)
    w.emit(_Event(1))

    def failing_open(*args, **kwargs):
        raise OSError("read-only")

    monkeypatch.setattr(writer_mod, "open", failing_open, raising=False)
    with caplog.at_level(logging.WARNING, logger="praisonai.replay.writer"):
        w.close()
    assert "is incomplete" in caplog.text
