"""Image trainer progress lines reach a log file while training runs.

Under nohup (stdout a file, no ``python -u``) a plain print is block-buffered,
so the log stays empty for many minutes and a stall watchdog kills a healthy
run. Each progress line must be flushed when it is written."""
import io
import sys

from praisonai_train.train.image import trainer as img


def _block_buffered(monkeypatch):
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="utf-8", line_buffering=False)
    monkeypatch.setattr(sys, "stdout", out)
    return raw


def test_progress_line_is_in_the_file_as_soon_as_it_is_printed(monkeypatch):
    raw = _block_buffered(monkeypatch)
    img.log_step(10, 0.123456, logging_steps=10)
    assert b"step 10: loss 0.1235\n" in raw.getvalue()


def test_first_step_and_every_logging_steps_only(monkeypatch):
    raw = _block_buffered(monkeypatch)
    for step in range(1, 8):
        img.log_step(step, 1.0, logging_steps=3)
    lines = raw.getvalue().decode().splitlines()
    assert lines == ["step 1: loss 1.0000", "step 3: loss 1.0000", "step 6: loss 1.0000"]
