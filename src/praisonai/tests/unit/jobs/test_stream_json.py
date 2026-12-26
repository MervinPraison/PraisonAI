import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from praisonai.jobs.models import JobStatus
from praisonai.jobs.router import create_router


@pytest.mark.parametrize(
    ("status", "event", "field", "text"),
    [
        (JobStatus.SUCCEEDED, "result", "result", 'First line\nQuoted "text" in C:\\reports'),
        (JobStatus.FAILED, "error", "error", 'First line\nQuoted "text" in C:\\reports'),
        (JobStatus.SUCCEEDED, "result", "result", "a" * 999 + "\\" + "tail"),
    ],
)
def test_job_stream_encodes_text_as_json(status, event, field, text):
    job = SimpleNamespace(
        status=status,
        progress_percentage=100,
        progress_step=text,
        steps_completed=1,
        steps_total=2,
        is_terminal=True,
        **{field: text},
    )
    store = SimpleNamespace(get=AsyncMock(return_value=job))
    executor = Mock()
    app = FastAPI()
    app.include_router(create_router(store, executor))

    response = TestClient(app).get("/api/v1/runs/report/stream")

    assert response.status_code == 200
    events = {}
    for frame in response.text.replace("\r\n", "\n").strip().split("\n\n"):
        lines = frame.splitlines()
        name = next(line.removeprefix("event: ") for line in lines if line.startswith("event: "))
        data = "\n".join(line.removeprefix("data: ") for line in lines if line.startswith("data: "))
        events[name] = json.loads(data)
    assert events["status"] == {"status": status.value, "job_id": "report"}
    assert events["progress"] == {
        "percentage": 100, "step": text, "steps_completed": 1, "steps_total": 2,
    }
    assert events[event] == {field: text[:1000] if event == "result" else text}
    executor.unregister_progress_callback.assert_called_once_with(
        *executor.register_progress_callback.call_args.args,
    )
