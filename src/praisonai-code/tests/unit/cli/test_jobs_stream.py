from contextlib import nullcontext
import json

import pytest

from praisonai_code.cli.features.jobs import handle_run_command


@pytest.mark.parametrize(
    ("event", "payload", "message"),
    [
        ("result", {"result": "Done"}, "Job completed: succeeded"),
        ("error", {"error": "Recipe failed"}, "Recipe failed"),
        ("cancelled", {"message": "Job was cancelled"}, "Job was cancelled"),
    ],
)
def test_jobs_stream_displays_progress_and_terminal_event(monkeypatch, capsys, event, payload, message):
    import httpx

    body = (
        ": ping\r\n\r\n"
        "event: progress\r\n"
        'data: {"percentage": 80,\r\n'
        'data: "step": "Writing report"}\r\n\r\n'
        f"event: {event}\r\ndata: {json.dumps(payload)}\r\n\r\n"
    )

    def stream(method, url, **kwargs):
        request = httpx.Request(method, url)
        assert request.url.path == "/api/v1/runs/report/stream"
        return nullcontext(httpx.Response(200, request=request, text=body))

    monkeypatch.setattr(httpx, "stream", stream)
    handle_run_command(["stream", "report"])

    output = capsys.readouterr().out
    assert "Writing report" in output
    assert "80%" in output
    assert message in output
    handle_run_command(["stream", "report", "--json"])
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"percentage": 80, "step": "Writing report"},
        payload,
    ]
