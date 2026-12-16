from contextlib import nullcontext
import json

import pytest

from praisonai_code.cli.features.jobs import JobsHandler, handle_run_command


@pytest.mark.parametrize("output_json", [False, True])
@pytest.mark.parametrize("temporary_failure", [False, True])
def test_submit_stream_follows_the_new_job(monkeypatch, capsys, output_json, temporary_failure):
    import httpx

    delays = []
    monkeypatch.setattr("praisonai_code.cli.features.jobs.time.sleep", delays.append)

    full_result = "Monthly report. " * 80 + "End of report."
    result_response = {"status": "succeeded", "result": full_result}
    requests = []

    def submit(request):
        requests.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "report", "poll_url": "/api/v1/runs/report"})
        assert request.url.path == "/api/v1/runs/report/result"
        if temporary_failure and len(requests) == 3:
            return httpx.Response(503)
        return httpx.Response(200, json=result_response)

    def stream(method, url, **kwargs):
        request = httpx.Request(method, url)
        requests.append((method, request.url.path))
        return nullcontext(httpx.Response(
            200, request=request,
            text=f'event: result\ndata: {json.dumps({"result": full_result[:1000]})}\n\n',
        ))

    monkeypatch.setattr(httpx, "stream", stream)
    with httpx.Client(transport=httpx.MockTransport(submit)) as client:
        monkeypatch.setattr(JobsHandler, "_get_client", lambda self: client)
        args = ["submit", "Write a report", "--stream", "--wait"]
        if output_json:
            args.append("--json")
        handle_run_command(args)

    output = capsys.readouterr().out
    if output_json:
        assert json.loads(output.splitlines()[-1]) == result_response
    else:
        assert "Job submitted: report" in output
        assert "Job completed: succeeded" in output
        assert "End of report." in output
    assert requests == [
        ("POST", "/api/v1/runs"),
        ("GET", "/api/v1/runs/report/stream"),
        ("GET", "/api/v1/runs/report/result"),
    ] + ([("GET", "/api/v1/runs/report/result")] if temporary_failure else [])
    assert delays == ([1] if temporary_failure else [])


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
        "event: progress\r\ndata: {\"percentage\": null}\r\n\r\n"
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
        {"percentage": None},
        {"percentage": 80, "step": "Writing report"},
        payload,
    ]
