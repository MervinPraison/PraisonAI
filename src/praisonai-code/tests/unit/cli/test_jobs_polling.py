import httpx
import pytest

from praisonai_code.cli.features.jobs import JobsHandler


@pytest.mark.parametrize("missing_endpoint", ["status", "result"])
def test_submit_wait_exits_when_job_disappears(monkeypatch, missing_endpoint):
    requests = []

    def respond(request):
        requests.append(request.url.path)
        if request.method == "POST":
            return httpx.Response(202, json={"job_id": "job", "poll_url": "/api/v1/runs/job"})
        if missing_endpoint == "result" and not request.url.path.endswith("/result"):
            return httpx.Response(200, json={"status": "succeeded", "progress": {"percentage": 100}})
        return httpx.Response(404, json={"detail": "Job not found: job"})

    def fail_on_retry(_seconds):
        pytest.fail("A missing job was retried")

    monkeypatch.setattr("praisonai_code.cli.features.jobs.time.sleep", fail_on_retry)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        handler = JobsHandler()
        monkeypatch.setattr(handler, "_get_client", lambda: client)
        with pytest.raises(httpx.HTTPStatusError) as exc:
            handler.submit("Write a report", wait=True, output_json=True)

    assert exc.value.response.status_code == 404
    expected = ["/api/v1/runs", "/api/v1/runs/job"]
    if missing_endpoint == "result":
        expected.append("/api/v1/runs/job/result")
    assert requests == expected
