using System.Net;
using System.Text;
using PraisonAI.Jobs;

var handler = new StubHandler();
using var http = new HttpClient(handler);
using var client = new JobsClient("https://example.test/prefix", "secret", http);
var submitted = await client.SubmitAsync(new JobSubmitRequest { Prompt = "hello", IdempotencyScope = "global", Config = new() { ["nested"] = 42 } }, "key-1");
Check(submitted.JobId == "run_1", "submit response");
var list = await client.ListAsync("running", "a b", 2, 10);
Check(list.Total == 1 && list.Jobs[0].Progress.Percentage == 50, "list response");
Check((await client.GetStatusAsync("run_1")).Status == "running", "status response");
Check((await client.GetResultAsync("run_1")).Result!.Value.GetProperty("answer").GetInt32() == 42, "result response");
Check((await client.CancelAsync("run_1")).Status == "cancelled", "cancel response");
try { await client.GetResultAsync("missing"); throw new Exception("expected API error"); }
catch (JobsApiException e) { Check(e.StatusCode == HttpStatusCode.Conflict && e.ResponseBody.Contains("not complete") && e.RetryAfter == "2", "error response"); }
using var cts = new CancellationTokenSource(); cts.Cancel();
try { await client.GetStatusAsync("run_1", cts.Token); throw new Exception("expected cancellation"); }
catch (OperationCanceledException) { }
Check(handler.Count == 6, "cancelled request did not reach transport");
Console.WriteLine("Offline Jobs SDK tests passed.");

static void Check(bool condition, string message) { if (!condition) throw new Exception(message); }

sealed class StubHandler : HttpMessageHandler
{
    public int Count { get; private set; }
    protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        Count++;
        if (request.Headers.Authorization?.ToString() != "Bearer secret") throw new Exception("authorization");
        var uri = request.RequestUri!.PathAndQuery;
        if (!uri.StartsWith("/prefix/api/v1/runs")) throw new Exception("base URL prefix");
        const string status = "{\"job_id\":\"run_1\",\"status\":\"running\",\"progress\":{\"percentage\":50},\"created_at\":\"2026-01-01T00:00:00Z\"}";
        string body;
        if (Count == 1)
        {
            if (request.Method != HttpMethod.Post || request.Headers.GetValues("Idempotency-Key").Single() != "key-1") throw new Exception("submit headers");
            var payload = await request.Content!.ReadAsStringAsync(cancellationToken);
            if (!payload.Contains("\"idempotency_scope\":\"global\"") || !payload.Contains("\"nested\":42")) throw new Exception("submit payload");
            body = "{\"job_id\":\"run_1\",\"status\":\"queued\",\"created_at\":\"2026-01-01T00:00:00Z\",\"poll_url\":\"p\",\"stream_url\":\"s\"}";
        }
        else if (Count == 2)
        {
            if (!uri.Contains("page=2&page_size=10&status=running&session_id=a%20b")) throw new Exception("list query");
            body = "{\"jobs\":[" + status + "],\"total\":1,\"page\":2,\"page_size\":10}";
        }
        else if (Count == 3) body = status;
        else if (Count == 4) body = "{\"job_id\":\"run_1\",\"status\":\"succeeded\",\"created_at\":\"2026-01-01T00:00:00Z\",\"result\":{\"answer\":42}}";
        else if (Count == 5)
        {
            if (request.Method != HttpMethod.Post || !uri.EndsWith("/cancel")) throw new Exception("cancel request");
            body = status.Replace("running", "cancelled");
        }
        else
        {
            var error = new HttpResponseMessage(HttpStatusCode.Conflict) { Content = new StringContent("{\"detail\":\"not complete\"}") };
            error.Headers.TryAddWithoutValidation("Retry-After", "2");
            return error;
        }
        return new HttpResponseMessage(HttpStatusCode.OK) { Content = new StringContent(body, Encoding.UTF8, "application/json") };
    }
}
