# PraisonAI Jobs SDK for .NET

This .NET 10 client uses only the standard library. Reference `PraisonAI.Jobs/PraisonAI.Jobs.csproj` from your application.

```csharp
using PraisonAI.Jobs;

using var jobs = new JobsClient("http://127.0.0.1:8005", Environment.GetEnvironmentVariable("PRAISONAI_JOBS_API_KEY"));
var submitted = await jobs.SubmitAsync(
    new JobSubmitRequest { Prompt = "Summarize the report", SessionId = "session-1" },
    idempotencyKey: "report-123");
var status = await jobs.GetStatusAsync(submitted.JobId);
var list = await jobs.ListAsync(sessionId: "session-1", page: 1, pageSize: 20);
if (status.Status is "succeeded" or "failed" or "cancelled")
    Console.WriteLine((await jobs.GetResultAsync(submitted.JobId)).Result);
// Alternatively cancel a nonterminal job:
// await jobs.CancelAsync(submitted.JobId);
```

`baseUrl` may include a deployment path prefix. Supply a stable key and an appropriate `IdempotencyScope` when deduplication is needed; the server determines scope and persistence. The request also supports the body `IdempotencyKey`. Responses expose arbitrary result and metric values as `JsonElement`. Non-success HTTP responses throw `JobsApiException` with status, response body, and `RetryAfter`; network, JSON, and cancellation exceptions propagate. Every method accepts a `CancellationToken`. An injected `HttpClient` remains owned by the caller.

Run offline tests with `dotnet run --project Tests/Tests.csproj`.
