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

`baseUrl` may include a deployment path prefix. For deduplication, supply a stable idempotency key. The submit route currently ignores `IdempotencyScope` and looks up the key alone, so different sessions using the same key can receive the same job. To isolate sessions, qualify the key with the session identifier, for example `session-1:report-123` and `session-2:report-123`, using an unambiguous encoding for your identifiers. Reuse the same qualified key for retries of the same operation. Persistence depends on the server's store. The request also supports the body `IdempotencyKey`. Responses expose arbitrary result and metric values as `JsonElement`. Non-success HTTP responses throw `JobsApiException` with status, response body, and `RetryAfter`; network, JSON, and cancellation exceptions propagate. Every method accepts a `CancellationToken`. An injected `HttpClient` remains owned by the caller.

Run offline tests with `dotnet run --project Tests/Tests.csproj`.
