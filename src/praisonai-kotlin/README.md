# PraisonAI Jobs SDK for Kotlin and Java

A blocking HTTP client for the PraisonAI Jobs server. The SDK targets JVM 17.

```kotlin
import ai.praison.jobs.JobSubmitRequest
import ai.praison.jobs.JobsClient
import java.util.UUID

val jobs = JobsClient(
    baseUrl = "http://127.0.0.1:8005",
    apiKey = System.getenv("PRAISONAI_JOBS_API_KEY"),
)
val key = UUID.randomUUID().toString()
val submission = jobs.submit(JobSubmitRequest(prompt = "Summarize the report"), idempotencyKey = key)
val current = jobs.status(submission.jobId)
val recent = jobs.list(status = "running", page = 1, pageSize = 20)

// Once the job reaches a terminal state:
val outcome = jobs.result(submission.jobId)
// To request cancellation of an active job, use jobs.cancel(submission.jobId).
```

Supply the Jobs server origin and any reverse proxy prefix, such as
`https://example.com/praison`. The client appends `/api/v1/runs` and uses
the configured URL for all requests. The optional API key is sent as
an `Authorization: Bearer` header.

Use a unique idempotency key for each logical submission, including submissions
in different sessions. The server deduplicates by key across sessions. For a
retry of the same logical submission, reuse the original key. The server gives
the header priority over `JobSubmitRequest.idempotencyKey`.
`JobSubmission` exposes the server's URLs and the optional `Location` and
`Retry-After` headers. The `timeout` on `JobSubmitRequest` controls server
execution in seconds. The client's separate HTTP `requestTimeout` covers the
exchange through the end of the response body. On timeout, the client cancels
the exchange and throws `HttpTimeoutException`.

HTTP failures throw `JobsHttpException` with `statusCode`, `responseBody`,
optional JSON `detail` and optional `retryAfter`. The server returns HTTP
409 for a pending result or a cancellation request on an already terminal
job. Malformed success responses throw `JobsResponseException`. Network
and interruption failures propagate from the JDK HTTP client. Status values
and timestamps retain their wire strings, and arbitrary result values use
`JsonElement`. The SDK leaves retry and polling schedules to the caller.
Streaming and job deletion are outside this package's API.

## Java 17

```java
import ai.praison.jobs.JobSubmitRequest;
import ai.praison.jobs.JobsClient;
import java.util.UUID;

var jobs = new JobsClient("http://127.0.0.1:8005", System.getenv("PRAISONAI_JOBS_API_KEY"));
var request = JobSubmitRequest.builder("Summarize the report")
    .sessionId("report-review")
    .timeout(60)
    .build();
var submission = jobs.submit(request, UUID.randomUUID().toString());
var current = jobs.status(submission.getJobId());
var recent = jobs.list("running", 1, 20);

// Once the job reaches a terminal state:
var outcome = jobs.result(submission.getJobId());
// To request cancellation of an active job, use jobs.cancel(submission.getJobId()).
```

Use `new JobsClient(baseUrl)` for a server without authentication and
`jobs.submit(request)` when you do not need an idempotency header.
`jobs.list()` fetches the first page, and `jobs.listBySession(sessionId)`
filters that page by session. Java callers handle or declare
`IOException` and `InterruptedException`. `JobsHttpException` and
`JobsResponseException` extend `IOException`.

## Build and test

From this directory, run `mvn test` with JDK 17 or later. The tests use a
loopback servers from both Kotlin and Java and need no PraisonAI process,
credentials, or model provider.
Once Maven has cached the dependencies and test plugins, run `mvn -o test`
to exercise the suite offline.

Run `mvn install` to use the SDK from another local Maven project:

```xml
<dependency>
    <groupId>ai.praison</groupId>
    <artifactId>praisonai-kotlin</artifactId>
    <version>0.1.0-SNAPSHOT</version>
</dependency>
```
