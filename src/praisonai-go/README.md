# PraisonAI Jobs SDK for Go

A Go 1.22+ standard-library client for the PraisonAI Jobs API. Run
`go test ./...` from this directory to exercise the HTTP contract against an
offline test server.

Start a local Jobs API with `python -m praisonai.jobs.server`. Pass the
server root to `NewClient`. If a proxy mounts Jobs under a path such as
`https://example.com/agents`, pass that URL and the SDK will append
`/api/v1/runs`. Supply the server's `PRAISONAI_JOBS_API_KEY` to authenticate
with a Bearer header. A nil HTTP client uses a 30-second request timeout.

```go
package main

import (
    "context"
    "fmt"
    "log"
    "os"
    "time"

    praisonai "github.com/MervinPraison/PraisonAI/src/praisonai-go"
)

func main() {
    ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
    defer cancel()

    client, err := praisonai.NewClient("http://127.0.0.1:8005", os.Getenv("PRAISONAI_JOBS_API_KEY"), nil)
    if err != nil {
        log.Fatal(err)
    }
    job, err := client.Submit(ctx, praisonai.SubmitRequest{Prompt: "Draft a release checklist"}, "release-checklist-42")
    if err != nil {
        log.Fatal(err)
    }
    status, err := client.Status(ctx, job.JobID)
    if err != nil {
        log.Fatal(err)
    }
    fmt.Println(status.JobID, status.Status)
}
```

- Reuse the same idempotency key when retrying the same submission. Pass an empty header key to use `SubmitRequest.IdempotencyKey` from the JSON body.
- Use `List(ctx, ListOptions{})` for the default page or set status, session ID, page, and page size. `SubmitResponse.RetryAfter` carries the HTTP header and `StatusResponse.RetryAfter` gives the suggested polling interval in seconds.
- Call `Result(ctx, jobID)` once status is `succeeded`, `failed`, or `cancelled`. Decode `ResultResponse.Result` with `json.Unmarshal` into your chosen output type. Call `Cancel(ctx, jobID)` to request cancellation of an active job.
- Use `errors.As` with `*praisonai.APIError` to inspect the status code, response body, and `Retry-After` header. The API returns HTTP 409 when requesting a pending result or cancelling a terminal job, and can return HTTP 503 when the submission queue is full.
