# PraisonAI Jobs for Swift

A Swift Package Manager client for the PraisonAI Jobs HTTP API. Build with Swift 5.9 or newer. The package declares macOS 12+ and iOS 15+ and also builds on Linux with FoundationNetworking.

Add this directory to your app's Package.swift as a local package and depend on its library product.

```swift
// In Package dependencies
.package(path: "../praisonai-swift")

// In your target dependencies
.product(name: "PraisonAI", package: "praisonai-swift")
```

```swift
import Foundation
import PraisonAI

func submitExample() async throws {
    let client = try JobsClient(
        baseURL: URL(string: "https://jobs.example.com/proxy")!,
        apiKey: ProcessInfo.processInfo.environment["PRAISONAI_JOBS_API_KEY"]
    )
    var request = JobSubmitRequest(prompt: "Summarize the latest run")
    request.sessionId = "example"
    request.config = ["verbose": .bool(false)]

    // Persist this key with the logical submission if you intend to retry it.
    let submission = try await client.submit(request, idempotencyKey: UUID().uuidString)
    let job = try await client.status(jobId: submission.jobId)
    let page = try await client.list(sessionId: "example", page: 1, pageSize: 20)
    print(job.status, page.total)

    switch job.status {
    case .succeeded, .failed, .cancelled:
        let result = try await client.result(jobId: job.jobId)
        print(result.result as Any)
    case .queued, .running:
        print("Poll with status(jobId:) after the server's suggested delay.")
    }
}
```

The client appends `/api/v1/runs` to the base URL and preserves deployment prefixes such as `/proxy`. The optional API key is sent as a bearer token. The submit argument sends the `Idempotency-Key` header, which the server prioritizes over `JobSubmitRequest.idempotencyKey` in the JSON body. Submission exposes the server's `Location` and `Retry-After` headers.

Call `cancel(jobId:)` to cancel a queued or running job. A premature result request or a cancellation for an already terminal job returns HTTP 409. HTTP failures throw `JobsHTTPError` with status code, structured FastAPI detail when available, raw body, and the optional `Retry-After` header. Transport and decoding errors propagate. The client performs no automatic polling or retries. Timestamps and server-provided links are returned as strings, and dynamic results and configuration use `JSONValue`.

Run `swift test` in this directory. The tests use an injected URL session and require no network or Jobs server.
