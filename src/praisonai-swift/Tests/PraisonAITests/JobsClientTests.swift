import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
import XCTest
@testable import PraisonAI

final class JobsClientTests: XCTestCase {
    private func makeClient() throws -> JobsClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [JobsStub.self]
        return try JobsClient(
            baseURL: XCTUnwrap(URL(string: "https://jobs.invalid/proxy%20v1/")),
            apiKey: "test-key",
            session: URLSession(configuration: config)
        )
    }

    func testSubmitIncludesIdempotencyAndDecodesResponseHeaders() async throws {
        var job = JobSubmitRequest(prompt: "test prompt")
        job.agentYaml = "agents: []"
        job.idempotencyKey = "body-key"
        job.config = ["nested_key": .array([.integer(42), .null])]
        let response = try await makeClient().submit(job, idempotencyKey: "header-key")

        XCTAssertEqual(response.jobId, "job-1")
        XCTAssertEqual(response.status, .queued)
        XCTAssertEqual(response.createdAt, "2026-12-14T00:00:00.123456Z")
        XCTAssertEqual(response.location, "/proxy%20v1/api/v1/runs/job-1")
        XCTAssertEqual(response.retryAfter, "2")
    }

    func testStubReadsStreamedRequestBody() throws {
        let expected = Data(repeating: 42, count: 5000)
        var request = URLRequest(url: try XCTUnwrap(URL(string: "https://jobs.invalid")))
        request.httpBodyStream = InputStream(data: expected)
        XCTAssertEqual(try JobsStub.bodyData(from: request), expected)
    }

    func testListEncodesFiltersAndPagination() async throws {
        let page = try await makeClient().list(
            status: .running, sessionId: "a+b & café", page: 2, pageSize: 5
        )
        XCTAssertEqual(page.total, 6)
        XCTAssertEqual(page.page, 2)
        XCTAssertEqual(page.pageSize, 5)
        XCTAssertEqual(page.jobs.first?.progress.currentStep, "working")
    }

    func testStatusResultAndCancel() async throws {
        let client = try makeClient()
        let info = try await client.status(jobId: "job #1")
        XCTAssertEqual(info.status, .running)
        XCTAssertEqual(info.retryAfter, 2)
        let result = try await client.result(jobId: "job-1")
        XCTAssertEqual(result.result, .object(["answer_key": .array([.bool(true), .integer(42)])]))
        XCTAssertEqual(result.durationSeconds, 0.25)
        let cancelled = try await client.cancel(jobId: "job-1")
        XCTAssertEqual(cancelled.status, .cancelled)
    }

    func testHTTPErrorPreservesStatusDetailAndRetryAfter() async throws {
        let client = try makeClient()
        do {
            _ = try await client.result(jobId: "pending")
            XCTFail("Expected 409")
        } catch let error as JobsHTTPError {
            XCTAssertEqual(error.statusCode, 409)
            XCTAssertEqual(error.detail, .string("Job is not complete"))
        }

        do {
            _ = try await client.status(jobId: "overloaded")
            XCTFail("Expected 503")
        } catch let error as JobsHTTPError {
            XCTAssertEqual(error.statusCode, 503)
            XCTAssertEqual(error.detail, .array([.object(["msg": .string("busy")])]))
            XCTAssertEqual(error.retryAfter, "5")
            XCTAssertFalse(error.body.isEmpty)
        }
    }

    func testRejectsInvalidBaseURLAndJobID() async throws {
        XCTAssertThrowsError(try JobsClient(baseURL: URL(fileURLWithPath: "/tmp/jobs")))
        let client = try makeClient()
        do {
            _ = try await client.status(jobId: "..")
            XCTFail("Expected invalid job ID")
        } catch JobsClientError.invalidJobID {}
    }
}

private final class JobsStub: URLProtocol, @unchecked Sendable {
    private static let path = "/proxy%20v1/api/v1/runs"
    private static let running = """
        {"job_id":"job-1","status":"running","created_at":"2026-12-14T00:00:00Z",
        "retry_after":2,"progress":{"percentage":50,"current_step":"working","steps_completed":1}}
        """

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}

    static func bodyData(from request: URLRequest) throws -> Data {
        if let body = request.httpBody { return body }
        guard let stream = request.httpBodyStream else { return Data() }
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 4096)
        while true {
            let count = stream.read(&buffer, maxLength: buffer.count)
            if count < 0 { throw stream.streamError ?? URLError(.cannotDecodeContentData) }
            if count == 0 { return data }
            data.append(buffer, count: count)
        }
    }

    override func startLoading() {
        guard let url = request.url,
              let components = URLComponents(url: url, resolvingAgainstBaseURL: false),
              request.value(forHTTPHeaderField: "Authorization") == "Bearer test-key",
              request.value(forHTTPHeaderField: "Accept") == "application/json"
        else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }

        let path = components.percentEncodedPath
        switch (request.httpMethod ?? "", path) {
        case ("POST", Self.path):
            let data: Data
            do {
                data = try Self.bodyData(from: request)
            } catch {
                client?.urlProtocol(self, didFailWithError: error)
                return
            }
            let body = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            XCTAssertEqual(request.value(forHTTPHeaderField: "Idempotency-Key"), "header-key")
            XCTAssertEqual(request.value(forHTTPHeaderField: "Content-Type"), "application/json")
            XCTAssertEqual(body?["idempotency_key"] as? String, "body-key")
            XCTAssertEqual(body?["agent_yaml"] as? String, "agents: []")
            XCTAssertEqual(body?["prompt"] as? String, "test prompt")
            let config = body?["config"] as? [String: [Any]]
            XCTAssertEqual(config?["nested_key"]?.first as? Int, 42)
            send(202, """
                {"job_id":"job-1","status":"queued","created_at":"2026-12-14T00:00:00.123456Z",
                "poll_url":"https://jobs.invalid/api/v1/runs/job-1","stream_url":"/job-1/stream"}
                """, headers: ["Location": Self.path + "/job-1", "Retry-After": "2"])
        case ("GET", Self.path):
            let query = components.queryItems ?? []
            XCTAssertEqual(query.first { $0.name == "page" }?.value, "2")
            XCTAssertEqual(query.first { $0.name == "page_size" }?.value, "5")
            XCTAssertEqual(query.first { $0.name == "status" }?.value, "running")
            XCTAssertEqual(query.first { $0.name == "session_id" }?.value, "a+b & café")
            XCTAssertTrue(components.percentEncodedQuery?.contains("a%2Bb") == true)
            send(200, """
                {"jobs":[\(Self.running)],"total":6,"page":2,"page_size":5}
                """)
        case ("GET", Self.path + "/job%20%231"):
            send(200, Self.running)
        case ("GET", Self.path + "/job-1/result"):
            send(200, """
                {"job_id":"job-1","status":"succeeded","created_at":"2026-12-14T00:00:00Z",
                "result":{"answer_key":[true,42]},"duration_seconds":0.25}
                """)
        case ("POST", Self.path + "/job-1/cancel"):
            send(200, Self.running.replacingOccurrences(of: "running", with: "cancelled"))
        case ("GET", Self.path + "/pending/result"):
            send(409, #"{"detail":"Job is not complete"}"#)
        case ("GET", Self.path + "/overloaded"):
            send(503, #"{"detail":[{"msg":"busy"}]}"#, headers: ["Retry-After": "5"])
        default:
            XCTFail("Unexpected request: \(request)")
            send(404, "{}")
        }
    }

    private func send(_ status: Int, _ body: String, headers: [String: String] = [:]) {
        let response = HTTPURLResponse(
            url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }
}
