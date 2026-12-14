import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

public struct JobsHTTPError: Error, Sendable {
    public let statusCode: Int
    public let detail: JSONValue?
    public let body: Data
    public let retryAfter: String?
}

public enum JobsClientError: Error, Sendable {
    case invalidBaseURL
    case invalidJobID
    case invalidResponse
}

public struct JobsClient: Sendable {
    private let endpoint: URLComponents
    private let apiKey: String?
    private let session: URLSession

    public init(baseURL: URL, apiKey: String? = nil, session: URLSession = .shared) throws {
        guard var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: true),
              let scheme = components.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = components.host, !host.isEmpty,
              components.user == nil, components.password == nil,
              components.query == nil, components.fragment == nil
        else {
            throw JobsClientError.invalidBaseURL
        }
        var prefix = components.percentEncodedPath
        while prefix.hasSuffix("/") { prefix.removeLast() }
        components.percentEncodedPath = prefix + "/api/v1/runs"
        self.endpoint = components
        self.apiKey = apiKey
        self.session = session
    }

    public func submit(
        _ job: JobSubmitRequest, idempotencyKey: String? = nil
    ) async throws -> JobSubmission {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        var request = try makeRequest("POST")
        request.httpBody = try encoder.encode(job)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(idempotencyKey, forHTTPHeaderField: "Idempotency-Key")
        let (data, response) = try await send(request)
        var submission = try decode(JobSubmission.self, from: data)
        submission.location = response.value(forHTTPHeaderField: "Location")
        submission.retryAfter = response.value(forHTTPHeaderField: "Retry-After")
        return submission
    }

    public func list(
        status: JobStatus? = nil, sessionId: String? = nil, page: Int = 1, pageSize: Int = 20
    ) async throws -> JobPage {
        var query = [
            URLQueryItem(name: "page", value: String(page)),
            URLQueryItem(name: "page_size", value: String(pageSize)),
        ]
        if let status { query.append(URLQueryItem(name: "status", value: status.rawValue)) }
        if let sessionId { query.append(URLQueryItem(name: "session_id", value: sessionId)) }
        let request = try makeRequest("GET", query: query)
        return try await response(JobPage.self, for: request)
    }

    public func status(jobId: String) async throws -> JobInfo {
        try await response(JobInfo.self, for: makeRequest("GET", jobId: jobId))
    }

    public func result(jobId: String) async throws -> JobResult {
        try await response(JobResult.self, for: makeRequest("GET", jobId: jobId, suffix: "/result"))
    }

    public func cancel(jobId: String) async throws -> JobInfo {
        try await response(JobInfo.self, for: makeRequest("POST", jobId: jobId, suffix: "/cancel"))
    }

    private func makeRequest(
        _ method: String, jobId: String? = nil, suffix: String = "", query: [URLQueryItem]? = nil
    ) throws -> URLRequest {
        var components = endpoint
        if let jobId {
            let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
            guard !jobId.isEmpty, jobId != ".", jobId != "..",
                  let segment = jobId.addingPercentEncoding(withAllowedCharacters: allowed)
            else {
                throw JobsClientError.invalidJobID
            }
            components.percentEncodedPath += "/" + segment + suffix
        }
        components.queryItems = query
        // FastAPI parses '+' as a space in query values.
        components.percentEncodedQuery = components.percentEncodedQuery?
            .replacingOccurrences(of: "+", with: "%2B")
        guard let url = components.url else { throw JobsClientError.invalidBaseURL }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        if let apiKey { request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization") }
        return request
    }

    private func response<T: Decodable>(_ type: T.Type, for request: URLRequest) async throws -> T {
        let (data, _) = try await send(request)
        return try decode(type, from: data)
    }

    private func send(_ request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw JobsClientError.invalidResponse }
        guard (200..<300).contains(http.statusCode) else {
            throw JobsHTTPError(
                statusCode: http.statusCode,
                detail: (try? JSONDecoder().decode(ErrorBody.self, from: data))?.detail,
                body: data,
                retryAfter: http.value(forHTTPHeaderField: "Retry-After")
            )
        }
        return (data, http)
    }

    private func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(type, from: data)
    }

    private struct ErrorBody: Decodable {
        let detail: JSONValue?
    }
}
