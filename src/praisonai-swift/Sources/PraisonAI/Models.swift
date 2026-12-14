import Foundation

public enum JobStatus: String, Codable, Sendable {
    case queued, running, succeeded, failed, cancelled
}

public enum JSONValue: Codable, Equatable, Sendable {
    case null
    case bool(Bool)
    case integer(Int64)
    case number(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    public init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if value.decodeNil() { self = .null }
        else if let bool = try? value.decode(Bool.self) { self = .bool(bool) }
        else if let integer = try? value.decode(Int64.self) { self = .integer(integer) }
        else if let number = try? value.decode(Double.self) { self = .number(number) }
        else if let string = try? value.decode(String.self) { self = .string(string) }
        else if let array = try? value.decode([JSONValue].self) { self = .array(array) }
        else { self = .object(try value.decode([String: JSONValue].self)) }
    }

    public func encode(to encoder: Encoder) throws {
        var value = encoder.singleValueContainer()
        switch self {
        case .null: try value.encodeNil()
        case .bool(let bool): try value.encode(bool)
        case .integer(let integer): try value.encode(integer)
        case .number(let number): try value.encode(number)
        case .string(let string): try value.encode(string)
        case .array(let array): try value.encode(array)
        case .object(let object): try value.encode(object)
        }
    }
}

public struct JobSubmitRequest: Encodable, Sendable {
    public var prompt: String
    public var agentFile: String?
    public var agentYaml: String?
    public var recipeName: String?
    public var recipeConfig: [String: JSONValue]?
    public var framework: String?
    public var config: [String: JSONValue]?
    public var webhookUrl: String?
    public var timeout: Int?
    public var sessionId: String?
    public var idempotencyKey: String?

    public init(prompt: String) {
        self.prompt = prompt
    }
}

public struct JobSubmission: Decodable, Sendable {
    public let jobId: String
    public let status: JobStatus
    public let createdAt: String
    public let pollUrl: String
    public let streamUrl: String

    public internal(set) var location: String? = nil
    public internal(set) var retryAfter: String? = nil

    private enum CodingKeys: String, CodingKey {
        case jobId, status, createdAt, pollUrl, streamUrl
    }
}

public struct JobProgress: Decodable, Sendable {
    public let percentage: Double
    public let currentStep: String?
    public let stepsCompleted: Int
    public let stepsTotal: Int?
}

public struct JobInfo: Decodable, Sendable {
    public let jobId: String
    public let status: JobStatus
    public let progress: JobProgress
    public let createdAt: String
    public let startedAt: String?
    public let completedAt: String?
    public let agentId: String?
    public let runId: String?
    public let sessionId: String?
    public let error: String?
    public let retryAfter: Int?
}

public struct JobResult: Decodable, Sendable {
    public let jobId: String
    public let status: JobStatus
    public let result: JSONValue?
    public let resultUrl: String?
    public let metrics: [String: JSONValue]?
    public let createdAt: String
    public let startedAt: String?
    public let completedAt: String?
    public let durationSeconds: Double?
    public let error: String?
}

public struct JobPage: Decodable, Sendable {
    public let jobs: [JobInfo]
    public let total: Int
    public let page: Int
    public let pageSize: Int
}
