using System.Net;
using System.Net.Http.Headers;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace PraisonAI.Jobs;

public sealed class JobsClient : IDisposable
{
    private readonly HttpClient http;
    private readonly bool ownsHttp;
    private readonly Uri baseUri;
    private readonly string? apiKey;
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    public JobsClient(string baseUrl, string? apiKey = null, HttpClient? httpClient = null)
    {
        baseUri = new Uri(baseUrl.TrimEnd('/') + "/", UriKind.Absolute);
        this.apiKey = apiKey;
        http = httpClient ?? new HttpClient();
        ownsHttp = httpClient is null;
    }

    public Task<JobSubmitResponse> SubmitAsync(JobSubmitRequest request, string? idempotencyKey = null, CancellationToken cancellationToken = default) =>
        SendAsync<JobSubmitResponse>(HttpMethod.Post, "api/v1/runs", request, idempotencyKey, cancellationToken);

    public Task<JobListResponse> ListAsync(string? status = null, string? sessionId = null, int page = 1, int pageSize = 20, CancellationToken cancellationToken = default)
    {
        var query = new List<string> { $"page={page}", $"page_size={pageSize}" };
        if (status is not null) query.Add("status=" + Uri.EscapeDataString(status));
        if (sessionId is not null) query.Add("session_id=" + Uri.EscapeDataString(sessionId));
        return SendAsync<JobListResponse>(HttpMethod.Get, "api/v1/runs?" + string.Join("&", query), null, null, cancellationToken);
    }

    public Task<JobStatusResponse> GetStatusAsync(string jobId, CancellationToken cancellationToken = default) => SendAsync<JobStatusResponse>(HttpMethod.Get, Path(jobId), null, null, cancellationToken);
    public Task<JobResultResponse> GetResultAsync(string jobId, CancellationToken cancellationToken = default) => SendAsync<JobResultResponse>(HttpMethod.Get, Path(jobId) + "/result", null, null, cancellationToken);
    public Task<JobStatusResponse> CancelAsync(string jobId, CancellationToken cancellationToken = default) => SendAsync<JobStatusResponse>(HttpMethod.Post, Path(jobId) + "/cancel", null, null, cancellationToken);
    private static string Path(string jobId) => "api/v1/runs/" + Uri.EscapeDataString(jobId);

    private async Task<T> SendAsync<T>(HttpMethod method, string path, object? body, string? idempotencyKey, CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(method, new Uri(baseUri, path));
        if (apiKey is not null) request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);
        if (idempotencyKey is not null) request.Headers.Add("Idempotency-Key", idempotencyKey);
        if (body is not null) request.Content = JsonContent.Create(body, options: JsonOptions);
        using var response = await http.SendAsync(request, cancellationToken).ConfigureAwait(false);
        if (!response.IsSuccessStatusCode)
            throw new JobsApiException(response.StatusCode, await response.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false), response.Headers.RetryAfter?.ToString());
        return (await response.Content.ReadFromJsonAsync<T>(JsonOptions, cancellationToken).ConfigureAwait(false))
            ?? throw new JsonException("The Jobs API returned a null response.");
    }

    public void Dispose() { if (ownsHttp) http.Dispose(); }
}

public sealed class JobsApiException(HttpStatusCode statusCode, string responseBody, string? retryAfter) : Exception($"Jobs API returned HTTP {(int)statusCode}: {responseBody}")
{
    public HttpStatusCode StatusCode { get; } = statusCode;
    public string ResponseBody { get; } = responseBody;
    public string? RetryAfter { get; } = retryAfter;
}

public sealed class JobSubmitRequest
{
    public required string Prompt { get; init; }
    public string? AgentFile { get; init; }
    public string? AgentYaml { get; init; }
    public string? RecipeName { get; init; }
    public Dictionary<string, object?>? RecipeConfig { get; init; }
    public string? Framework { get; init; }
    public Dictionary<string, object?>? Config { get; init; }
    public string? WebhookUrl { get; init; }
    public int? Timeout { get; init; }
    public string? SessionId { get; init; }
    public string? IdempotencyKey { get; init; }
    public string? IdempotencyScope { get; init; }
}

public sealed class JobSubmitResponse
{
    public string JobId { get; init; } = null!;
    public string Status { get; init; } = null!;
    public DateTimeOffset CreatedAt { get; init; }
    public string PollUrl { get; init; } = null!;
    public string StreamUrl { get; init; } = null!;
}
public sealed class JobProgress
{
    public double Percentage { get; init; }
    public string? CurrentStep { get; init; }
    public int StepsCompleted { get; init; }
    public int? StepsTotal { get; init; }
}
public sealed class JobStatusResponse
{
    public string JobId { get; init; } = null!;
    public string Status { get; init; } = null!;
    public JobProgress Progress { get; init; } = null!;
    public DateTimeOffset CreatedAt { get; init; }
    public DateTimeOffset? StartedAt { get; init; }
    public DateTimeOffset? CompletedAt { get; init; }
    public string? AgentId { get; init; }
    public string? RunId { get; init; }
    public string? SessionId { get; init; }
    public string? Error { get; init; }
    public int? RetryAfter { get; init; }
}
public sealed class JobResultResponse
{
    public string JobId { get; init; } = null!;
    public string Status { get; init; } = null!;
    public JsonElement? Result { get; init; }
    public string? ResultUrl { get; init; }
    public Dictionary<string, JsonElement>? Metrics { get; init; }
    public DateTimeOffset CreatedAt { get; init; }
    public DateTimeOffset? StartedAt { get; init; }
    public DateTimeOffset? CompletedAt { get; init; }
    public double? DurationSeconds { get; init; }
    public string? Error { get; init; }
}
public sealed class JobListResponse
{
    public List<JobStatusResponse> Jobs { get; init; } = null!;
    public int Total { get; init; }
    public int Page { get; init; }
    public int PageSize { get; init; }
}
