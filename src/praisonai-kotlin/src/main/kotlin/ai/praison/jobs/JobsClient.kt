package ai.praison.jobs

import java.io.IOException
import java.net.URI
import java.net.URLEncoder
import java.net.http.HttpClient
import java.net.http.HttpRequest
import java.net.http.HttpResponse
import java.net.http.HttpTimeoutException
import java.nio.charset.StandardCharsets.UTF_8
import java.time.Duration
import java.util.concurrent.ExecutionException
import java.util.concurrent.TimeUnit.NANOSECONDS
import java.util.concurrent.TimeoutException
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonObject

class JobsHttpException(
    val statusCode: Int,
    val responseBody: String,
    val detail: JsonElement?,
    val retryAfter: String?,
) : IOException("Jobs API returned HTTP $statusCode")

class JobsResponseException(
    val statusCode: Int,
    cause: SerializationException,
) : IOException("Invalid Jobs API response (HTTP $statusCode)", cause)

/** Blocking client for the PraisonAI Jobs API. */
class JobsClient @JvmOverloads constructor(
    baseUrl: String,
    private val apiKey: String? = null,
    private val requestTimeout: Duration = Duration.ofSeconds(30),
) {
    private val runsUrl: String
    private val json = Json { ignoreUnknownKeys = true }
    private val http = HttpClient.newBuilder()
        .connectTimeout(requestTimeout)
        .followRedirects(HttpClient.Redirect.NEVER)
        .build()

    init {
        val base = URI.create(baseUrl)
        require(
            base.scheme?.lowercase() in setOf("http", "https") && base.host != null &&
                base.rawUserInfo == null && base.rawQuery == null && base.rawFragment == null
        ) { "baseUrl must be an HTTP(S) URL with an optional path prefix" }
        runsUrl = base.toASCIIString().trimEnd('/') + "/api/v1/runs"
    }

    @JvmOverloads
    @Throws(IOException::class, InterruptedException::class)
    fun submit(request: JobSubmitRequest, idempotencyKey: String? = null): JobSubmission {
        val response = send(runsUrl, "POST", json.encodeToString(request), idempotencyKey)
        return decode<JobSubmission>(response).apply {
            location = response.headers().firstValue("Location").orElse(null)
            retryAfter = response.headers().firstValue("Retry-After").orElse(null)
        }
    }

    @JvmOverloads
    @Throws(IOException::class, InterruptedException::class)
    fun list(
        status: String? = null,
        sessionId: String? = null,
        page: Int = 1,
        pageSize: Int = 20,
    ): JobPage {
        val query = buildList {
            add("page=$page")
            add("page_size=$pageSize")
            status?.let { add("status=${encode(it)}") }
            sessionId?.let { add("session_id=${encode(it)}") }
        }.joinToString("&")
        return decode(send("$runsUrl?$query", "GET"))
    }

    @Throws(IOException::class, InterruptedException::class)
    fun list(page: Int, pageSize: Int): JobPage = list(status = null, page = page, pageSize = pageSize)

    @Throws(IOException::class, InterruptedException::class)
    fun list(status: String, page: Int, pageSize: Int): JobPage =
        list(status, sessionId = null, page, pageSize)

    @JvmOverloads
    @Throws(IOException::class, InterruptedException::class)
    fun listBySession(sessionId: String, page: Int = 1, pageSize: Int = 20): JobPage =
        list(sessionId = sessionId, page = page, pageSize = pageSize)

    @Throws(IOException::class, InterruptedException::class)
    fun status(jobId: String): JobStatusResponse = decode(send(jobUrl(jobId), "GET"))

    @Throws(IOException::class, InterruptedException::class)
    fun result(jobId: String): JobResult = decode(send("${jobUrl(jobId)}/result", "GET"))

    @Throws(IOException::class, InterruptedException::class)
    fun cancel(jobId: String): JobStatusResponse = decode(send("${jobUrl(jobId)}/cancel", "POST"))

    private fun jobUrl(jobId: String): String {
        require(jobId.isNotEmpty() && jobId != "." && jobId != "..") { "Invalid job ID" }
        return "$runsUrl/${encode(jobId)}"
    }

    private fun send(
        url: String,
        method: String,
        body: String? = null,
        idempotencyKey: String? = null,
    ): HttpResponse<String> {
        val request = HttpRequest.newBuilder(URI.create(url))
            .timeout(requestTimeout)
            .header("Accept", "application/json")
        apiKey?.let { request.header("Authorization", "Bearer $it") }
        idempotencyKey?.let { request.header("Idempotency-Key", it) }
        val publisher = if (body != null) {
            request.header("Content-Type", "application/json")
            HttpRequest.BodyPublishers.ofString(body, UTF_8)
        } else {
            HttpRequest.BodyPublishers.noBody()
        }
        val exchange = http.sendAsync(
            request.method(method, publisher).build(),
            HttpResponse.BodyHandlers.ofString(UTF_8),
        )
        val response = try {
            exchange.get(NANOSECONDS.convert(requestTimeout), NANOSECONDS)
        } catch (failure: TimeoutException) {
            exchange.cancel(true)
            throw HttpTimeoutException("Jobs API response timed out").apply { initCause(failure) }
        } catch (failure: InterruptedException) {
            exchange.cancel(true)
            throw failure
        } catch (failure: ExecutionException) {
            when (val cause = failure.cause) {
                is IOException -> throw cause
                is RuntimeException -> throw cause
                is Error -> throw cause
                else -> throw IOException("Jobs API request failed", cause)
            }
        }
        if (response.statusCode() !in 200..299) {
            val detail = try {
                (json.parseToJsonElement(response.body()) as? JsonObject)?.get("detail")
            } catch (_: SerializationException) {
                null
            }
            throw JobsHttpException(
                response.statusCode(),
                response.body(),
                detail,
                response.headers().firstValue("Retry-After").orElse(null),
            )
        }
        return response
    }

    private inline fun <reified T> decode(response: HttpResponse<String>): T =
        try {
            json.decodeFromString<T>(response.body())
        } catch (cause: SerializationException) {
            throw JobsResponseException(response.statusCode(), cause)
        }

    private fun encode(value: String): String = URLEncoder.encode(value, UTF_8).replace("+", "%20")
}
