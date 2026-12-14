package ai.praison.jobs

import com.sun.net.httpserver.HttpServer
import java.net.InetSocketAddress
import java.net.http.HttpTimeoutException
import java.nio.charset.StandardCharsets.UTF_8
import java.time.Duration
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.add
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class JobsClientTest {
    private data class Request(
        val method: String,
        val path: String,
        val query: String?,
        val authorization: String?,
        val idempotencyKey: String?,
        val contentType: String?,
        val body: String,
    )

    private val requests = LinkedBlockingQueue<Request>()
    private val responses = LinkedBlockingQueue<Triple<Int, String, Map<String, String>>>()
    private val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0).apply {
        createContext("/") { exchange ->
            exchange.use {
                requests.add(
                    Request(
                        it.requestMethod, it.requestURI.rawPath, it.requestURI.rawQuery,
                        it.requestHeaders.getFirst("Authorization"),
                        it.requestHeaders.getFirst("Idempotency-Key"),
                        it.requestHeaders.getFirst("Content-Type"),
                        it.requestBody.readAllBytes().toString(UTF_8),
                    ),
                )
                val (code, body, headers) = checkNotNull(responses.poll())
                for ((name, value) in headers) it.responseHeaders.set(name, value)
                val bytes = body.toByteArray(UTF_8)
                it.sendResponseHeaders(code, bytes.size.toLong())
                it.responseBody.write(bytes)
            }
        }
        start()
    }

    private val baseUrl = "http://127.0.0.1:${server.address.port}/proxy%20prefix/"
    private val client = JobsClient(baseUrl, "key")
    private val path = "/proxy%20prefix/api/v1/runs"
    private val statusBody = """{"job_id":"run_123","status":"running","created_at":"2026-12-14T00:00:00Z","progress":{"percentage":12.5,"current_step":"search"},"session_id":null,"extra":true}"""
    private val submissionBody = """{"job_id":"run_123","status":"queued","created_at":"2026-12-14T00:00:00Z","poll_url":"https://internal.invalid/run_123","stream_url":"https://internal.invalid/run_123/stream"}"""

    @AfterEach
    fun stop() = server.stop(0)

    @Test
    fun `submit serializes options and forwards idempotency header`() {
        respond(202, submissionBody, mapOf("Location" to "$path/run_123", "Retry-After" to "2"))
        val response = client.submit(
            JobSubmitRequest(
                prompt = "引号 \"job\"\n",
                sessionId = "session",
                idempotencyKey = "body-key",
                config = buildJsonObject { put("enabled", true) },
            ),
            idempotencyKey = "header-key",
        )
        assertEquals("run_123", response.jobId)
        assertEquals("$path/run_123", response.location)
        assertEquals("2", response.retryAfter)
        val request = recorded()
        assertEquals("POST", request.method)
        assertEquals(path, request.path)
        assertEquals("Bearer key", request.authorization)
        assertEquals("header-key", request.idempotencyKey)
        assertEquals("application/json", request.contentType)
        assertEquals(
            Json.parseToJsonElement("""{"prompt":"引号 \"job\"\n","session_id":"session","idempotency_key":"body-key","config":{"enabled":true}}"""),
            Json.parseToJsonElement(request.body),
        )

        respond(202, submissionBody)
        client.submit(JobSubmitRequest("again", idempotencyKey = "body-only"))
        assertNull(recorded().idempotencyKey)
    }

    @Test
    fun `list encodes filters and decodes a page`() {
        respond(200, """{"jobs":[$statusBody],"total":42,"page":2,"page_size":5}""")
        val page = client.list("running", "a +/&?雪", page = 2, pageSize = 5)
        assertEquals(42L, page.total)
        assertEquals(2, page.page)
        assertEquals(5, page.pageSize)
        assertEquals(12.5, page.jobs.single().progress.percentage)
        assertEquals("search", page.jobs.single().progress.currentStep)
        val request = recorded()
        assertEquals("GET", request.method)
        assertEquals(path, request.path)
        assertEquals("page=2&page_size=5&status=running&session_id=a%20%2B%2F%26%3F%E9%9B%AA", request.query)
    }

    @Test
    fun `status result and cancel use the configured base URL`() {
        respond(200, statusBody)
        assertEquals("running", client.status("a/b?%#").status)
        assertEquals("$path/a%2Fb%3F%25%23", recorded().path)

        respond(200, """{"job_id":"run_123","status":"succeeded","created_at":"2026-12-14T00:00:00Z","result":{"items":[1,"done"]},"duration_seconds":1.25}""")
        val result = client.result("run_123")
        assertEquals(buildJsonObject { putJsonArray("items") { add(1); add("done") } }, result.result)
        assertEquals(1.25, result.durationSeconds)
        assertEquals("$path/run_123/result", recorded().path)

        respond(200, statusBody.replace("running", "cancelled"))
        assertEquals("cancelled", client.cancel("run_123").status)
        val request = recorded()
        assertEquals("POST", request.method)
        assertEquals("$path/run_123/cancel", request.path)
        assertEquals("", request.body)
    }

    @Test
    fun `request timeout includes a stalled response body`() {
        val partialBodySent = CountDownLatch(1)
        val releaseBody = CountDownLatch(1)
        server.createContext("/stalled/api/v1/runs") { exchange ->
            exchange.use {
                it.sendResponseHeaders(200, 2)
                it.responseBody.write('{'.code)
                it.responseBody.flush()
                partialBodySent.countDown()
                releaseBody.await(5, TimeUnit.SECONDS)
            }
        }
        val shortTimeoutClient = JobsClient(
            "http://127.0.0.1:${server.address.port}/stalled",
            requestTimeout = Duration.ofSeconds(1),
        )

        try {
            assertThrows(HttpTimeoutException::class.java) { shortTimeoutClient.list() }
            assertTrue(partialBodySent.await(0, TimeUnit.SECONDS))
        } finally {
            releaseBody.countDown()
        }
    }

    @Test
    fun `HTTP and decode failures expose distinct exceptions`() {
        val detail = """{"detail":[{"msg":"invalid input"}]}"""
        respond(422, detail)
        val invalid = assertThrows(JobsHttpException::class.java) { client.list() }
        assertEquals(422, invalid.statusCode)
        assertEquals(detail, invalid.responseBody)
        assertEquals(Json.parseToJsonElement("""[{"msg":"invalid input"}]"""), invalid.detail)

        respond(409, """{"detail":"Job is not complete"}""")
        assertEquals(409, assertThrows(JobsHttpException::class.java) { client.result("run_123") }.statusCode)

        respond(503, "proxy unavailable", mapOf("Retry-After" to "7"))
        val overloaded = assertThrows(JobsHttpException::class.java) { client.submit(JobSubmitRequest("test")) }
        assertEquals(503, overloaded.statusCode)
        assertNull(overloaded.detail)
        assertEquals("7", overloaded.retryAfter)

        respond(200, "{}")
        assertThrows(JobsResponseException::class.java) { client.status("run_123") }
    }

    @Test
    fun `authentication is optional and redirects are surfaced`() {
        respond(401, """{"detail":"Unauthorized"}""")
        assertThrows(JobsHttpException::class.java) { JobsClient(baseUrl).list() }
        assertNull(recorded().authorization)

        respond(307, "redirect", mapOf("Location" to "/another-path"))
        assertEquals(307, assertThrows(JobsHttpException::class.java) { client.list() }.statusCode)
        assertEquals(path, recorded().path)
        assertNull(requests.poll())
    }

    private fun respond(code: Int, body: String, headers: Map<String, String> = emptyMap()) {
        responses.add(Triple(code, body, headers))
    }

    private fun recorded(): Request = checkNotNull(requests.poll(1, TimeUnit.SECONDS))
}
