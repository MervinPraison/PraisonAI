package ai.praison.jobs;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.net.InetSocketAddress;
import java.util.concurrent.ConcurrentLinkedQueue;

import static java.nio.charset.StandardCharsets.UTF_8;
import static org.junit.jupiter.api.Assertions.*;

class JobsClientJavaTest {
    private record Request(String method, String path, String query, String auth,
                           String idempotencyKey, String body) {}

    @Test
    void callsJobsFromJava() throws IOException, InterruptedException {
        String runs = "/api/v1/runs";
        String job = runs + "/run_1";
        String createdAt = "2026-12-14T00:00:00Z";
        String running = """
                {"job_id":"run_1","status":"running","created_at":"%s"}
                """.formatted(createdAt);
        var requests = new ConcurrentLinkedQueue<Request>();
        var server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext(runs, exchange -> {
            try (exchange) {
                var uri = exchange.getRequestURI();
                var headers = exchange.getRequestHeaders();
                requests.add(new Request(exchange.getRequestMethod(), uri.getPath(), uri.getRawQuery(),
                        headers.getFirst("Authorization"), headers.getFirst("Idempotency-Key"),
                        new String(exchange.getRequestBody().readAllBytes(), UTF_8)));

                int code = 200;
                String response;
                if (uri.getPath().equals(runs) && exchange.getRequestMethod().equals("POST")) {
                    code = 202;
                    response = """
                            {"job_id":"run_1","status":"queued","created_at":"%s",
                             "poll_url":"/api/v1/runs/run_1","stream_url":"/api/v1/runs/run_1/stream"}
                            """.formatted(createdAt);
                } else if (uri.getPath().equals(runs)) {
                    response = """
                            {"jobs":[%s],"total":1,"page":2,"page_size":5}
                            """.formatted(running);
                } else if (uri.getPath().equals(job + "/result")) {
                    response = """
                            {"job_id":"run_1","status":"succeeded","result":{"answer":42},"created_at":"%s"}
                            """.formatted(createdAt);
                } else if (uri.getPath().equals(job + "/cancel")) {
                    response = running.replace("running", "cancelled");
                } else {
                    response = running;
                }
                byte[] bytes = response.getBytes(UTF_8);
                exchange.sendResponseHeaders(code, bytes.length);
                exchange.getResponseBody().write(bytes);
            }
        });
        server.start();
        try {
            var client = new JobsClient("http://127.0.0.1:" + server.getAddress().getPort(), "test-key");
            var request = JobSubmitRequest.builder("Summarize this")
                    .timeout(60)
                    .sessionId("test session")
                    .build();
            var submission = client.submit(request, "java-test");
            String jobId = submission.getJobId();
            assertEquals("run_1", jobId);
            assertEquals("queued", submission.getStatus());
            assertEquals(new Request("POST", runs, null, "Bearer test-key", "java-test",
                    "{\"prompt\":\"Summarize this\",\"timeout\":60,\"session_id\":\"test session\"}"),
                    requests.remove());

            var page = client.listBySession("test session", 2, 5);
            assertEquals(jobId, page.getJobs().get(0).getJobId());
            assertEquals(2, page.getPage());
            assertEquals(new Request("GET", runs, "page=2&page_size=5&session_id=test%20session",
                    "Bearer test-key", null, ""), requests.remove());

            assertEquals("running", client.status(jobId).getStatus());
            assertEquals(new Request("GET", job, null, "Bearer test-key", null, ""), requests.remove());
            assertEquals("{\"answer\":42}", client.result(jobId).getResult().toString());
            assertEquals(new Request("GET", job + "/result", null, "Bearer test-key", null, ""), requests.remove());
            assertEquals("cancelled", client.cancel(jobId).getStatus());
            assertEquals(new Request("POST", job + "/cancel", null, "Bearer test-key", null, ""), requests.remove());
            assertTrue(requests.isEmpty());
        } finally {
            server.stop(0);
        }
    }
}
