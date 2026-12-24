use std::time::Duration;

use praisonai::jobs::{JobListOptions, JobStatus, JobSubmitRequest, JobsClient, JobsError};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

const CREATED_AT: &str = "2026-12-14T00:00:00Z";

async fn read_request_head(reader: &mut BufReader<&mut TcpStream>) -> String {
    let mut head = String::new();
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
        if line == "\r\n" {
            return head;
        }
        head.push_str(&line);
    }
}

async fn server(
    status: &'static str,
    headers: &'static str,
    body: String,
) -> (String, JoinHandle<(String, String)>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}/proxy/jobs/", listener.local_addr().unwrap());
    let capture = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut reader = BufReader::new(&mut stream);
        let head = read_request_head(&mut reader).await;
        let length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().unwrap())
            })
            .unwrap_or(0);
        let mut request_body = vec![0; length];
        reader.read_exact(&mut request_body).await.unwrap();
        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).await.unwrap();
        (head, String::from_utf8(request_body).unwrap())
    });
    (base_url, capture)
}

fn status_body(status: &str) -> Value {
    json!({
        "job_id": "run_123",
        "status": status,
        "created_at": CREATED_AT,
        "progress": {"percentage": 50.0, "steps_completed": 1},
        "retry_after": 5
    })
}

#[tokio::test]
async fn sends_requests_and_decodes_all_job_operations() {
    let accepted = json!({
        "job_id": "run_123", "status": "queued", "created_at": CREATED_AT,
        "poll_url": "http://internal/api/v1/runs/run_123",
        "stream_url": "http://internal/api/v1/runs/run_123/stream"
    });
    let (base_url, request) = server(
        "202 Accepted",
        "Location: /proxy/jobs/api/v1/runs/run_123\r\nRetry-After: 2\r\n",
        accepted.to_string(),
    )
    .await;
    let client = JobsClient::new(&base_url, Some("test-key")).unwrap();
    let job = client
        .submit(
            &JobSubmitRequest::builder("Do the work")
                .idempotency_key("body-key")
                .build(),
            Some("header-key"),
        )
        .await
        .unwrap();
    assert_eq!(job.job_id, "run_123");
    assert_eq!(job.status, JobStatus::Queued);
    assert_eq!(
        job.location.as_deref(),
        Some("/proxy/jobs/api/v1/runs/run_123")
    );
    assert_eq!(job.retry_after.as_deref(), Some("2"));
    let (head, body) = request.await.unwrap();
    assert!(head.starts_with("POST /proxy/jobs/api/v1/runs HTTP/1.1\r\n"));
    assert!(head
        .to_ascii_lowercase()
        .contains("\r\nauthorization: bearer test-key\r\n"));
    assert!(head
        .to_ascii_lowercase()
        .contains("\r\nidempotency-key: header-key\r\n"));
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({
            "prompt": "Do the work", "idempotency_key": "body-key"
        })
    );

    let list = json!({"jobs": [status_body("running")], "total": 8, "page": 2, "page_size": 3});
    let (base_url, request) = server("200 OK", "", list.to_string()).await;
    let client = JobsClient::new(base_url.trim_end_matches('/'), None).unwrap();
    let page = client
        .list(&JobListOptions {
            status: Some(JobStatus::Running),
            session_id: Some("team & ops".into()),
            page: Some(2),
            page_size: Some(3),
        })
        .await
        .unwrap();
    assert_eq!(page.total, 8);
    assert_eq!(page.jobs[0].progress.steps_completed, 1);
    let (head, _) = request.await.unwrap();
    assert!(head.starts_with("GET /proxy/jobs/api/v1/runs?status=running&session_id=team+%26+ops&page=2&page_size=3 HTTP/1.1\r\n"));
    assert!(!head.to_ascii_lowercase().contains("authorization:"));

    let (base_url, request) = server("200 OK", "", status_body("running").to_string()).await;
    let status = JobsClient::new(&base_url, None)
        .unwrap()
        .status("run #123")
        .await
        .unwrap();
    assert_eq!(status.retry_after, Some(5));
    assert!(request
        .await
        .unwrap()
        .0
        .starts_with("GET /proxy/jobs/api/v1/runs/run%20%23123 HTTP/1.1\r\n"));

    let result = json!({
        "job_id": "run_123", "status": "succeeded", "created_at": CREATED_AT,
        "result": {"output": [1, 2]}
    });
    let (base_url, request) = server("200 OK", "", result.to_string()).await;
    let result = JobsClient::new(&base_url, None)
        .unwrap()
        .result("run_123")
        .await
        .unwrap();
    assert_eq!(result.result, Some(json!({"output": [1, 2]})));
    assert!(request
        .await
        .unwrap()
        .0
        .starts_with("GET /proxy/jobs/api/v1/runs/run_123/result HTTP/1.1\r\n"));

    let (base_url, request) = server("200 OK", "", status_body("cancelled").to_string()).await;
    let job = JobsClient::new(&base_url, None)
        .unwrap()
        .cancel("run_123")
        .await
        .unwrap();
    assert_eq!(job.status, JobStatus::Cancelled);
    let (head, body) = request.await.unwrap();
    assert!(head.starts_with("POST /proxy/jobs/api/v1/runs/run_123/cancel HTTP/1.1\r\n"));
    assert!(body.is_empty());
}

#[tokio::test]
async fn preserves_http_errors_and_distinguishes_invalid_json() {
    for (status, code, headers, body, retry) in [
        (
            "401 Unauthorized",
            401,
            "",
            r#"{"detail":"Invalid API key"}"#,
            None,
        ),
        (
            "409 Conflict",
            409,
            "",
            r#"{"detail":"Job is not complete"}"#,
            None,
        ),
        (
            "503 Service Unavailable",
            503,
            "Retry-After: 7\r\n",
            "Queue full",
            Some("7"),
        ),
        (
            "307 Temporary Redirect",
            307,
            "Location: /elsewhere\r\n",
            "",
            None,
        ),
    ] {
        let (base_url, request) = server(status, headers, body.into()).await;
        let error = JobsClient::new(&base_url, None)
            .unwrap()
            .result("run_123")
            .await
            .unwrap_err();
        match error {
            JobsError::Http {
                status,
                body: received,
                retry_after,
            } => {
                assert_eq!(status.as_u16(), code);
                assert_eq!(received, body);
                assert_eq!(retry_after.as_deref(), retry);
            }
            error => panic!("expected HTTP error, got {error}"),
        }
        request.await.unwrap();
    }

    let (base_url, request) = server("200 OK", "", "not JSON".into()).await;
    let error = JobsClient::new(&base_url, None)
        .unwrap()
        .status("run_123")
        .await
        .unwrap_err();
    assert!(matches!(error, JobsError::Decode(_)));
    request.await.unwrap();

    for url in [
        "relative",
        "file:///jobs",
        "http://user:pass@localhost",
        "http://localhost?q=1",
        "http://localhost/#frag",
    ] {
        assert!(matches!(
            JobsClient::new(url, None),
            Err(JobsError::InvalidBaseUrl)
        ));
    }
    let client = JobsClient::new("http://127.0.0.1:1", None).unwrap();
    assert!(matches!(
        client.status("..").await,
        Err(JobsError::InvalidJobId)
    ));
}

#[tokio::test]
async fn times_out_while_reading_response_body() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let (headers_sent, headers_written) = tokio::sync::oneshot::channel();
    let fixture = tokio::spawn(async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        read_request_head(&mut BufReader::new(&mut stream)).await;
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{")
            .await
            .unwrap();
        headers_sent.send(()).unwrap();
        // Leave the response incomplete until the client closes its connection.
        assert_eq!(stream.read(&mut [0]).await.unwrap(), 0);
    });

    let client = JobsClient::with_request_timeout(&base_url, None, Duration::from_secs(1)).unwrap();
    let options = JobListOptions::default();
    let (headers, response) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(headers_written, client.list(&options))
    })
    .await
    .expect("client did not return after its request deadline");
    headers.unwrap();
    assert!(
        matches!(&response, Err(JobsError::Transport(error)) if error.is_timeout() && !error.is_request()),
        "{response:?}"
    );
    tokio::time::timeout(Duration::from_secs(5), fixture)
        .await
        .unwrap()
        .unwrap();
}

#[test]
fn rejects_unsupported_submission_options() {
    let rejected = serde_json::from_value::<JobSubmitRequest>(json!({
        "prompt": "Local fixture",
        "idempotency_scope": "session"
    }));
    assert!(rejected.is_err());
}

const BROKEN: &str = "{";

/// Answers one request per entry, each on its own connection. `None` closes the
/// connection without an answer, and the body `BROKEN` breaks off early. Returns how many requests arrived.
async fn poll_server(replies: Vec<Option<(&'static str, String)>>) -> (String, JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let served = tokio::spawn(async move {
        let mut count = 0;
        for reply in replies {
            // Fewer requests than replies: the client gave up.
            let Ok(accepted) =
                tokio::time::timeout(Duration::from_secs(4), listener.accept()).await
            else {
                break;
            };
            let (mut stream, _) = accepted.unwrap();
            read_request_head(&mut BufReader::new(&mut stream)).await;
            count += 1;
            if let Some((status, body)) = reply {
                let length = if body == BROKEN { 1000 } else { body.len() };
                let response = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{body}"
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
        }
        count
    });
    (base_url, served)
}

fn running() -> String {
    let mut body = status_body("running");
    body["retry_after"] = json!(1);
    body.to_string()
}

#[tokio::test]
async fn wait_survives_passing_failures_once_the_job_was_seen() {
    let (url, served) = poll_server(vec![
        Some(("200 OK", running())),
        Some(("503 Service Unavailable", "restarting".into())),
        None,
        Some(("200 OK", BROKEN.into())),
        Some(("200 OK", status_body("succeeded").to_string())),
    ])
    .await;
    let client = JobsClient::new(&url, None).unwrap();
    let job = client.wait("run_123", Duration::from_secs(20)).await;
    assert_eq!(job.unwrap().unwrap().status, JobStatus::Succeeded);
    assert_eq!(served.await.unwrap(), 5);
}

#[tokio::test]
async fn wait_reports_failures_that_repeating_cannot_fix() {
    // The first poll: a wrong URL or a server that is down fails at once.
    let (url, served) = poll_server(vec![Some(("503 Service Unavailable", String::new()))]).await;
    let client = JobsClient::new(&url, None).unwrap();
    let error = client.wait("run_123", Duration::from_secs(20)).await;
    assert!(matches!(error, Err(JobsError::Http { .. })), "{error:?}");
    assert_eq!(served.await.unwrap(), 1);

    // The job is gone.
    let (url, _served) = poll_server(vec![
        Some(("200 OK", running())),
        Some(("404 Not Found", String::new())),
        Some(("200 OK", status_body("succeeded").to_string())),
    ])
    .await;
    let client = JobsClient::new(&url, None).unwrap();
    let error = client.wait("run_123", Duration::from_secs(20)).await;
    assert!(
        matches!(&error, Err(JobsError::Http { status, .. }) if status.as_u16() == 404),
        "{error:?}"
    );

    // A complete answer that is not JSON.
    let (url, _served) = poll_server(vec![
        Some(("200 OK", running())),
        Some(("200 OK", "not JSON".into())),
        Some(("200 OK", status_body("succeeded").to_string())),
    ])
    .await;
    let client = JobsClient::new(&url, None).unwrap();
    let error = client.wait("run_123", Duration::from_secs(20)).await;
    assert!(matches!(error, Err(JobsError::Decode(_))), "{error:?}");

    // Still failing at the deadline: that is the cause, not a slow job.
    let (url, _served) = poll_server(vec![
        Some(("200 OK", running())),
        Some(("503 Service Unavailable", String::new())),
        Some(("503 Service Unavailable", String::new())),
        Some(("503 Service Unavailable", String::new())),
    ])
    .await;
    let client = JobsClient::new(&url, None).unwrap();
    let error = client.wait("run_123", Duration::from_millis(1500)).await;
    assert!(matches!(error, Err(JobsError::Http { .. })), "{error:?}");
}

#[tokio::test]
async fn an_empty_api_key_is_no_key() {
    let (base_url, request) = server("200 OK", "", status_body("running").to_string()).await;
    let client = JobsClient::new(&base_url, Some("")).unwrap();
    client.status("run_123").await.unwrap();
    let (head, _) = request.await.unwrap();
    assert!(!head.to_ascii_lowercase().contains("authorization:"));
}
