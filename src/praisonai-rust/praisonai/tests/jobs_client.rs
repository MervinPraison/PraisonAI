use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use praisonai::jobs::{JobListOptions, JobStatus, JobSubmitRequest, JobsClient, JobsError};
use serde_json::{json, Value};

const CREATED_AT: &str = "2026-12-14T00:00:00Z";

fn server(
    status: &'static str,
    headers: &'static str,
    body: String,
) -> (String, JoinHandle<(String, String)>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}/proxy/jobs/", listener.local_addr().unwrap());
    let capture = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(&mut stream);
        let mut head = String::new();
        loop {
            let mut line = String::new();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            head.push_str(&line);
        }
        let length = head
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().unwrap())
            })
            .unwrap_or(0);
        let mut request_body = vec![0; length];
        reader.read_exact(&mut request_body).unwrap();
        write!(stream,
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n{body}",
            body.len()
        ).unwrap();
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
    let (base_url, request) = server("202 Accepted", "", accepted.to_string());
    let client = JobsClient::new(&base_url, Some("test-key")).unwrap();
    let job = client
        .submit(
            &JobSubmitRequest {
                prompt: "Do the work".into(),
                idempotency_key: Some("body-key".into()),
                ..Default::default()
            },
            Some("header-key"),
        )
        .await
        .unwrap();
    assert_eq!(job.job_id, "run_123");
    assert_eq!(job.status, JobStatus::Queued);
    let (head, body) = request.join().unwrap();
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
    let (base_url, request) = server("200 OK", "", list.to_string());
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
    let (head, _) = request.join().unwrap();
    assert!(head.starts_with("GET /proxy/jobs/api/v1/runs?status=running&session_id=team+%26+ops&page=2&page_size=3 HTTP/1.1\r\n"));
    assert!(!head.to_ascii_lowercase().contains("authorization:"));

    let (base_url, request) = server("200 OK", "", status_body("running").to_string());
    let status = JobsClient::new(&base_url, None)
        .unwrap()
        .status("run #123")
        .await
        .unwrap();
    assert_eq!(status.retry_after, Some(5));
    assert!(request
        .join()
        .unwrap()
        .0
        .starts_with("GET /proxy/jobs/api/v1/runs/run%20%23123 HTTP/1.1\r\n"));

    let result = json!({
        "job_id": "run_123", "status": "succeeded", "created_at": CREATED_AT,
        "result": {"output": [1, 2]}
    });
    let (base_url, request) = server("200 OK", "", result.to_string());
    let result = JobsClient::new(&base_url, None)
        .unwrap()
        .result("run_123")
        .await
        .unwrap();
    assert_eq!(result.result, Some(json!({"output": [1, 2]})));
    assert!(request
        .join()
        .unwrap()
        .0
        .starts_with("GET /proxy/jobs/api/v1/runs/run_123/result HTTP/1.1\r\n"));

    let (base_url, request) = server("200 OK", "", status_body("cancelled").to_string());
    let job = JobsClient::new(&base_url, None)
        .unwrap()
        .cancel("run_123")
        .await
        .unwrap();
    assert_eq!(job.status, JobStatus::Cancelled);
    let (head, body) = request.join().unwrap();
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
        let (base_url, request) = server(status, headers, body.into());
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
        request.join().unwrap();
    }

    let (base_url, request) = server("200 OK", "", "not JSON".into());
    let error = JobsClient::new(&base_url, None)
        .unwrap()
        .status("run_123")
        .await
        .unwrap_err();
    assert!(matches!(error, JobsError::Decode(_)));
    request.join().unwrap();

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
