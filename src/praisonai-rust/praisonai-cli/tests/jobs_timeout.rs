use std::{
    process::{Output, Stdio},
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::TcpListener,
    process::Command,
    time::{sleep, timeout},
};

const TEST_DEADLINE: Duration = Duration::from_secs(10);

async fn cli_output(args: &[&str]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_praisonai-rust"))
        .env_remove("PRAISONAI_JOBS_API_KEY")
        .env("NO_PROXY", "127.0.0.1")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
    let mut stdout_pipe = child.stdout.take().unwrap();
    let mut stderr_pipe = child.stderr.take().unwrap();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let result = timeout(TEST_DEADLINE, async {
        tokio::join!(
            child.wait(),
            stdout_pipe.read_to_end(&mut stdout),
            stderr_pipe.read_to_end(&mut stderr),
        )
    })
    .await;
    let (status, stdout_result, stderr_result) = match result {
        Ok(results) => results,
        Err(_) => {
            child
                .kill()
                .await
                .expect("failed to terminate the Jobs CLI");
            panic!("Jobs CLI exceeded {TEST_DEADLINE:?} for {args:?}");
        }
    };
    stdout_result.unwrap();
    stderr_result.unwrap();
    Output {
        status: status.unwrap(),
        stdout,
        stderr,
    }
}

async fn run_with_delayed_body(
    request_args: &[&str],
    path: &'static str,
    body: &'static str,
) -> Output {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(timeout(TEST_DEADLINE, async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut reader = BufReader::new(&mut stream);
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        assert_eq!(line, format!("GET {path} HTTP/1.1\r\n"));
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
            if line == "\r\n" {
                break;
            }
        }

        let headers = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(headers.as_bytes()).await.unwrap();
        sleep(Duration::from_millis(1500)).await;
        // The short-deadline client can close the connection before the body arrives.
        let _ = stream.write_all(body.as_bytes()).await;
    }));

    let mut args = vec!["jobs", "--base-url", &base_url];
    args.extend_from_slice(request_args);
    let output = cli_output(&args).await;
    server.await.unwrap().expect("Jobs fixture timed out");
    output
}

async fn run_list(request_args: &[&str]) -> Output {
    run_with_delayed_body(
        request_args,
        "/api/v1/runs",
        r#"{"jobs":[],"total":0,"page":1,"page_size":20}"#,
    )
    .await
}

#[tokio::test]
async fn jobs_request_timeout_applies_to_the_http_response_body() {
    let output = run_list(&["--request-timeout", "1", "list"]).await;
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("TimedOut") || stderr.contains("timed out"),
        "{stderr}"
    );
}

#[tokio::test]
async fn jobs_without_request_timeout_accepts_the_delayed_response() {
    let output = run_list(&["list"]).await;
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["jobs"], serde_json::json!([]));
}

#[tokio::test]
async fn jobs_rejects_invalid_request_timeout_values() {
    for value in ["0", "-1", "1.5", "abc", "18446744073709551616"] {
        let output = cli_output(&["jobs", &format!("--request-timeout={value}"), "list"]).await;
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("--request-timeout"));
    }
}

async fn wait_for_job(responses: &[(&'static str, u64)]) -> Output {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let responses = responses.to_vec();
    let server = tokio::spawn(timeout(TEST_DEADLINE, async move {
        for (status, retry_after) in responses {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            assert_eq!(line, "GET /api/v1/runs/run_123 HTTP/1.1\r\n");
            loop {
                line.clear();
                assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
                if line == "\r\n" {
                    break;
                }
            }
            let body = serde_json::json!({
                "job_id": "run_123", "status": status, "created_at": "2026-12-14T00:00:00Z",
                "progress": {"percentage": 0.0, "steps_completed": 0},
                "retry_after": retry_after,
            })
            .to_string();
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.unwrap();
        }
        listener
    }));

    let output = cli_output(&[
        "jobs",
        "--base-url",
        &base_url,
        "wait",
        "run_123",
        "--timeout",
        "3",
    ])
    .await;
    assert!(
        !String::from_utf8_lossy(&output.stderr).contains("unrecognized subcommand"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let listener = server.await.unwrap().expect("expected status requests");
    assert!(timeout(Duration::from_millis(50), listener.accept())
        .await
        .is_err());
    output
}

#[tokio::test]
async fn jobs_wait_polls_and_reports_each_terminal_status() {
    for (status, success) in [("succeeded", true), ("failed", false), ("cancelled", false)] {
        let output = wait_for_job(&[("running", 1), (status, 60)]).await;
        assert_eq!(output.status.success(), success);
        let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(response["status"], status);
    }
}

#[tokio::test]
async fn jobs_wait_times_out_during_server_suggested_delay() {
    let output = wait_for_job(&[("queued", 60)]).await;
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Timed out waiting for job run_123"));
}

#[tokio::test]
async fn jobs_wait_times_out_during_the_http_response_body() {
    let output = run_with_delayed_body(
        &["wait", "run_123", "--timeout", "1"],
        "/api/v1/runs/run_123",
        r#"{"job_id":"run_123","status":"succeeded","created_at":"2026-12-14T00:00:00Z","progress":{"percentage":100.0,"steps_completed":1}}"#,
    )
    .await;
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Timed out waiting for job run_123"));
}
