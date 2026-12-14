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

async fn run_jobs(extra_args: &[&str]) -> Output {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(timeout(TEST_DEADLINE, async move {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut reader = BufReader::new(&mut stream);
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        assert!(line.starts_with("GET /api/v1/runs"));
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).await.unwrap(), 0);
            if line == "\r\n" {
                break;
            }
        }

        let body = r#"{"jobs":[],"total":0,"page":1,"page_size":20}"#;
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
    args.extend_from_slice(extra_args);
    args.push("list");
    let output = cli_output(&args).await;
    server.await.unwrap().expect("Jobs fixture timed out");
    output
}

#[tokio::test]
async fn jobs_request_timeout_applies_to_the_http_response_body() {
    let output = run_jobs(&["--request-timeout", "1"]).await;
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("TimedOut") || stderr.contains("timed out"),
        "{stderr}"
    );
}

#[tokio::test]
async fn jobs_without_request_timeout_accepts_the_delayed_response() {
    let output = run_jobs(&[]).await;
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
