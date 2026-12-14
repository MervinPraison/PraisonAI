use std::{
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    process::{Command, Output},
    sync::mpsc,
    thread,
    time::Duration,
};

fn run_jobs(extra_args: &[&str]) -> Output {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let (finished, server) = mpsc::channel();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(&mut stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert!(line.starts_with("GET /api/v1/runs"));
        loop {
            line.clear();
            assert_ne!(reader.read_line(&mut line).unwrap(), 0);
            if line == "\r\n" {
                break;
            }
        }

        let body = r#"{"jobs":[],"total":0,"page":1,"page_size":20}"#;
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .unwrap();
        thread::sleep(Duration::from_millis(1500));
        // The short-deadline client can close the connection before the body arrives.
        let _ = stream.write_all(body.as_bytes());
        finished.send(()).unwrap();
    });

    let output = Command::new(env!("CARGO_BIN_EXE_praisonai-rust"))
        .env_remove("PRAISONAI_JOBS_API_KEY")
        .env("NO_PROXY", "127.0.0.1")
        .args(["jobs", "--base-url", &base_url])
        .args(extra_args)
        .arg("list")
        .output()
        .unwrap();
    server.recv_timeout(Duration::from_secs(5)).unwrap();
    output
}

#[test]
fn jobs_request_timeout_applies_to_the_http_response_body() {
    let output = run_jobs(&["--request-timeout", "1"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("TimedOut") || stderr.contains("timed out"),
        "{stderr}"
    );
}

#[test]
fn jobs_without_request_timeout_accepts_the_delayed_response() {
    let output = run_jobs(&[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(response["jobs"], serde_json::json!([]));
}

#[test]
fn jobs_rejects_invalid_request_timeout_values() {
    for value in ["0", "-1", "1.5", "abc", "18446744073709551616"] {
        let output = Command::new(env!("CARGO_BIN_EXE_praisonai-rust"))
            .args(["jobs", &format!("--request-timeout={value}"), "list"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("--request-timeout"));
    }
}
