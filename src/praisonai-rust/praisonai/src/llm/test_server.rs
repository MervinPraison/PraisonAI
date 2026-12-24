//! A scripted HTTP server on 127.0.0.1 for the transport tests.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

/// One scripted answer: the raw bytes, and what happens after them.
pub(crate) struct Reply {
    parts: Vec<Vec<u8>>,
    /// Keep the connection open without sending more.
    hang: bool,
}

impl Reply {
    /// A complete response. `headers` are extra lines, each ending in CRLF.
    pub fn new(status: &str, headers: &str, body: &str) -> Self {
        let head = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n{headers}\r\n",
            body.len()
        );
        Self {
            parts: vec![head.into_bytes(), body.as_bytes().to_vec()],
            hang: false,
        }
    }

    pub fn json(body: Value) -> Self {
        let json = "Content-Type: application/json\r\n";
        Self::new("200 OK", json, &body.to_string())
    }

    /// An event stream sent in the given pieces, ended by closing.
    pub fn sse<T: AsRef<[u8]>>(parts: impl IntoIterator<Item = T>) -> Self {
        let head =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
        let mut all = vec![head.as_bytes().to_vec()];
        all.extend(parts.into_iter().map(|part| part.as_ref().to_vec()));
        Self {
            parts: all,
            hang: false,
        }
    }

    /// Send the headers of an error and never the body.
    pub fn without_body(status: &str) -> Self {
        let head = format!("HTTP/1.1 {status}\r\nContent-Length: 99\r\n\r\n");
        Self {
            parts: vec![head.into_bytes()],
            hang: true,
        }
    }

    /// Accept the request and never answer.
    pub fn silence() -> Self {
        Self {
            parts: Vec::new(),
            hang: true,
        }
    }

    /// Accept the request and close the connection.
    pub fn hang_up() -> Self {
        Self {
            parts: Vec::new(),
            hang: false,
        }
    }

    pub fn then_hang(mut self) -> Self {
        self.hang = true;
        self
    }
}

pub(crate) struct Request {
    /// Request line and headers.
    pub head: String,
    pub body: Value,
}

pub(crate) struct TestServer {
    pub base_url: String,
    requests: Arc<Mutex<Vec<Request>>>,
}

impl TestServer {
    /// Answer one connection per reply, in order, then refuse connections.
    pub async fn start(replies: impl IntoIterator<Item = Reply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = requests.clone();
        let replies: Vec<Reply> = replies.into_iter().collect();
        tokio::spawn(async move {
            let mut open = Vec::new();
            for reply in replies {
                let (stream, _) = listener.accept().await.unwrap();
                let mut stream = BufReader::new(stream);
                let mut head = String::new();
                while !head.ends_with("\r\n\r\n") {
                    assert_ne!(stream.read_line(&mut head).await.unwrap(), 0);
                }
                let length = head
                    .lines()
                    .filter_map(|line| line.split_once(':'))
                    .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                    .map_or(0, |(_, value)| value.trim().parse().unwrap());
                let mut body = vec![0; length];
                stream.read_exact(&mut body).await.unwrap();
                log.lock().unwrap().push(Request {
                    head: head.to_ascii_lowercase(),
                    body: serde_json::from_slice(&body).unwrap(),
                });
                for part in reply.parts {
                    // The client may have given up already.
                    let _ = stream.write_all(&part).await;
                    let _ = stream.flush().await;
                    // Lets each part arrive as its own chunk.
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                if reply.hang {
                    open.push(stream);
                }
            }
            if !open.is_empty() {
                drop(listener);
                std::future::pending::<()>().await;
            }
        });
        Self { base_url, requests }
    }

    pub fn requests(&self) -> std::sync::MutexGuard<'_, Vec<Request>> {
        self.requests.lock().unwrap()
    }
}
