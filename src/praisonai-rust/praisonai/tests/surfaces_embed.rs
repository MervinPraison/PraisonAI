//! The embedding functions of the parity module against a local server.
//!
//! One test in a file of its own, because it sets environment variables.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;

use praisonai::parity::{aembeddings, embed};

/// Answer `count` requests: the vector of the n-th text is `[n, length]`.
fn serve(listener: TcpListener, count: usize) {
    for stream in listener.incoming().take(count) {
        let mut stream = stream.unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse().unwrap();
            }
            if line.trim().is_empty() {
                break;
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["model"], "model-from-env");
        let texts = match &body["input"] {
            serde_json::Value::Array(texts) => texts.clone(),
            text => vec![text.clone()],
        };
        let data: Vec<_> = texts
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let vector = [i as f32 + 1.0, t.as_str().unwrap().len() as f32];
                serde_json::json!({"object": "embedding", "index": i, "embedding": vector})
            })
            .collect();
        let reply = serde_json::json!({
            "object": "list", "model": body["model"], "data": data,
            "usage": {"prompt_tokens": 1, "total_tokens": 1}
        })
        .to_string();
        write!(
            stream,
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
             connection: close\r\n\r\n{reply}",
            reply.len()
        )
        .unwrap();
    }
}

#[test]
fn embeddings_come_from_the_api() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    std::env::set_var("OPENAI_BASE_URL", format!("http://{address}/v1"));
    std::env::set_var("OPENAI_API_KEY", "test");
    std::env::set_var("PRAISONAI_EMBEDDING_MODEL", "model-from-env");
    let server = std::thread::spawn(move || serve(listener, 2));

    assert_eq!(embed("hello", None).unwrap(), [1.0, 5.0]);
    let vectors = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(aembeddings(&["a", "bcd"], None))
        .unwrap();
    assert_eq!(vectors, [[1.0, 1.0], [2.0, 3.0]]);
    server.join().unwrap();
}
