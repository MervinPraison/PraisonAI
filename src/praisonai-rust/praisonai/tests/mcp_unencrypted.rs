//! The warning comes once per process, so this file holds a single test.

use std::io::Write;
use std::sync::{Arc, Mutex};

use praisonai::mcp::{TransportConfig, MCP};

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn mcp_credentials_over_plain_http_give_a_warning() {
    let log = Log::default();
    let writer = log.clone();
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || writer.clone())
            .finish(),
    );
    let connect = |url: &str, key: Option<&str>| {
        let mut transport = TransportConfig::http(url).timeout(1);
        if let Some(key) = key {
            transport = transport.header("X-Api-Key", key);
        }
        let mut mcp = MCP::new().transport(transport).build().unwrap();
        // None of these servers exist.
        async move { mcp.connect().await.unwrap_err() }
    };
    let logged = || String::from_utf8(log.0.lock().unwrap().clone()).unwrap();

    connect("http://gateway.invalid/mcp", None).await;
    connect("https://gateway.invalid/mcp", Some("SECRET")).await;
    connect("http://127.0.0.1:1/mcp", Some("SECRET")).await;
    assert!(!logged().contains("without encryption"), "{}", logged());

    connect("http://gateway.invalid/mcp", Some("SECRET")).await;
    let logged = logged();
    assert!(logged.contains("without encryption"), "{logged}");
    assert!(logged.contains("gateway.invalid") && !logged.contains("SECRET"));
}
