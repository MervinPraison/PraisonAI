//! Connection and security settings for an MCP client.

use std::collections::HashMap;
use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

// =============================================================================
// MCP TRANSPORT
// =============================================================================

/// Transport type for MCP connections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportType {
    /// Standard input/output (subprocess)
    #[default]
    Stdio,
    /// Server-Sent Events (legacy HTTP+SSE)
    Sse,
    /// Streamable HTTP (current standard)
    HttpStream,
    /// WebSocket
    WebSocket,
}

/// Transport configuration for MCP.
///
/// `Debug` leaves out arguments, header values, environment values and the
/// URL's credentials and query, because all of them can hold secrets.
#[derive(Clone, Serialize, Deserialize)]
pub struct TransportConfig {
    /// Transport type
    pub transport_type: TransportType,
    /// Command for stdio transport
    pub command: Option<String>,
    /// Arguments for stdio transport
    pub args: Vec<String>,
    /// URL for HTTP/WebSocket transport
    pub url: Option<String>,
    /// Headers for HTTP transport
    pub headers: HashMap<String, String>,
    /// Environment variables for the server process
    pub env: HashMap<String, String>,
    /// Time limit for connecting and for each request, in seconds
    pub timeout: u32,
}

impl fmt::Debug for TransportConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = |map: &HashMap<String, String>| {
            let mut names: Vec<_> = map.keys().cloned().collect();
            names.sort();
            names
        };
        f.debug_struct("TransportConfig")
            .field("transport_type", &self.transport_type)
            .field("command", &self.command)
            .field("args", &format_args!("[{} redacted]", self.args.len()))
            .field("url", &self.url.as_deref().map(redact_url))
            .field("headers", &names(&self.headers))
            .field("env", &names(&self.env))
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// Scheme, host and path only.
fn redact_url(url: &str) -> String {
    match reqwest::Url::parse(url) {
        Ok(url) => format!("{}{}", url.origin().ascii_serialization(), url.path()),
        Err(_) => "[invalid URL]".to_string(),
    }
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            transport_type: TransportType::Stdio,
            command: None,
            args: Vec::new(),
            url: None,
            headers: HashMap::new(),
            env: HashMap::new(),
            timeout: 30,
        }
    }
}

impl TransportConfig {
    /// Create a new stdio transport config
    pub fn stdio(command: impl Into<String>, args: &[&str]) -> Self {
        Self {
            transport_type: TransportType::Stdio,
            command: Some(command.into()),
            args: args.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    /// Create a new HTTP transport config
    pub fn http(url: impl Into<String>) -> Self {
        Self {
            transport_type: TransportType::HttpStream,
            url: Some(url.into()),
            ..Default::default()
        }
    }

    /// Create a new WebSocket transport config
    pub fn websocket(url: impl Into<String>) -> Self {
        Self {
            transport_type: TransportType::WebSocket,
            url: Some(url.into()),
            ..Default::default()
        }
    }

    /// Add an environment variable. Only for stdio, which starts a process.
    pub fn env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(key.into(), value.into());
        self
    }

    /// Add a header. Only for HTTP.
    pub fn header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(key.into(), value.into());
        self
    }

    /// Set timeout
    pub fn timeout(mut self, timeout: u32) -> Self {
        self.timeout = timeout;
        self
    }

    /// Say which settings belong to the other transport. Values may be secret.
    pub(super) fn warn_about_ignored_settings(&self) {
        let (setting, names) = match self.transport_type {
            TransportType::Stdio => ("headers", &self.headers),
            _ => ("environment variables", &self.env),
        };
        if !names.is_empty() {
            let names: Vec<_> = names.keys().collect();
            tracing::warn!(?names, "this MCP transport has no use for {setting}");
        }
    }

    pub(super) fn request_timeout(&self) -> Result<Duration> {
        if self.timeout == 0 {
            return Err(Error::config("MCP timeout must be at least 1 second"));
        }
        Ok(Duration::from_secs(self.timeout.into()))
    }
}

// =============================================================================
// MCP CONFIG
// =============================================================================

/// Security configuration for MCP. Nothing is allowed unless stated.
///
/// What the client enforces:
/// - HTTP: a connection needs `allow_network` and a matching `allowed_hosts`
///   entry: a host name, `*.example.com` for its subdomains, or `*`.
///   [`MCPBuilder::http`](super::MCPBuilder::http) allows the host it is given
///   when no security configuration is set.
/// - stdio: without `allow_env` the server process gets only the configured
///   `env` and the few variables a program needs to start (such as `PATH`).
///
/// A stdio server runs with this user's rights. `allow_fs` and `allow_network`
/// **cannot restrict it**; run it in a container for that. A configuration that
/// lists specific paths or hosts for one is refused rather than ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SecurityConfig {
    /// Allow file system access (advisory, see above)
    pub allow_fs: bool,
    /// Allow network access
    pub allow_network: bool,
    /// Pass this process's whole environment to a stdio server
    pub allow_env: bool,
    /// Allowed hosts for network access
    pub allowed_hosts: Vec<String>,
    /// Allowed paths for file system access
    pub allowed_paths: Vec<String>,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            allow_fs: false,
            allow_network: false,
            allow_env: false,
            allowed_hosts: Vec::new(),
            allowed_paths: Vec::new(),
        }
    }
}

impl SecurityConfig {
    /// Create a permissive security config
    pub fn permissive() -> Self {
        Self {
            allow_fs: true,
            allow_network: true,
            allow_env: true,
            allowed_hosts: vec!["*".to_string()],
            allowed_paths: vec!["*".to_string()],
        }
    }

    /// Create a restrictive security config
    pub fn restrictive() -> Self {
        Self::default()
    }

    /// Allow file system access
    pub fn allow_fs(mut self, allow: bool) -> Self {
        self.allow_fs = allow;
        self
    }

    /// Allow network access
    pub fn allow_network(mut self, allow: bool) -> Self {
        self.allow_network = allow;
        self
    }

    /// Pass this process's whole environment to a stdio server
    pub fn allow_env(mut self, allow: bool) -> Self {
        self.allow_env = allow;
        self
    }

    /// Add allowed host
    pub fn allowed_host(mut self, host: impl Into<String>) -> Self {
        self.allowed_hosts.push(host.into());
        self
    }

    /// Add allowed path. It cannot be enforced: a stdio server with any other than
    /// `*` is refused, and HTTP does not use it.
    pub fn allowed_path(mut self, path: impl Into<String>) -> Self {
        self.allowed_paths.push(path.into());
        self
    }

    /// Allow connecting to this one host.
    pub(super) fn for_url(url: &str) -> Self {
        let host = reqwest::Url::parse(url)
            .ok()
            .and_then(|url| url.host_str().map(str::to_string));
        Self {
            allow_network: host.is_some(),
            allowed_hosts: host.into_iter().collect(),
            ..Self::default()
        }
    }

    pub(super) fn check_host(&self, host: &str) -> Result<()> {
        let host = normalize_host(host);
        let matches = |allowed: &String| {
            let allowed = normalize_host(allowed);
            match allowed.strip_prefix('*') {
                Some("") => true,
                Some(suffix) => {
                    suffix.starts_with('.') && host.len() > suffix.len() && host.ends_with(suffix)
                }
                None => allowed == host,
            }
        };
        if self.allow_network && self.allowed_hosts.iter().any(matches) {
            return Ok(());
        }
        Err(Error::config(format!(
            "the security configuration does not allow connecting to {host:?}; \
             use SecurityConfig::allow_network(true).allowed_host({host:?})"
        )))
    }

    /// Refuse a restriction that cannot be enforced on a child process.
    pub(super) fn check_child_process(&self) -> Result<()> {
        for (what, list) in [
            ("allowed_paths", &self.allowed_paths),
            ("allowed_hosts", &self.allowed_hosts),
        ] {
            if !list.is_empty() && !list.iter().any(|entry| entry == "*") {
                return Err(Error::unsupported(format!(
                    "{what} cannot be enforced on a stdio server; \
                     run the server in a container and leave {what} empty"
                )));
            }
        }
        Ok(())
    }
}

/// Lower case, without the brackets of an IPv6 address or a root dot.
fn normalize_host(host: &str) -> String {
    host.trim_matches(|c| c == '[' || c == ']')
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

/// Configuration for MCP client.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MCPConfig {
    /// Server name
    pub name: String,
    /// Transport configuration
    pub transport: TransportConfig,
    /// Security configuration
    pub security: SecurityConfig,
    /// Connect again on the next request after the connection was lost. A
    /// request the server may have started on is never repeated.
    pub auto_reconnect: bool,
    /// Maximum reconnect attempts
    pub max_reconnect_attempts: u32,
    /// Log a stdio server's stderr at info level instead of debug
    pub debug: bool,
}

impl Default for MCPConfig {
    fn default() -> Self {
        Self {
            name: "mcp-server".to_string(),
            transport: TransportConfig::default(),
            security: SecurityConfig::default(),
            auto_reconnect: true,
            max_reconnect_attempts: 3,
            debug: false,
        }
    }
}

impl MCPConfig {
    /// Create a new MCPConfig
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }

    /// Set transport
    pub fn transport(mut self, transport: TransportConfig) -> Self {
        self.transport = transport;
        self
    }

    /// Set security
    pub fn security(mut self, security: SecurityConfig) -> Self {
        self.security = security;
        self
    }

    /// Enable debug mode
    pub fn debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }
}
