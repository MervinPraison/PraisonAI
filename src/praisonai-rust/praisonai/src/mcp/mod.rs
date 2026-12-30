//! MCP (Model Context Protocol) client and server.
//!
//! - [`MCP`] connects to a server over stdio or Streamable HTTP
//! - [`MCP::tools`] gives its tools to an agent
//! - [`MCPServer`] exposes the crate's own tools over stdio
//!
//! Client and server speak the stateless protocol revision 2026-07-28 and those
//! that start with `initialize`: 2025-11-25, 2025-06-18, 2025-03-26 and
//! 2024-11-05.
//!
//! # Example
//!
//! ```rust,no_run
//! use praisonai::{Agent, MCP};
//!
//! # async fn demo() -> praisonai::Result<()> {
//! let mut mcp = MCP::new()
//!     .name("memory")
//!     .server("npx", &["-y", "@modelcontextprotocol/server-memory"])
//!     .build()?;
//! mcp.connect().await?;
//!
//! let agent = Agent::new().tools(mcp.tools().await?).build()?;
//! # Ok(())
//! # }
//! ```

mod client;
mod config;
mod headers;
mod http;
mod jsonrpc;
mod server;
mod session;
mod stdio;
mod tool;
mod types;

#[cfg(test)]
mod tests;

pub use client::{ConnectionStatus, MCPBuilder, MCP};
pub use config::{MCPConfig, SecurityConfig, TransportConfig, TransportType};
pub use server::MCPServer;
pub use tool::MCPRemoteTool;
pub use types::{
    MCPCall, MCPCallResult, MCPContent, MCPPrompt, MCPPromptArgument, MCPResource, MCPTool,
};
