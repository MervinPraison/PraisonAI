//! MCP tools as [`Tool`]s an agent can use.

use std::collections::hash_map::{Entry, HashMap};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::client::Link;
use super::types::{MCPCall, MCPTool};
use crate::error::{Error, Result};
use crate::tools::Tool;

/// The longest tool name model providers accept.
const MAX_NAME: usize = 64;

/// A tool on an MCP server. Get them from [`MCP::tools`](super::MCP::tools).
///
/// It keeps the connection alive, so it still works after the `MCP` value is
/// dropped, until `MCP::disconnect` is called.
#[derive(Debug, Clone)]
pub struct MCPRemoteTool {
    name: String,
    tool: MCPTool,
    link: Arc<Link>,
}

impl MCPRemoteTool {
    /// The tool as the server describes it, with its original name.
    pub fn remote(&self) -> &MCPTool {
        &self.tool
    }

    /// Fails when two different tools would get the same name. Renaming one
    /// could move an approval rule from one tool to the other.
    pub(super) fn wrap_all(
        server: &str,
        tools: Vec<MCPTool>,
        link: &Arc<Link>,
    ) -> Result<Vec<Self>> {
        if hides_boundary(server) {
            tracing::warn!(
                "MCP server name {server:?} has \"__\" in it or ends with \"_\", so its tool \
                 names get a suffix; approval rules have to use the full names"
            );
        }
        let mut used: HashMap<String, String> = HashMap::new();
        let mut wrapped = Vec::with_capacity(tools.len());
        for tool in tools {
            let name = exposed_name(server, &tool.name);
            match used.entry(name.clone()) {
                Entry::Vacant(slot) => {
                    slot.insert(tool.name.clone());
                }
                Entry::Occupied(first) if *first.get() == tool.name => {
                    tracing::warn!("MCP server {server:?} lists {:?} twice", tool.name);
                    continue;
                }
                Entry::Occupied(first) => {
                    return Err(Error::tool(format!(
                        "the tools {:?} and {:?} would both be named {name:?}",
                        first.get(),
                        tool.name
                    )))
                }
            }
            wrapped.push(Self {
                name,
                tool,
                link: link.clone(),
            });
        }
        Ok(wrapped)
    }
}

#[async_trait]
impl Tool for MCPRemoteTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.tool.description
    }

    fn parameters_schema(&self) -> Value {
        self.tool.input_schema.clone()
    }

    async fn execute(&self, args: Value) -> Result<Value> {
        let result = self
            .link
            .call_tool(MCPCall::new(&self.tool.name, args))
            .await?;
        if result.is_error {
            return Err(Error::tool(result.text()));
        }
        Ok(Value::String(result.text()))
    }
}

/// `<server>__<tool>`, limited to what providers accept.
///
/// The prefix keeps a server from replacing a local tool, or another server's,
/// that has the same name. A name that had to be changed gets a hash of the
/// original, so that `a.b` and `a/b` stay apart.
///
/// The first `__` ends the server's name. A server whose own name hides that
/// place gets the hash too: `a__b` with tool `c` is not `a` with tool `b__c`.
fn exposed_name(server: &str, tool: &str) -> String {
    let full = format!("{server}__{tool}");
    let mut name: String = full
        .chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | '-' => c,
            _ => '_',
        })
        .collect();
    let hidden = hides_boundary(server);
    if hidden || name != full || name.len() > MAX_NAME {
        let original = if hidden {
            format!("{server}\0{tool}")
        } else {
            full
        };
        let suffix = format!("_{:08x}", fnv1a(original.as_bytes()));
        name.truncate(MAX_NAME - suffix.len()); // ASCII only by now
        name.push_str(&suffix);
    }
    name
}

/// Whether the first `__` of `<server>__<tool>` comes before the server's end.
fn hides_boundary(server: &str) -> bool {
    server.contains("__") || server.ends_with('_')
}

/// FNV-1a. The standard hasher may change between Rust releases, and a tool's
/// name should not.
fn fnv1a(bytes: &[u8]) -> u32 {
    bytes.iter().fold(0x811c_9dc5, |hash, byte| {
        (hash ^ u32::from(*byte)).wrapping_mul(0x0100_0193)
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn exposed_names_are_valid_and_distinct() {
        // Approval rules contain these, so they must not change.
        assert_eq!(exposed_name("files", "read_file"), "files__read_file");
        assert_eq!(exposed_name("a", "b__c"), "a__b__c");
        assert_eq!(exposed_name("a", "_b"), "a___b");
        assert_eq!(exposed_name("s", "a.b"), "s__a_b_f1247347");
        let long = "x".repeat(200);
        let names: Vec<_> = [
            ("s", "a.b"),
            ("s", "a/b"),
            ("s", "a_b"),
            ("s", "日本"),
            ("s", "日木"),
            ("s", ""),
            ("s", long.as_str()),
            (long.as_str(), "a"),
            (long.as_str(), "b"),
            // Where the server ends has to stay visible.
            ("a", "b__c__d"),
            ("a__b", "c__d"),
            ("a__b__c", "d"),
            ("a", "_b"),
            ("a_", "b"),
        ]
        .iter()
        .map(|(server, tool)| exposed_name(server, tool))
        .collect();
        for name in &names {
            assert!((1..=MAX_NAME).contains(&name.len()), "{name}");
            assert!(name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'));
        }
        assert_eq!(names.iter().collect::<HashSet<_>>().len(), names.len());
    }
}
