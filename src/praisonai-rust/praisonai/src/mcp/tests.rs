//! The child-process tests run this test binary again as the server: see
//! `mock_server_process`. The HTTP tests use a scripted local listener.

use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

use super::*;
use crate::error::{Error, Result};
use crate::tools::{FunctionTool, Tool, ToolRegistry};

#[test]
fn test_transport_config_stdio() {
    let config = TransportConfig::stdio("npx", &["-y", "@anthropic/mcp-server"]);
    assert_eq!(config.transport_type, TransportType::Stdio);
    assert_eq!(config.command, Some("npx".to_string()));
    assert_eq!(config.args.len(), 2);
}

#[test]
fn test_transport_config_http() {
    let config = TransportConfig::http("http://localhost:8080")
        .header("Authorization", "Bearer token")
        .timeout(60);

    assert_eq!(config.transport_type, TransportType::HttpStream);
    assert_eq!(config.url, Some("http://localhost:8080".to_string()));
    assert_eq!(config.timeout, 60);
}

#[test]
fn test_security_config() {
    let config = SecurityConfig::permissive();
    assert!(config.allow_fs);
    assert!(config.allow_network);

    let restrictive = SecurityConfig::restrictive();
    assert!(!restrictive.allow_fs);
    assert!(!restrictive.allow_network);
}

#[test]
fn test_mcp_config() {
    let config = MCPConfig::new("test-server")
        .transport(TransportConfig::stdio("node", &["server.js"]))
        .debug(true);

    assert_eq!(config.name, "test-server");
    assert!(config.debug);
}

#[test]
fn test_mcp_tool() {
    let tool = MCPTool::new("search", "Search the web").input_schema(serde_json::json!({
        "type": "object",
        "properties": {
            "query": {"type": "string"}
        }
    }));

    assert_eq!(tool.name, "search");
    assert!(tool.input_schema["properties"]["query"].is_object());
}

#[test]
fn test_mcp_call() {
    let call = MCPCall::new("search", serde_json::json!({"query": "test"}));
    assert_eq!(call.name, "search");
    assert!(!call.id.is_empty());
}

#[test]
fn test_mcp_content() {
    let text = MCPContent::text("Hello");
    match text {
        MCPContent::Text { text } => assert_eq!(text, "Hello"),
        _ => panic!("Expected text content"),
    }
}

#[test]
fn test_mcp_builder() {
    let mcp = MCP::new()
        .name("test")
        .server("npx", &["-y", "@test/server"])
        .build()
        .unwrap();

    assert_eq!(mcp.config.name, "test");
    assert_eq!(mcp.status(), ConnectionStatus::Disconnected);
}

#[test]
fn test_mcp_server() {
    let mut server = MCPServer::new("test-server");
    server.register_tool(MCPTool::new("tool1", "Description"));
    server.register_resource(MCPResource::new("file://test", "test"));

    assert_eq!(server.tools().len(), 1);
    assert_eq!(server.resources().len(), 1);
    assert!(!server.is_running());
}

const MOCK: &str = "PRAISONAI_MCP_MOCK";

/// Not a test of its own: the server the tests below start.
///
/// `PRAISONAI_MCP_MOCK` selects what is special about it.
#[test]
fn mock_server_process() {
    let Ok(mode) = std::env::var(MOCK) else {
        return;
    };
    let send = |message: Value| {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{message}").unwrap();
        out.flush().unwrap();
    };
    let answer = |id: &Value, result: Value| {
        send(json!({"jsonrpc": "2.0", "id": id, "result": result}));
    };
    let text = |s: &str| json!({"content": [{"type": "text", "text": s}]});

    if mode == "stderr" {
        // More than a pipe holds.
        for _ in 0..4000 {
            eprintln!("{}", "noise ".repeat(20));
        }
    }
    if mode == "late" {
        std::thread::sleep(Duration::from_millis(1500));
    }
    let mut held = Vec::new();
    let mut cancelled = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let message: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let (id, params) = (&message["id"], &message["params"]);
        let stateless = matches!(mode.as_str(), "stateless" | "late" | "input");
        if stateless && message["method"] != "initialize" {
            let meta = &params["_meta"];
            assert_eq!(
                meta["io.modelcontextprotocol/protocolVersion"],
                "2026-07-28"
            );
            assert!(meta["io.modelcontextprotocol/clientInfo"]["name"].is_string());
            assert!(meta["io.modelcontextprotocol/clientCapabilities"].is_object());
        }
        match message["method"].as_str() {
            Some("server/discover") => match mode.as_str() {
                "mute" | "silent" => {}
                "strict" => std::process::exit(4),
                "stateless" | "late" | "input" => answer(
                    id,
                    json!({"resultType": "complete", "supportedVersions": ["2026-07-28"],
                           "capabilities": {"tools": {}}, "ttlMs": 0, "cacheScope": "private"}),
                ),
                "newest" => send(json!({"jsonrpc": "2.0", "id": id,
                    "error": {"code": -32022, "message": "Unsupported protocol version",
                              "data": {"supported": ["2999-01-01"]}}})),
                "newest and old" => answer(
                    id,
                    json!({"supportedVersions": ["2999-01-01", "2025-06-18"], "capabilities": {}}),
                ),
                _ => send(json!({"jsonrpc": "2.0", "id": id,
                    "error": {"code": -32601, "message": "Method not found"}})),
            },
            Some("tools/call") if mode == "input" => answer(
                id,
                json!({"resultType": "input_required", "inputRequests": {}, "content": []}),
            ),
            // Comes when this process took long to start.
            Some("initialize") if stateless => send(json!({"jsonrpc": "2.0", "id": id,
                "error": {"code": -32602, "message": "_meta is missing"}})),
            Some("initialize") if mode == "silent" => {}
            Some("initialize") if mode == "modern" => send(json!({
                "jsonrpc": "2.0", "id": id,
                "error": {"code": -32022, "message": "Unsupported protocol version",
                          "data": {"supported": ["2026-07-28"]}}
            })),
            Some("initialize") => {
                assert_eq!(params["protocolVersion"], "2025-11-25");
                assert!(params["clientInfo"]["name"].is_string());
                let version = if mode == "future" {
                    "2999-01-01"
                } else {
                    "2025-06-18"
                };
                let capabilities = match mode.as_str() {
                    "bare" => json!({}),
                    _ => json!({"tools": {}, "resources": {}, "prompts": {}}),
                };
                answer(
                    id,
                    json!({
                        "protocolVersion": version,
                        "capabilities": capabilities,
                        "serverInfo": {"name": "mock", "version": "1"},
                    }),
                );
            }
            Some("notifications/initialized") => {
                println!("a banner that is not JSON");
                println!("{{\"broken\": ");
                println!("42");
                send(json!({"jsonrpc": "2.0", "method": "notifications/message", "params": {}}));
                send(json!({"jsonrpc": "2.0", "id": 999_999, "result": "nobody asked"}));
            }
            Some(_) if mode == "odd" => answer(id, json!(true)),
            Some("prompts/get") if mode == "odd items" => answer(id, json!({"messages": [true]})),
            Some("notifications/cancelled") => cancelled.push(params["requestId"].clone()),
            Some("tools/list") if mode == "loop" => {
                answer(id, json!({"tools": [], "nextCursor": "again"}));
            }
            // Pages that are fine one by one, but not together.
            Some("tools/list") if mode == "flood" => {
                let page: usize = params["cursor"].as_str().map_or(0, |c| c.parse().unwrap());
                let next = match page {
                    0..=3 => format!(r#","nextCursor":"{}""#, page + 1),
                    _ => String::new(),
                };
                // Put together by hand: serde_json takes a second in a debug build.
                let long = "x".repeat(9 << 20);
                let tool = format!(r#"{{"name":"t","description":"{long}"}}"#);
                println!(r#"{{"jsonrpc":"2.0","id":{id},"result":{{"tools":[{tool}]{next}}}}}"#);
            }
            Some("tools/list") => {
                let page: usize = params["cursor"].as_str().map_or(0, |c| c.parse().unwrap());
                let names = [["echo", "a.b"], ["a/b", "echo"]][page];
                let mut result = json!({"tools": names.map(|name| json!({
                    "name": name,
                    "inputSchema": {"type": "object", "required": ["x"], "x-extra": page},
                }))});
                if page == 0 {
                    result["nextCursor"] = json!("1");
                }
                answer(id, result);
            }
            Some("resources/list") => answer(
                id,
                json!({"resources": [
                    {"uri": "mem://a", "name": "a", "mimeType": "text/plain"}
                ]}),
            ),
            Some("resources/read") => answer(
                id,
                json!({"contents": match params["uri"].as_str() {
                    Some("mem://a") => json!([{"uri": "mem://a", "text": "alpha"}]),
                    _ => json!([{"uri": "mem://1", "text": "1"}, {"uri": "mem://2", "blob": "AA=="}]),
                }}),
            ),
            Some("prompts/list") => answer(
                id,
                json!({"prompts": [
                    {"name": "greet", "arguments": [{"name": "who", "required": true}]}
                ]}),
            ),
            Some("prompts/get") => answer(
                id,
                json!({"messages": [
                    {"role": "user", "content": {"type": "text",
                        "text": format!("Hello {}", params["arguments"]["who"].as_str().unwrap())}}
                ]}),
            ),
            Some("tools/call") => match params["name"].as_str().unwrap() {
                "echo" => answer(id, text(&params["arguments"].to_string())),
                "fail" => {
                    let mut result = text("disk is full");
                    result["isError"] = json!(true);
                    answer(id, result);
                }
                "crash" => std::process::exit(3),
                "hang" => {}
                "cancelled" => answer(id, text(&json!(cancelled).to_string())),
                "env" => {
                    let mut names: Vec<_> = std::env::vars().map(|(name, _)| name).collect();
                    names.sort();
                    answer(id, text(&names.join(" ")));
                }
                // Answers three calls in reverse order.
                "hold" => {
                    held.push((id.clone(), params["arguments"]["n"].clone()));
                    if held.len() == 3 {
                        for (id, n) in held.drain(..).rev() {
                            answer(&id, text(&n.to_string()));
                        }
                    }
                }
                // Asks the client first; the answers arrive as responses below.
                "ask" => {
                    send(json!({"jsonrpc": "2.0", "id": "p", "method": "ping"}));
                    send(json!({"jsonrpc": "2.0", "id": "r", "method": "roots/list"}));
                    held.push((id.clone(), Value::Null));
                }
                _ => send(json!({"jsonrpc": "2.0", "id": id,
                    "error": {"code": -32602, "message": "Unknown tool"}})),
            },
            None if message["id"] == "p" => assert_eq!(message["result"], json!({})),
            None if message["id"] == "r" => {
                assert_eq!(message["error"]["code"], -32601);
                let (id, _) = held.pop().unwrap();
                answer(&id, text("both answered"));
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}

fn mock_transport(mode: &str) -> TransportConfig {
    let program = std::env::current_exe().unwrap();
    TransportConfig::stdio(
        program.to_str().unwrap(),
        &["--exact", "mcp::tests::mock_server_process", "--nocapture"],
    )
    .env(MOCK, mode)
    .timeout(20)
}

async fn connect_mock(mode: &str) -> MCP {
    let mut mcp = MCP::new()
        .name("mock")
        .transport(mock_transport(mode))
        .build()
        .unwrap();
    mcp.connect().await.unwrap();
    mcp
}

async fn call(mcp: &MCP, name: &str, arguments: Value) -> Result<String> {
    let result = mcp.call_tool(MCPCall::new(name, arguments)).await?;
    assert!(!result.is_error);
    Ok(result.text())
}

#[tokio::test]
async fn test_mcp_connect() {
    let mut mcp = connect_mock("normal").await;
    assert!(mcp.is_connected());
    let tools = mcp.tools().await.unwrap();

    mcp.disconnect().await.unwrap();
    assert!(!mcp.is_connected());
    assert!(mcp.list_tools().await.is_err());
    let error = tools[0].execute(json!({})).await.unwrap_err();
    assert!(error.to_string().contains("not connected"), "{error}");
}

#[tokio::test]
async fn test_mcp_call_tool() {
    let mcp = connect_mock("normal").await;
    let sent = MCPCall::new("echo", json!({"x": 1}));
    let id = sent.id.clone();
    let result = mcp.call_tool(sent).await.unwrap();
    assert_eq!(result.id, id);
    assert_eq!(result.text(), r#"{"x":1}"#);

    let error = call(&mcp, "nope", json!({})).await.unwrap_err();
    assert!(error.to_string().contains("Unknown tool"), "{error}");
    assert!(call(&mcp, "echo", json!([1])).await.is_err());
}

/// Valid JSON-RPC, but no MCP result.
#[tokio::test]
async fn answers_of_the_wrong_shape_are_errors() {
    fn unusable<T>(answer: Result<T>) {
        let error = answer.err().unwrap();
        assert!(error.to_string().contains("unusable answer"), "{error}");
    }
    let mcp = connect_mock("odd").await;
    unusable(call(&mcp, "echo", json!({})).await);
    unusable(mcp.list_tools().await);
    unusable(mcp.read_resource_parts("mem://a").await);
    unusable(mcp.get_prompt("greet", HashMap::new()).await);

    let mcp = connect_mock("odd items").await;
    let text = mcp.get_prompt("greet", HashMap::new()).await.unwrap();
    assert_eq!(text, "[untyped content is not supported]");
}

#[tokio::test]
async fn an_agent_calls_mcp_tools_under_its_controls() {
    use crate::hooks::{HookEvent, HookRegistry, HookResult};
    use crate::llm::{MockLlmProvider, ToolCall};

    let mcp = connect_mock("normal").await;
    let tools = mcp.tools().await.unwrap();
    let names: Vec<_> = tools.iter().map(|t| t.name().to_string()).collect();
    assert_eq!(names[0], "mock__echo");

    let llm = Arc::new(MockLlmProvider::new());
    llm.add_tool_calls(vec![
        ToolCall::new("1", names[0].as_str(), r#"{"x":1}"#),
        ToolCall::new("2", names[1].as_str(), r#"{"x":2}"#),
    ]);
    llm.add_response("");
    llm.add_response("done");
    let mut hooks = HookRegistry::new();
    hooks.add_hook_with_matcher(HookEvent::BeforeTool, names[1].as_str(), |_| {
        HookResult::deny("not this one")
    });
    let agent = crate::Agent::new()
        .llm_provider(llm.clone())
        .tools(tools)
        .hooks(Arc::new(hooks))
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();

    assert_eq!(output.content, "done");
    let calls = output.tool_calls;
    assert!(calls[0].result.success, "{calls:?}");
    let sent = llm.requests().pop().unwrap();
    assert!(sent[3].content.contains(r#"{\"x\":1}"#), "{sent:?}");
    assert!(sent[4].content.contains("not this one"), "{sent:?}");
}

#[tokio::test]
async fn connect_fails_when_there_is_no_server() {
    let mut mcp = MCP::new()
        .server("/nonexistent/mcp-server", &[])
        .build()
        .unwrap();
    let error = mcp.connect().await.unwrap_err();
    assert!(error.to_string().contains("could not start"), "{error}");
    assert_eq!(mcp.status(), ConnectionStatus::Error);

    // No command at all, and a program that is not an MCP server.
    assert!(MCP::new().build().unwrap().connect().await.is_err());
    let program = std::env::current_exe().unwrap();
    let mut mcp = MCP::new()
        .server(program.to_str().unwrap(), &["--list"])
        .build()
        .unwrap();
    let error = mcp.connect().await.unwrap_err();
    assert!(error.to_string().contains("process ended"), "{error}");
}

#[tokio::test]
async fn unsupported_transports_and_versions_say_so() {
    let sse = TransportConfig {
        transport_type: TransportType::Sse,
        ..TransportConfig::http("http://127.0.0.1:1")
    };
    for transport in [
        sse,
        TransportConfig::websocket("ws://127.0.0.1:1"),
        mock_transport("future"),
        mock_transport("modern"),
    ] {
        let mut mcp = MCP::new().transport(transport).build().unwrap();
        let error = mcp.connect().await.unwrap_err().to_string();
        assert!(error.contains("Not supported"), "{error}");
    }
    assert!(serde_json::from_str::<TransportType>("\"carrier_pigeon\"").is_err());
}

#[tokio::test]
async fn lists_follow_pages_and_capabilities() {
    let mcp = connect_mock("normal").await;
    let tools = mcp.list_tools().await.unwrap();
    let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["echo", "a.b", "a/b", "echo"]);

    let resources = mcp.list_resources().await.unwrap();
    assert_eq!(resources[0].mime_type.as_deref(), Some("text/plain"));
    let prompts = mcp.list_prompts().await.unwrap();
    assert!(prompts[0].arguments[0].required);

    match mcp.read_resource("mem://a").await.unwrap() {
        MCPContent::Resource { uri, text } => {
            assert_eq!((uri.as_str(), text.as_deref()), ("mem://a", Some("alpha")));
        }
        other => panic!("{other:?}"),
    }
    assert!(mcp.read_resource("mem://many").await.is_err());
    assert_eq!(
        mcp.read_resource_parts("mem://many").await.unwrap().len(),
        2
    );
    let args = HashMap::from([("who".to_string(), "Ada".to_string())]);
    assert_eq!(mcp.get_prompt("greet", args).await.unwrap(), "Hello Ada");

    // A server with no capabilities is never asked.
    let bare = connect_mock("bare").await;
    assert!(bare.list_tools().await.unwrap().is_empty());
    assert!(bare.list_prompts().await.unwrap().is_empty());
    let error = call(&bare, "echo", json!({})).await.unwrap_err();
    assert!(error.to_string().contains("offers no tools"), "{error}");

    let error = connect_mock("loop").await.list_tools().await.unwrap_err();
    assert!(error.to_string().contains("repeats a page"), "{error}");
}

#[tokio::test]
async fn all_pages_together_are_limited_in_size() {
    let mcp = connect_mock("flood").await;
    let error = mcp.list_tools().await.unwrap_err();
    assert!(error.to_string().contains("larger than"), "{error}");
}

#[tokio::test]
async fn tools_work_in_a_registry_and_outlive_the_client() {
    let mcp = connect_mock("normal").await;
    let tools = mcp.tools().await.unwrap();
    drop(mcp);
    // "echo" is listed twice and kept once; "a.b" and "a/b" stay apart.
    assert_eq!(tools.len(), 3);
    assert_eq!(tools[0].name(), "mock__echo");
    assert_eq!(tools[0].parameters_schema()["x-extra"], 0);
    assert_ne!(tools[1].name(), tools[2].name());

    let mut registry = ToolRegistry::new();
    tools.into_iter().for_each(|tool| registry.register(tool));
    let result = registry
        .execute("mock__echo", json!({"x": 2}))
        .await
        .unwrap();
    assert!(result.success);
    assert_eq!(result.value, json!(r#"{"x":2}"#));
}

#[tokio::test]
async fn different_tools_never_share_a_name() {
    let mcp = connect_mock("normal").await;
    let wrap = |names: [&str; 2]| {
        let tools = names.map(|name| MCPTool::new(name, "")).to_vec();
        MCPRemoteTool::wrap_all("s", tools, mcp.link().unwrap())
    };
    // The second is what the first is changed to.
    let error = wrap(["a.b", "a_b_f1247347"]).unwrap_err().to_string();
    assert!(
        error.contains("\"a.b\"") && error.contains("\"a_b_f1247347\""),
        "{error}"
    );
    assert_eq!(wrap(["a.b", "a.b"]).unwrap().len(), 1);
}

#[tokio::test]
async fn is_error_becomes_a_failed_tool_result() {
    let mcp = connect_mock("normal").await;
    let result = mcp
        .call_tool(MCPCall::new("fail", json!({})))
        .await
        .unwrap();
    assert!(result.is_error);

    let link = mcp.link().unwrap();
    let tool = MCPRemoteTool::wrap_all("s", vec![MCPTool::new("fail", "")], link)
        .unwrap()
        .remove(0);
    let mut registry = ToolRegistry::new();
    registry.register(tool);
    let result = registry.execute("s__fail", json!({})).await.unwrap();
    assert!(!result.success);
    assert!(result.error.unwrap().contains("disk is full"));
}

#[tokio::test]
async fn concurrent_calls_get_their_own_answers() {
    let mcp = connect_mock("normal").await;
    let (a, b, c) = tokio::join!(
        call(&mcp, "hold", json!({"n": 1})),
        call(&mcp, "hold", json!({"n": 2})),
        call(&mcp, "hold", json!({"n": 3})),
    );
    assert_eq!([a.unwrap(), b.unwrap(), c.unwrap()], ["1", "2", "3"]);
}

#[tokio::test]
async fn server_requests_are_answered() {
    let mcp = connect_mock("normal").await;
    assert_eq!(call(&mcp, "ask", json!({})).await.unwrap(), "both answered");
}

#[tokio::test]
async fn chatty_stderr_does_not_block_the_server() {
    let mcp = connect_mock("stderr").await;
    assert_eq!(call(&mcp, "echo", json!({})).await.unwrap(), "{}");
}

#[tokio::test]
async fn crash_fails_all_pending_calls_then_reconnects() {
    let mcp = connect_mock("normal").await;
    let start = Instant::now();
    let (waiting, crashed) = tokio::join!(
        call(&mcp, "hang", json!({})),
        call(&mcp, "crash", json!({})),
    );
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "waited for the timeout"
    );
    for error in [waiting.unwrap_err(), crashed.unwrap_err()] {
        let error = error.to_string();
        assert!(
            error.contains("process ended") && error.contains('3'),
            "{error}"
        );
    }
    assert_eq!(mcp.status(), ConnectionStatus::Error);

    assert_eq!(call(&mcp, "echo", json!({})).await.unwrap(), "{}");
    assert!(mcp.is_connected());
}

#[tokio::test]
async fn stdio_client_finds_out_what_the_server_speaks() {
    // A new server, also one that takes its time to start; an old one that
    // answers the question with an error (as "normal" does), ignores it, or ends;
    // and one whose only common revision is an old one.
    for (mode, stateless) in [
        ("stateless", true),
        ("late", true),
        ("normal", false),
        ("mute", false),
        ("strict", false),
        ("newest and old", false),
    ] {
        let config = MCPConfig::new("mock").transport(mock_transport(mode));
        let session = session::Session::open(&config).await.unwrap();
        assert_eq!(session.is_stateless(), stateless, "{mode}");
        let tools: Vec<MCPTool> = session.list("tools").await.unwrap();
        assert_eq!(tools.len(), 4, "{mode}");
        let echo = json!({"name": "echo", "arguments": {"x": 1}});
        let answer = session.request("tools/call", echo).await.unwrap();
        assert_eq!(answer["content"][0]["text"], r#"{"x":1}"#, "{mode}");
        session.close().await;
    }

    let mut mcp = MCP::new()
        .transport(mock_transport("newest"))
        .build()
        .unwrap();
    let error = mcp.connect().await.unwrap_err().to_string();
    assert!(error.contains("2999-01-01"), "{error}");
}

/// A new server that needs long for its first answer, as one that has to be
/// woken up over HTTP. It gets `initialize` first, and refuses or ignores it.
struct SlowServer {
    asked: tokio::sync::Notify,
    refuses: bool,
    /// Whether it answers the question about the revision at all
    answers: bool,
}

#[async_trait::async_trait]
impl session::Connection for SlowServer {
    async fn request(&self, _: u64, method: &str, _: Value) -> session::CallResult<Value> {
        if method == "initialize" {
            self.asked.notify_one();
            if self.refuses {
                return Err(Error::tool("refused").into());
            }
            std::future::pending::<()>().await;
        }
        self.asked.notified().await;
        if !self.answers {
            std::future::pending::<()>().await;
        }
        tokio::time::sleep(Duration::from_millis(1200)).await;
        Ok(json!({"supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}))
    }
    async fn notify(&self, _: Value) -> Result<()> {
        Ok(())
    }
    fn notify_detached(&self, _: Value) {}
    fn closed(&self) -> Option<String> {
        None
    }
    async fn close(&self) {}
}

#[tokio::test]
async fn a_late_answer_about_the_revision_counts() {
    let connect = |refuses, answers| {
        let server = Arc::new(SlowServer {
            asked: tokio::sync::Notify::new(),
            refuses,
            answers,
        });
        session::Session::agree(server, Duration::from_secs(600))
    };
    let all = async {
        tokio::join!(
            connect(true, true),
            connect(false, true),
            connect(true, false)
        )
    };
    // Long before the request would time out.
    let (refused, ignored, never) = tokio::time::timeout(Duration::from_secs(60), all)
        .await
        .unwrap();
    let error = never.err().unwrap().to_string();
    assert!(error.contains("refused"), "{error}");
    for session in [refused.unwrap(), ignored.unwrap()] {
        assert!(session.is_stateless());
        assert!(session.offers("tools"));
    }
}

/// The result has content, but it is not the answer yet.
#[tokio::test]
async fn a_request_for_more_input_is_not_taken_for_the_answer() {
    let mcp = connect_mock("input").await;
    let error = call(&mcp, "echo", json!({})).await.unwrap_err().to_string();
    assert!(error.contains("asks for more input"), "{error}");
}

#[tokio::test]
async fn no_reconnect_when_switched_off() {
    let mut config = MCPConfig::new("mock").transport(mock_transport("normal"));
    config.auto_reconnect = false;
    let mut mcp = MCP::new().config(config).build().unwrap();
    mcp.connect().await.unwrap();
    call(&mcp, "crash", json!({})).await.unwrap_err();
    let error = call(&mcp, "echo", json!({})).await.unwrap_err();
    assert!(error.to_string().contains("connection lost"), "{error}");
    mcp.connect().await.unwrap();
    call(&mcp, "echo", json!({})).await.unwrap();
}

#[tokio::test]
async fn timeouts_end_the_wait_and_cancel_the_request() {
    let mut silent = MCP::new()
        .transport(mock_transport("silent").timeout(1))
        .build()
        .unwrap();
    // Long enough to start the process on a busy machine.
    let mut mcp = MCP::new()
        .transport(mock_transport("normal").timeout(3))
        .build()
        .unwrap();
    mcp.connect().await.unwrap();
    // Both only wait, so they do it at the same time.
    let (connected, hung) = tokio::join!(silent.connect(), call(&mcp, "hang", json!({})));
    for error in [connected.unwrap_err(), hung.unwrap_err()] {
        assert!(error.to_string().contains("timed out"), "{error}");
    }
    // The connection survives, and the server heard about it. The caller
    // giving up counts too.
    let given_up = tokio::time::timeout(Duration::from_millis(50), call(&mcp, "hang", json!({})));
    assert!(given_up.await.is_err());
    let cancelled = call(&mcp, "cancelled", json!({})).await.unwrap();
    assert_eq!(cancelled, "[3,4]");

    let zero = TransportConfig::stdio("x", &[]).timeout(0);
    let mut mcp = MCP::new().transport(zero).build().unwrap();
    assert!(matches!(
        mcp.connect().await.unwrap_err(),
        Error::WithContext { source, .. } if matches!(*source, Error::Config(_))
    ));
}

#[tokio::test]
async fn child_gets_only_the_configured_environment() {
    // Cargo sets this for the test process, so it stands for "our environment".
    assert!(std::env::var("CARGO_MANIFEST_DIR").is_ok());

    let mcp = connect_mock("normal").await;
    let env = call(&mcp, "env", json!({})).await.unwrap();
    let env: Vec<_> = env.split(' ').collect();
    assert!(env.contains(&MOCK) && env.contains(&"PATH"), "{env:?}");
    assert!(!env.contains(&"CARGO_MANIFEST_DIR"), "{env:?}");

    let mut mcp = MCP::new()
        .transport(mock_transport("normal"))
        .security(SecurityConfig::restrictive().allow_env(true))
        .build()
        .unwrap();
    mcp.connect().await.unwrap();
    let env = call(&mcp, "env", json!({})).await.unwrap();
    assert!(env.contains("CARGO_MANIFEST_DIR"), "{env}");
}

#[tokio::test]
async fn unenforceable_limits_on_a_child_are_refused() {
    let mut mcp = MCP::new()
        .transport(mock_transport("normal"))
        .security(
            SecurityConfig::default()
                .allow_fs(true)
                .allowed_path("/data"),
        )
        .build()
        .unwrap();
    let error = mcp.connect().await.unwrap_err();
    assert!(error.to_string().contains("allowed_paths"), "{error}");
}

#[test]
fn debug_output_has_no_secrets() {
    let mut transport = TransportConfig::stdio("server", &["--key=SECRET"])
        .env("API_KEY", "SECRET")
        .header("Authorization", "Bearer SECRET");
    transport.url = Some("https://user:SECRET@example.com/mcp?key=SECRET".to_string());
    let mcp = MCP::new().transport(transport).build().unwrap();
    let debug = format!("{mcp:?}");
    assert!(!debug.contains("SECRET"), "{debug}");
    assert!(debug.contains("API_KEY") && debug.contains("https://example.com/mcp"));

    let secrets = ["hunter2-token".to_string(), "1".to_string()];
    assert_eq!(
        stdio::redact("line 1: token hunter2-token", &secrets),
        "line 1: token [redacted]"
    );
}

#[test]
fn host_allow_list_fails_closed() {
    let open = SecurityConfig::default().allow_network(true);
    assert!(open.check_host("example.com").is_err(), "empty list");
    let listed = open.allowed_host("Example.com").allowed_host("*.corp.net");
    for host in ["example.com", "EXAMPLE.COM.", "a.corp.net", "a.b.corp.net"] {
        assert!(listed.check_host(host).is_ok(), "{host}");
    }
    for host in [
        "example.com.evil.net",
        "evilexample.com",
        "corp.net",
        "evilcorp.net",
        ".corp.net",
    ] {
        assert!(listed.check_host(host).is_err(), "{host}");
    }
    assert!(listed
        .clone()
        .allow_network(false)
        .check_host("example.com")
        .is_err());
    assert!(SecurityConfig::permissive().check_host("anything").is_ok());
    assert!(SecurityConfig::for_url("http://[::1]:80/")
        .check_host("::1")
        .is_ok());
}

// ---------------------------------------------------------------------------
// Streamable HTTP
// ---------------------------------------------------------------------------

/// A request the mock received: method, lower-case headers, JSON body.
#[derive(Clone, Debug)]
struct Seen {
    verb: String,
    headers: HashMap<String, String>,
    body: Value,
}

fn http(status: &str, headers: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n{headers}\r\n{body}",
        body.len()
    )
}

fn http_json(body: Value) -> String {
    http(
        "200 OK",
        "content-type: application/json\r\n",
        &body.to_string(),
    )
}

fn http_events(body: &str) -> String {
    http(
        "200 OK",
        "content-type: text/event-stream; charset=utf-8\r\n",
        body,
    )
}

/// An older server: answers the handshake, and everything else with `respond`.
/// The question whether it is a new one is refused, and not listed.
async fn http_mock(
    respond: impl Fn(&Seen) -> String + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<Seen>>>) {
    http_listener(true, respond).await
}

/// Answers everything with `respond`, unless it is `old`.
async fn http_listener(
    old: bool,
    respond: impl Fn(&Seen) -> String + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<Seen>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (log, respond) = (seen.clone(), Arc::new(respond));
    tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            let (log, respond) = (log.clone(), respond.clone());
            tokio::spawn(async move {
                let mut stream = BufReader::new(stream);
                let mut line = String::new();
                stream.read_line(&mut line).await.unwrap();
                let verb = line.split(' ').next().unwrap().to_string();
                let mut headers = HashMap::new();
                loop {
                    line.clear();
                    stream.read_line(&mut line).await.unwrap();
                    let Some((name, value)) = line.trim_end().split_once(": ") else {
                        break;
                    };
                    headers.insert(name.to_lowercase(), value.to_string());
                }
                let length = headers
                    .get("content-length")
                    .map_or(0, |n| n.parse().unwrap());
                let mut body = vec![0; length];
                stream.read_exact(&mut body).await.unwrap();
                let body = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let request = Seen {
                    verb,
                    headers,
                    body,
                };
                if old && request.body["method"] == "server/discover" {
                    let refusal = http("400 Bad Request", "", "no session");
                    stream.write_all(refusal.as_bytes()).await.unwrap();
                    return;
                }
                log.lock().unwrap().push(request.clone());
                let session = log
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|r| r.body["method"] == "initialize")
                    .count();
                let answer = match request.body["method"].as_str() {
                    Some("initialize") if old => http(
                        "200 OK",
                        &format!(
                            "content-type: application/json\r\nMcp-Session-Id: s{session}\r\n"
                        ),
                        &json!({"jsonrpc": "2.0", "id": request.body["id"], "result": {
                            "protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                            "serverInfo": {"name": "h", "version": "1"}}})
                        .to_string(),
                    ),
                    Some("notifications/initialized") if old => http("202 Accepted", "", ""),
                    _ => respond(&request),
                };
                stream.write_all(answer.as_bytes()).await.unwrap();
                let _ = stream.shutdown().await;
            });
        }
    });
    (url, seen)
}

fn text_answer(id: &Value, text: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": text}]}})
}

async fn connect_http(url: &str) -> MCP {
    let transport = TransportConfig::http(url)
        .header("Authorization", "Bearer SECRET")
        .timeout(5);
    let mut mcp = MCP::new().name("web").transport(transport).build().unwrap();
    mcp.connect().await.unwrap();
    mcp
}

#[tokio::test]
async fn http_sends_the_required_headers_and_ends_the_session() {
    let (url, seen) = http_mock(|r| match r.verb.as_str() {
        "DELETE" => http("405 Method Not Allowed", "", ""),
        _ => http_json(text_answer(&r.body["id"], "ok")),
    })
    .await;
    let mut mcp = connect_http(&url).await;
    assert_eq!(call(&mcp, "t", json!({})).await.unwrap(), "ok");
    mcp.disconnect().await.unwrap();

    let seen = seen.lock().unwrap();
    let verbs: Vec<_> = seen.iter().map(|r| r.verb.as_str()).collect();
    assert_eq!(verbs, ["POST", "POST", "POST", "DELETE"]);
    assert!(!seen[0].headers.contains_key("mcp-session-id"));
    for request in seen.iter() {
        assert_eq!(request.headers["authorization"], "Bearer SECRET");
    }
    for request in &seen[..3] {
        assert_eq!(
            request.headers["accept"],
            "application/json, text/event-stream"
        );
        assert_eq!(request.headers["content-type"], "application/json");
    }
    for request in &seen[1..] {
        assert_eq!(request.headers["mcp-session-id"], "s1");
        assert_eq!(request.headers["mcp-protocol-version"], "2025-06-18");
    }
}

#[tokio::test]
async fn http_event_stream_with_ping_and_resume() {
    let id = Arc::new(Mutex::new(Value::Null));
    let (url, seen) = http_mock(move |r| match (r.verb.as_str(), &r.body["method"]) {
        // Cut before the answer, after asking something.
        ("POST", Value::String(_)) => {
            *id.lock().unwrap() = r.body["id"].clone();
            http_events(
                "id: e1\nretry: 50\ndata: {\"jsonrpc\":\"2.0\",\"id\":\"p\",\"method\":\"ping\"}\n\n",
            )
        }
        ("GET", _) => http_events(&format!(
            "data: {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}}\n\ndata: {}\n\n",
            text_answer(&id.lock().unwrap(), "resumed")
        )),
        _ => http("202 Accepted", "", ""),
    })
    .await;
    let mcp = connect_http(&url).await;
    assert_eq!(call(&mcp, "t", json!({})).await.unwrap(), "resumed");

    let seen = seen.lock().unwrap();
    assert_eq!(
        seen[3].body,
        json!({"jsonrpc": "2.0", "id": "p", "result": {}})
    );
    assert_eq!(seen[4].headers["last-event-id"], "e1");
    assert_eq!(seen[4].headers["accept"], "text/event-stream");
}

#[tokio::test]
async fn http_empty_event_id_ends_resuming() {
    let (url, seen) = http_mock(|r| match r.verb.as_str() {
        "POST" => http_events("id: e1\nretry: 50\ndata:\n\n"),
        // No id keeps the place, an empty one takes it back.
        _ if r.headers["last-event-id"] == "e1" => http_events("retry: 50\ndata:\n\nid:\n\n"),
        _ => http("400 Bad Request", "", ""),
    })
    .await;
    let mcp = connect_http(&url).await;
    let error = call(&mcp, "t", json!({})).await.unwrap_err().to_string();
    assert!(error.contains("ended before the answer"), "{error}");
    let resumed = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.verb == "GET")
        .count();
    assert_eq!(resumed, 1);
}

#[tokio::test]
async fn http_stream_without_ids_keeps_the_place() {
    let resumed = std::sync::atomic::AtomicUsize::new(0);
    let (url, seen) = http_mock(move |r| match r.verb.as_str() {
        "POST" => http_events("id: e1\nretry: 50\ndata:\n\n"),
        _ if resumed.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 => {
            http_events("retry: 50\ndata:\n\n")
        }
        _ => http("400 Bad Request", "", ""),
    })
    .await;
    let mcp = connect_http(&url).await;
    call(&mcp, "t", json!({})).await.unwrap_err();
    let seen = seen.lock().unwrap();
    let places: Vec<_> = seen
        .iter()
        .filter(|r| r.verb == "GET")
        .map(|r| r.headers["last-event-id"].as_str())
        .collect();
    assert_eq!(places, ["e1", "e1"]);
}

#[tokio::test]
async fn http_session_that_expires_while_resuming_is_noticed_without_a_replay() {
    let (url, seen) = http_mock(|r| match (r.verb.as_str(), &*r.headers["mcp-session-id"]) {
        ("GET", _) => http("404 Not Found", "", ""),
        (_, "s1") => http_events("id: e1\nretry: 50\ndata:\n\n"),
        _ => http_json(text_answer(&r.body["id"], "new session")),
    })
    .await;
    let calls = || {
        let seen = seen.lock().unwrap();
        let sessions = seen
            .iter()
            .filter(|r| r.body["method"] == "tools/call")
            .map(|r| r.headers["mcp-session-id"].clone());
        sessions.collect::<Vec<_>>()
    };
    let mcp = connect_http(&url).await;
    let error = call(&mcp, "t", json!({})).await.unwrap_err().to_string();
    assert!(error.contains("ended the session"), "{error}");
    assert_eq!(mcp.status(), ConnectionStatus::Error);
    assert_eq!(calls(), ["s1"], "the tool may have run already");

    assert_eq!(call(&mcp, "t", json!({})).await.unwrap(), "new session");
    assert_eq!(calls(), ["s1", "s2"]);
}

#[tokio::test]
async fn http_expired_session_is_replaced_and_the_call_repeated() {
    let (url, seen) = http_mock(|r| match r.headers["mcp-session-id"].as_str() {
        "s1" => http("404 Not Found", "", ""),
        _ => http_json(text_answer(&r.body["id"], "again")),
    })
    .await;
    let mcp = connect_http(&url).await;
    assert_eq!(call(&mcp, "t", json!({})).await.unwrap(), "again");
    let calls = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.body["method"] == "tools/call")
        .count();
    assert_eq!(calls, 2);
}

#[tokio::test]
async fn http_failures_are_errors_without_secrets() {
    let cases = [
        (
            http("401 Unauthorized", "", "Bearer SECRET"),
            "authorization",
        ),
        (
            http("302 Found", "location: http://127.0.0.1:1/\r\n", ""),
            "redirects",
        ),
        (
            http("200 OK", "content-type: text/html\r\n", "<html>"),
            "neither JSON",
        ),
        (
            http("200 OK", "content-type: application/json\r\n", "{oops"),
            "unusable",
        ),
        (http_events("data: {}\n\n"), "stream ended"),
        (
            http(
                "400 Bad Request",
                "",
                r#"{"jsonrpc":"2.0","error":{"code":-32600,"message":"bad thing"}}"#,
            ),
            "bad thing",
        ),
    ];
    for (response, expected) in cases {
        let (url, _) = http_mock(move |_| response.clone()).await;
        let mcp = connect_http(&url).await;
        let error = call(&mcp, "t", json!({})).await.unwrap_err().to_string();
        assert!(error.contains(expected), "{expected}: {error}");
        assert!(!error.contains("SECRET"), "{error}");
    }

    // Nothing listens here.
    let mut mcp = MCP::new()
        .http("http://127.0.0.1:1/?key=SECRET")
        .build()
        .unwrap();
    let error = format!("{:?}", mcp.connect().await.unwrap_err());
    assert!(!error.contains("SECRET"), "{error}");
}

/// A new server with two tools, one of which no client may use.
fn stateless_answer(request: &Seen) -> String {
    let meta = &request.body["params"]["_meta"];
    let version = &meta["io.modelcontextprotocol/protocolVersion"];
    assert_eq!(request.headers["mcp-protocol-version"], *version);
    assert_eq!(request.headers["mcp-method"], request.body["method"]);
    assert!(!request.headers.contains_key("mcp-session-id"));
    let id = &request.body["id"];
    let result = match request.body["method"].as_str().unwrap() {
        "server/discover" => json!({"supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {}, "resources": {}}}),
        "tools/list" => json!({"tools": [
            {"name": "query", "inputSchema": {"type": "object", "properties": {
                "region": {"type": "string", "x-mcp-header": "Region"},
                "sql": {"type": "string"}}}},
            {"name": "broken", "inputSchema": {"type": "object", "properties": {
                "x": {"type": "number", "x-mcp-header": "X"}}}},
        ]}),
        "resources/read" => json!({"contents": [{"uri": "mem://ä", "text": "text"}]}),
        "tools/call" => {
            let region = request.body["params"]["arguments"]["region"].as_str();
            if request.headers.get("mcp-param-region").map(String::as_str) != region {
                let error = json!({"jsonrpc": "2.0", "id": id,
                    "error": {"code": -32020, "message": "Header mismatch"}});
                return http("400 Bad Request", "", &error.to_string());
            }
            return http_json(text_answer(id, "rows"));
        }
        other => panic!("unexpected {other}"),
    };
    http_json(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

#[tokio::test]
async fn http_client_speaks_the_stateless_revision() {
    let (url, seen) = http_listener(false, stateless_answer).await;
    let mut mcp = connect_http(&url).await;
    // The server refuses the first try. The tool list then says what it needs.
    let arguments = json!({"region": "eu", "sql": "select 1"});
    for _ in 0..2 {
        assert_eq!(
            call(&mcp, "query", arguments.clone()).await.unwrap(),
            "rows"
        );
    }
    let tools = mcp.list_tools().await.unwrap();
    assert_eq!(tools.len(), 1, "{tools:?}");
    mcp.read_resource("mem://ä").await.unwrap();
    mcp.disconnect().await.unwrap();

    let seen = seen.lock().unwrap();
    let methods: Vec<_> = seen
        .iter()
        .map(|r| r.body["method"].as_str().unwrap())
        .collect();
    assert_eq!(
        methods,
        [
            "server/discover",
            "tools/call",
            "tools/list",
            "tools/call",
            "tools/call",
            "tools/list",
            "resources/read",
        ]
    );
    assert_eq!(seen[3].headers["mcp-name"], "query");
    assert_eq!(seen[6].headers["mcp-name"], "=?base64?bWVtOi8vw6Q=?=");
    let ids: std::collections::HashSet<_> = seen.iter().map(|r| r.body["id"].as_u64()).collect();
    assert_eq!(ids.len(), seen.len(), "every request has its own id");
    for request in seen.iter() {
        assert_eq!(request.headers["authorization"], "Bearer SECRET");
    }
}

/// The server refuses a call, and then does not say which headers it wants.
#[tokio::test]
async fn http_refusal_is_named_when_the_tool_list_fails() {
    let (url, _) = http_listener(false, |r| match r.body["method"].as_str() {
        Some("tools/list") => http("500 Internal Server Error", "", ""),
        _ => stateless_answer(r),
    })
    .await;
    let mcp = connect_http(&url).await;
    let arguments = json!({"region": "eu", "sql": "select 1"});
    let error = call(&mcp, "query", arguments)
        .await
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Header mismatch") && error.contains("500"),
        "{error}"
    );
}

/// Neither resumed nor repeated: the tool may have run.
#[tokio::test]
async fn http_stateless_stream_that_breaks_is_an_error() {
    let (url, seen) = http_listener(false, |r| match r.body["method"].as_str() {
        Some("tools/call") => http_events("id: e1\nretry: 50\ndata:\n\n"),
        _ => stateless_answer(r),
    })
    .await;
    let mcp = connect_http(&url).await;
    let error = call(&mcp, "t", json!({})).await.unwrap_err().to_string();
    assert!(error.contains("ended before the answer"), "{error}");
    assert_eq!(seen.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn http_server_without_a_common_revision_is_unsupported() {
    let (url, seen) = http_listener(false, |r| {
        let error = json!({"jsonrpc": "2.0", "id": r.body["id"],
            "error": {"code": -32022, "message": "Unsupported protocol version",
                      "data": {"supported": ["2999-01-01"]}}});
        http("400 Bad Request", "", &error.to_string())
    })
    .await;
    let mut mcp = MCP::new().http(&url).build().unwrap();
    let error = mcp.connect().await.unwrap_err().to_string();
    assert!(error.contains("2999-01-01"), "{error}");
    assert_eq!(seen.lock().unwrap().len(), 1, "no initialize");
}

#[tokio::test]
async fn http_needs_permission_and_a_valid_url() {
    let (url, seen) = http_mock(|_| String::new()).await;
    let mut denied = MCP::new()
        .security(SecurityConfig::restrictive())
        .http(&url)
        .build()
        .unwrap();
    let error = denied.connect().await.unwrap_err();
    assert!(error.to_string().contains("does not allow"), "{error}");
    assert!(seen.lock().unwrap().is_empty());

    for url in ["", "not a url", "file:///etc/passwd"] {
        let mut mcp = MCP::new().http(url).build().unwrap();
        assert!(mcp.connect().await.is_err(), "{url}");
    }
    let transport = TransportConfig::http(url).header("X-Key", "SECRET\nX: y");
    let mut mcp = MCP::new().transport(transport).build().unwrap();
    let error = mcp.connect().await.unwrap_err().to_string();
    assert!(
        error.contains("X-Key") && !error.contains("SECRET"),
        "{error}"
    );
}

#[tokio::test]
async fn http_event_stream_flushes_final_event_on_eof() {
    let (url, _) = http_mock(|r| {
        let answer = text_answer(&r.body["id"], "from-eof");
        http_events(&format!("data: {answer}"))
    })
    .await;
    let mcp = connect_http(&url).await;
    assert_eq!(call(&mcp, "t", json!({})).await.unwrap(), "from-eof");

    let (url, _) = http_mock(|r| {
        let answer = text_answer(&r.body["id"], "from-eof-nl");
        http_events(&format!("event: message\ndata: {answer}\n"))
    })
    .await;
    let mcp = connect_http(&url).await;
    assert_eq!(call(&mcp, "t", json!({})).await.unwrap(), "from-eof-nl");
}

#[tokio::test]
async fn http_event_stream_propagates_read_error_when_not_resumable() {
    let (url, _) = http_mock(|_| {
        concat!(
            "HTTP/1.1 200 OK\r\n",
            "content-type: text/event-stream\r\n",
            "content-length: 1000\r\n",
            "connection: close\r\n\r\n",
            ": keepalive\n\n"
        )
        .to_string()
    })
    .await;
    let mcp = connect_http(&url).await;
    let error = call(&mcp, "t", json!({})).await.unwrap_err().to_string();
    assert!(
        !error.contains("stream ended before the answer"),
        "transport error was masked as clean EOF: {error}"
    );
    assert!(
        error.contains("HTTP error"),
        "expected underlying HTTP transport error, got: {error}"
    );
}

#[tokio::test]
async fn http_stale_last_id_resume_loop_is_bounded() {
    let (url, seen) = http_mock(|r| match r.verb.as_str() {
        "POST" => http_events("id: e1\nretry: 50\ndata:\n\n"),
        _ => http_events("retry: 50\n\n"),
    })
    .await;
    let transport = TransportConfig::http(&url).timeout(10);
    let mut mcp = MCP::new().name("web").transport(transport).build().unwrap();
    mcp.connect().await.unwrap();

    let start = Instant::now();
    let error = call(&mcp, "t", json!({})).await.unwrap_err().to_string();
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "resume loop should stop before the request timeout"
    );
    assert!(
        !error.contains("timed out") && error.contains("did not advance"),
        "{error}"
    );
    let gets = seen
        .lock()
        .unwrap()
        .iter()
        .filter(|r| r.verb == "GET")
        .count();
    assert_eq!(gets, 3);
}

// ---------------------------------------------------------------------------
// Server
// ---------------------------------------------------------------------------

fn test_server() -> MCPServer {
    let mut server = MCPServer::new("ours");
    let schema = json!({"type": "object"});
    server.add_tool(FunctionTool::new(
        "add",
        "Adds",
        schema.clone(),
        |args: Value| async move {
            match (args["a"].as_i64(), args["b"].as_i64()) {
                (Some(a), Some(b)) => Ok(json!(a + b)),
                _ => Err(Error::tool("a and b must be integers")),
            }
        },
    ));
    server.add_tool(FunctionTool::new("slow", "", schema.clone(), |_| async {
        tokio::time::sleep(Duration::from_secs(60)).await;
        Ok(Value::Null)
    }));
    server.add_tool(FunctionTool::new(
        "panic",
        "",
        schema,
        |args: Value| async move {
            assert!(args.is_null(), "boom");
            Ok(args)
        },
    ));
    server
}

/// Our client against our server, in memory.
#[tokio::test]
async fn client_and_server_understand_each_other() {
    let (ours, theirs) = tokio::io::duplex(1024);
    let (read, write) = tokio::io::split(theirs);
    let serving = tokio::spawn(async move { test_server().serve_on(read, write).await });
    let (read, write) = tokio::io::split(ours);
    let connection = Arc::new(stdio::StdioConnection::start(read, write, None));
    let session = session::Session::handshake(connection, Duration::from_secs(20))
        .await
        .unwrap();

    let tools: Vec<MCPTool> = session.list("tools").await.unwrap();
    let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["add", "slow", "panic"]);

    let run = |name: &str, arguments: Value| {
        session.request("tools/call", json!({"name": name, "arguments": arguments}))
    };
    let slow = run("slow", json!({}));
    let others = async {
        let sum = run("add", json!({"a": 2, "b": 3})).await.unwrap();
        assert_eq!(sum["content"][0]["text"], "5");
        assert_eq!(sum["isError"], false);
        assert_eq!(run("add", json!({})).await.unwrap()["isError"], true);
        assert_eq!(run("panic", json!({})).await.unwrap()["isError"], true);
        assert!(run("missing", json!({})).await.is_err());
        assert!(session.request("no/such", json!({})).await.is_err());
        assert_eq!(session.request("ping", json!({})).await.unwrap(), json!({}));
    };
    tokio::select! {
        _ = slow => panic!("a slow call finished first"),
        _ = others => {}
    }
    session.close().await;
    serving.await.unwrap().unwrap();
}

#[tokio::test]
async fn client_and_server_need_no_handshake() {
    let (ours, theirs) = tokio::io::duplex(1024);
    let (read, write) = tokio::io::split(theirs);
    let serving = tokio::spawn(async move { test_server().serve_on(read, write).await });
    let (read, write) = tokio::io::split(ours);
    let connection = Arc::new(stdio::StdioConnection::start(read, write, None));
    let session = session::Session::agree(connection, Duration::from_secs(20))
        .await
        .unwrap();

    assert!(session.is_stateless());
    let tools: Vec<MCPTool> = session.list("tools").await.unwrap();
    assert_eq!(tools.len(), 3);
    let add = json!({"name": "add", "arguments": {"a": 2, "b": 3}});
    let sum = session.request("tools/call", add).await.unwrap();
    assert_eq!(sum["content"][0]["text"], "5");
    session.close().await;
    serving.await.unwrap().unwrap();
}

/// Every line our server prints for this input.
async fn serve(input: &str) -> Vec<Value> {
    let (mut client, output) = tokio::io::duplex(1 << 16);
    test_server()
        .serve_on(std::io::Cursor::new(input.to_string()), output)
        .await
        .unwrap();
    let mut answers = String::new();
    client.read_to_string(&mut answers).await.unwrap();
    answers
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn initialize(version: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": 1, "method": "initialize",
           "params": {"protocolVersion": version}})
}

#[tokio::test]
async fn server_answers_batches_in_the_revision_that_has_them() {
    let add = json!({"name": "add", "arguments": {"a": 1, "b": 1}});
    let batch = json!([
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": add},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "slow"}},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 5}},
        {"jsonrpc": "2.0", "id": 6, "method": "initialize"},
        7,
    ]);
    let silent = json!([{"jsonrpc": "2.0", "method": "notifications/initialized"}]);

    let input = format!("{}\n{silent}\n{batch}\n[]\n", initialize("2025-03-26"));
    let answers = serve(&input).await;
    assert_eq!(answers.len(), 3, "{answers:?}");
    assert_eq!(answers[0]["result"]["protocolVersion"], "2025-03-26");
    // An empty batch is one error. It does not wait for the tools.
    let (batches, errors): (Vec<_>, Vec<_>) = answers[1..].iter().partition(|a| a.is_array());
    assert_eq!(errors[0]["error"]["code"], -32600);
    let batch = batches[0].as_array().unwrap();
    assert_eq!(batch.len(), 5, "{batch:?}");
    let to = |id: Value| batch.iter().find(|answer| answer["id"] == id).unwrap();
    assert_eq!(to(json!(2))["result"], json!({}));
    assert!(to(json!(3))["result"]["tools"].is_array());
    assert_eq!(to(json!(4))["result"]["content"][0]["text"], "2");
    assert_eq!(to(json!(6))["error"]["code"], -32600);
    assert_eq!(to(Value::Null)["error"]["code"], -32600);

    // Not in the others, and not before the revision is known.
    for start in [
        initialize("2025-06-18"),
        json!({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
    ] {
        let answers = serve(&format!("{start}\n{silent}\n")).await;
        assert_eq!(answers.len(), 2);
        assert_eq!(answers[1]["error"]["code"], -32600);
        assert_eq!(answers[1]["id"], Value::Null);
    }
}

#[tokio::test]
async fn server_survives_bad_input() {
    let input = concat!(
        "not json\n",
        "[]\n",
        "\n",
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":2,"method":"initialize","params":{"protocolVersion":"1.0"}}"#,
        "\n",
        r#"{"jsonrpc":"2.0","id":"x","method":"tools/call","params":{"name":"add","arguments":{"a":1,"b":1}}}"#,
    );
    let answers = serve(input).await;
    assert_eq!(answers[0]["error"]["code"], -32700);
    assert_eq!(answers[1]["error"]["code"], -32600);
    assert_eq!(answers[2]["error"]["message"], "initialize first");
    assert_eq!(answers[3]["result"]["protocolVersion"], "2025-11-25");
    // The last call still gets its answer after the input ended.
    assert_eq!(answers[4]["id"], "x");
    assert_eq!(answers[4]["result"]["content"][0]["text"], "2");
}

#[tokio::test]
async fn server_does_not_advertise_what_it_cannot_do() {
    let mut server = MCPServer::new("s");
    server.register_tool(MCPTool::new("ghost", ""));
    assert!(matches!(server.start().await, Err(Error::Unsupported(_))));
    assert!(!server.is_running());

    let mut server = MCPServer::new("s");
    server.register_resource(MCPResource::new("file://x", "x"));
    assert!(matches!(server.start().await, Err(Error::Unsupported(_))));
}

#[tokio::test]
async fn test_mcp_server_lifecycle() {
    let mut server = MCPServer::new("test");
    assert!(!server.is_running());

    server.start().await.unwrap();
    assert!(server.is_running());

    server.stop().await.unwrap();
    assert!(!server.is_running());
}

/// A request of the stateless revision, which says all about its client itself.
fn stateless(id: u64, method: &str, version: &str, mut params: Value) -> Value {
    params["_meta"] = json!({
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": {"name": "test", "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {},
    });
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

#[tokio::test]
async fn server_answers_stateless_requests_without_a_handshake() {
    let new = "2026-07-28";
    let add = json!({"name": "add", "arguments": {"a": 2, "b": 3}});
    let input = [
        stateless(1, "server/discover", new, json!({})),
        stateless(2, "tools/list", new, json!({})),
        stateless(3, "ping", new, json!({})),
        stateless(4, "server/discover", "1900-01-01", json!({})),
        json!({"jsonrpc": "2.0", "id": 5, "method": "server/discover"}),
        json!({"jsonrpc": "2.0", "id": 6, "method": "tools/list", "params": {
            "_meta": {"io.modelcontextprotocol/protocolVersion": new}}}),
        // Stateless requests are no handshake for the others.
        json!({"jsonrpc": "2.0", "id": 7, "method": "tools/list"}),
        stateless(8, "tools/list", "2025-11-25", json!({})),
        stateless(9, "tools/call", new, add),
    ];
    let input: Vec<_> = input.iter().map(Value::to_string).collect();
    let answers = serve(&input.join("\n")).await;
    assert_eq!(answers.len(), 9, "{answers:?}");

    let versions = json!([new, "2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]);
    let found = &answers[0]["result"];
    assert_eq!(found["supportedVersions"], versions);
    assert_eq!(found["capabilities"], json!({"tools": {}}));
    let listed = &answers[1]["result"];
    assert_eq!(listed["tools"].as_array().unwrap().len(), 3);
    for result in [found, listed] {
        assert_eq!(result["ttlMs"], 0);
        assert_eq!(result["cacheScope"], "private");
    }

    assert_eq!(answers[2]["error"]["code"], -32601, "ping was removed");
    let unsupported = &answers[3]["error"];
    assert_eq!(unsupported["code"], -32022);
    assert_eq!(
        unsupported["data"],
        json!({"supported": versions, "requested": "1900-01-01"})
    );
    for malformed in &answers[4..6] {
        assert_eq!(malformed["error"]["code"], -32602, "{malformed}");
    }
    for early in &answers[6..8] {
        assert_eq!(early["error"]["message"], "initialize first");
    }

    let sum = &answers[8]["result"];
    assert_eq!(sum["content"][0]["text"], "5");
    for result in [found, listed, sum] {
        assert_eq!(result["resultType"], "complete");
        assert_eq!(
            result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
            "ours"
        );
    }
}

#[tokio::test]
async fn server_speaks_both_kinds_of_revision_over_one_pipe() {
    let input = [
        initialize("2025-11-25"),
        stateless(2, "tools/list", "2026-07-28", json!({})),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 4, "method": "ping"}),
    ];
    let input: Vec<_> = input.iter().map(Value::to_string).collect();
    let answers = serve(&input.join("\n")).await;
    assert_eq!(answers[0]["result"]["protocolVersion"], "2025-11-25");
    assert_eq!(answers[1]["result"]["resultType"], "complete");
    // Exactly what clients of the older revisions got before.
    let old = answers[2]["result"].as_object().unwrap();
    assert_eq!(old.keys().collect::<Vec<_>>(), ["tools"]);
    assert_eq!(answers[3]["result"], json!({}));
}

#[tokio::test]
async fn server_add_tool_replaces_existing_tool_in_place() {
    let mut server = MCPServer::new("replace");
    let schema_v1 = json!({"type": "object", "properties": {"v": {"type": "integer"}}});
    let schema_v2 = json!({"type": "object", "properties": {"x": {"type": "string"}}});
    server.add_tool(FunctionTool::new("greet", "v1 desc", schema_v1, |_| async {
        Ok(json!("v1"))
    }));
    server.add_tool(FunctionTool::new(
        "other",
        "other desc",
        json!({"type": "object"}),
        |_| async { Ok(json!("other")) },
    ));
    server.add_tool(FunctionTool::new(
        "greet",
        "v2 desc",
        schema_v2.clone(),
        |_| async { Ok(json!("v2")) },
    ));

    assert_eq!(server.tools().len(), 2);
    assert_eq!(server.tools()[0].name, "greet");
    assert_eq!(server.tools()[0].description, "v2 desc");
    assert_eq!(server.tools()[0].input_schema, schema_v2);
    assert_eq!(server.tools()[1].name, "other");

    let input = [
        initialize("2025-11-25"),
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "greet", "arguments": {}}}),
    ]
    .iter()
    .map(Value::to_string)
    .collect::<Vec<_>>()
    .join("\n");

    let (mut client, output) = tokio::io::duplex(1 << 16);
    server
        .serve_on(std::io::Cursor::new(input), output)
        .await
        .unwrap();
    let mut raw = String::new();
    client.read_to_string(&mut raw).await.unwrap();
    let answers: Vec<Value> = raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();

    let tools = answers[1]["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0]["name"], "greet");
    assert_eq!(tools[0]["description"], "v2 desc");
    assert_eq!(answers[2]["result"]["content"][0]["text"], "v2");
}

#[tokio::test]
async fn server_rejects_oversized_batch() {
    let oversized: Vec<Value> = (0..257)
        .map(|i| json!({"jsonrpc": "2.0", "id": i + 2, "method": "ping"}))
        .collect();
    let input = format!(
        "{}\n{}\n",
        initialize("2025-03-26"),
        Value::Array(oversized)
    );
    let answers = serve(&input).await;
    assert_eq!(answers.len(), 2, "{answers:?}");
    assert_eq!(answers[1]["id"], Value::Null);
    assert_eq!(answers[1]["error"]["code"], -32600);
    assert!(
        answers[1]["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("batch exceeds maximum size"),
        "{:?}",
        answers[1]
    );
}

#[tokio::test]
async fn server_rejects_duplicate_in_flight_request_id_without_leaking_abort_handle() {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DropFlag(Arc<AtomicBool>, Arc<tokio::sync::Notify>);
    impl Drop for DropFlag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
            self.1.notify_waiters();
        }
    }

    let started = Arc::new(tokio::sync::Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let dropped_notify = Arc::new(tokio::sync::Notify::new());

    let mut server = MCPServer::new("dup-id");
    let s = started.clone();
    let d = dropped.clone();
    let dn = dropped_notify.clone();
    server.add_tool(FunctionTool::new(
        "hold",
        "Holds until cancelled",
        json!({"type": "object"}),
        move |_| {
            let s = s.clone();
            let d = d.clone();
            let dn = dn.clone();
            async move {
                let _guard = DropFlag(d, dn);
                s.notify_one();
                std::future::pending::<()>().await;
                Ok(Value::Null)
            }
        },
    ));
    server.add_tool(FunctionTool::new(
        "fast",
        "Returns immediately",
        json!({"type": "object"}),
        |_| async { Ok(json!("fast")) },
    ));

    let (client_stream, server_stream) = tokio::io::duplex(1 << 16);
    let (srv_read, srv_write) = tokio::io::split(server_stream);
    let (cli_read, mut cli_write) = tokio::io::split(client_stream);
    let mut cli_lines = BufReader::new(cli_read).lines();

    let serving = tokio::spawn(async move { server.serve_on(srv_read, srv_write).await });

    async fn write_msg(w: &mut tokio::io::WriteHalf<tokio::io::DuplexStream>, v: Value) {
        let line = format!("{v}\n");
        w.write_all(line.as_bytes()).await.unwrap();
        w.flush().await.unwrap();
    }

    write_msg(&mut cli_write, initialize("2025-11-25")).await;
    let init_resp: Value =
        serde_json::from_str(&cli_lines.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(init_resp["id"], 1);

    // Start first call with id=10.
    write_msg(
        &mut cli_write,
        json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "hold", "arguments": {}}}),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), started.notified())
        .await
        .expect("hold tool did not start");

    // Send a duplicate in-flight request with the same id=10.
    write_msg(
        &mut cli_write,
        json!({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "fast", "arguments": {}}}),
    )
    .await;
    let dup_resp: Value =
        serde_json::from_str(&cli_lines.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(dup_resp["id"], 10);
    assert_eq!(dup_resp["error"]["code"], -32600);
    assert!(
        dup_resp["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("duplicate in-flight request id"),
        "{dup_resp}"
    );
    assert!(
        !dropped.load(Ordering::SeqCst),
        "first call must still be running"
    );

    // Cancel id=10: the first call's AbortHandle must still be intact.
    write_msg(
        &mut cli_write,
        json!({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 10}}),
    )
    .await;
    tokio::time::timeout(Duration::from_secs(2), async {
        while !dropped.load(Ordering::SeqCst) {
            dropped_notify.notified().await;
        }
    })
    .await
    .expect("first call was not aborted after duplicate id rejection");

    // Server stays responsive after cancellation.
    write_msg(
        &mut cli_write,
        json!({"jsonrpc": "2.0", "id": 11, "method": "ping"}),
    )
    .await;
    let ping_resp: Value =
        serde_json::from_str(&cli_lines.next_line().await.unwrap().unwrap()).unwrap();
    assert_eq!(ping_resp["id"], 11);
    assert_eq!(ping_resp["result"], json!({}));

    drop(cli_lines);
    drop(cli_write);
    serving.await.unwrap().unwrap();
}

#[tokio::test]
async fn server_bounds_concurrent_tool_executions() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));

    let mut server = MCPServer::new("bounded");
    let a = active.clone();
    let p = peak.clone();
    server.add_tool(FunctionTool::new(
        "work",
        "Tracks concurrency",
        json!({"type": "object"}),
        move |_| {
            let a = a.clone();
            let p = p.clone();
            async move {
                let now = a.fetch_add(1, Ordering::SeqCst) + 1;
                p.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(20)).await;
                a.fetch_sub(1, Ordering::SeqCst);
                Ok(json!("ok"))
            }
        },
    ));

    let mut lines = vec![initialize("2025-11-25").to_string()];
    for i in 0..48 {
        lines.push(
            json!({"jsonrpc": "2.0", "id": i + 2, "method": "tools/call", "params": {"name": "work", "arguments": {}}})
                .to_string(),
        );
    }
    let input = lines.join("\n");
    let (mut client, output) = tokio::io::duplex(1 << 18);
    server
        .serve_on(std::io::Cursor::new(input), output)
        .await
        .unwrap();
    let mut raw = String::new();
    client.read_to_string(&mut raw).await.unwrap();
    let answers: Vec<Value> = raw
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();

    assert_eq!(answers.len(), 49);
    let max_seen = peak.load(Ordering::SeqCst);
    assert!(
        max_seen > 1 && max_seen <= 32,
        "peak concurrency was {max_seen}"
    );
}
