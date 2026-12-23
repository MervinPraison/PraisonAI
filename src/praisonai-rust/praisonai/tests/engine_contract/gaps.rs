//! Promises the engine does not keep yet. Each test fails today; move it to the
//! module it belongs to when it passes.

use praisonai::memory::{InMemoryAdapter, MemoryAdapter};
use praisonai::workflows::FlowStep;
use praisonai::{AgentFlow, Memory, MemoryConfig, Message, Parallel, ToolDefinition};

use super::support::Reply;
use super::*;

/// The tool's own description of itself is what the model sees.
#[tokio::test]
async fn a_tools_own_definition_reaches_the_model() {
    struct Custom;
    #[async_trait]
    impl Tool for Custom {
        fn name(&self) -> &str {
            "custom"
        }
        fn description(&self) -> &str {
            "short"
        }
        fn parameters_schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }
        async fn execute(&self, _: Value) -> Result<Value> {
            Ok(Value::Null)
        }
        fn definition(&self) -> ToolDefinition {
            ToolDefinition {
                name: "custom".into(),
                description: "the long version".into(),
                parameters: self.parameters_schema(),
            }
        }
    }
    let server = Server::script([Reply::text("hello")]);
    let agent = agent(&server).tool(Custom).build().unwrap();
    turn(&agent, Mode::Execute, "go").await.unwrap();
    assert_eq!(
        server.requests()[0].body["tools"][0]["function"]["description"],
        "the long version"
    );
}

/// Python: `test_tool_output_truncated`. One careless tool must not fill the
/// context window, for this call and every later turn.
#[tokio::test]
async fn huge_tool_output_is_shortened_for_the_model() {
    let server = Server::script([
        Reply::calls([("call_1", "big", "{}")]),
        Reply::text("hello"),
    ]);
    let big = tool("big", |_| async { Ok(json!("x".repeat(400_000))) });
    let agent = agent(&server).tool(big).build().unwrap();
    turn(&agent, Mode::Execute, "go").await.unwrap();
    let requests = server.requests();
    let sent = requests[1].with_role("tool")[0].len();
    assert!(
        sent < 50_000,
        "{sent} characters of tool output sent to the model"
    );
}

/// Nothing is not a result, and must not become the input of the next step.
#[tokio::test]
async fn a_parallel_step_in_which_all_fail_is_a_failure() {
    let server = Server::answering(|request| match request.with_role("system")[0] {
        "works" => Reply::text("answer"),
        _ => Reply::error("400 Bad Request", "no"),
    });
    let named = |name: &str| agent(&server).instructions(name).build().unwrap();
    let agents = ["broken one", "broken two"].map(|name| Arc::new(named(name)));
    let flow = AgentFlow::new()
        .step(FlowStep::Parallel(Parallel {
            agents: agents.to_vec(),
        }))
        .agent(named("works"));
    let result = flow.run("task").await;
    assert!(result.is_err(), "{result:?}");
    assert_eq!(server.request_count(), 2);
}

/// An adapter that can store a turn in one transaction gets the chance. Message
/// by message, a failure in the middle leaves half a turn behind.
#[tokio::test]
async fn a_turn_is_stored_as_one_unit() {
    #[derive(Default)]
    struct Transactional(InMemoryAdapter);
    #[async_trait]
    impl MemoryAdapter for Transactional {
        async fn store_short_term(&mut self, message: Message) -> Result<()> {
            panic!("stored on its own: {message:?}")
        }
        async fn store_turn(&mut self, messages: Vec<Message>) -> Result<()> {
            self.0.store_turn(messages).await
        }
        async fn search_short_term(&self, query: &str, limit: usize) -> Result<Vec<Message>> {
            self.0.search_short_term(query, limit).await
        }
        async fn get_short_term(&self) -> Result<Vec<Message>> {
            self.0.get_short_term().await
        }
        async fn clear_short_term(&mut self) -> Result<()> {
            self.0.clear_short_term().await
        }
    }
    let server = Server::script([Reply::text("hello")]);
    let memory = Memory::new(Transactional::default(), MemoryConfig::new());
    let agent = agent(&server).with_memory(memory).build().unwrap();
    turn(&agent, Mode::Execute, "go").await.unwrap();
    assert_eq!(agent.history().await.unwrap().len(), 2);
}
