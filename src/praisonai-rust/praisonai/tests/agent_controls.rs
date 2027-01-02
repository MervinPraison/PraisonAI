//! Hooks, policy, guardrails, approval and context fitting, end to end through
//! an agent with a mock model.
//!
//! In a binary of its own: no test here sets the global approval callback, so
//! "no approver" is really no approver.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use praisonai::context::{estimate_message_tokens, ContextConfig, OptimizerStrategy};
use praisonai::display::{ApprovalDecision, ApprovalRequest, Approver, RiskLevel};
use praisonai::guardrails::{
    BlocklistGuardrail, FunctionGuardrail, GuardrailAction, GuardrailChain, GuardrailConfig,
    GuardrailResult, LengthGuardrail,
};
use praisonai::hooks::{HookEvent, HookInput, HookRegistry, HookResult, MESSAGES, TOOL_RESULT};
use praisonai::llm::{LlmProvider, LlmResponse};
use praisonai::policy::{PolicyAction, PolicyEngine, PolicyRule};
use praisonai::skills::SkillProperties;
use praisonai::tools::ToolDefinition;
use praisonai::{
    Agent, AgentBuilder, AgentEvent, Error, FunctionTool, ImageInput, InMemorySessionStore,
    LlmConfig, LlmErrorKind, Memory, MemoryConfig, Message, MockLlmProvider, Role, Session, Tool,
    ToolCall,
};
use serde_json::{json, Value};

fn mock(replies: &[&str]) -> Arc<MockLlmProvider> {
    let llm = Arc::new(MockLlmProvider::new());
    for reply in replies {
        llm.add_response(*reply);
    }
    llm
}

/// A model that calls `tool` once and then answers "done".
fn calling(tool: &str, arguments: Value) -> Arc<MockLlmProvider> {
    let llm = mock(&["", "done"]);
    llm.add_tool_calls(vec![ToolCall::new("c1", tool, arguments.to_string())]);
    llm
}

fn agent(llm: &Arc<MockLlmProvider>) -> AgentBuilder {
    Agent::new().name("tester").llm_provider(llm.clone())
}

/// A tool that returns its arguments, and what it was run with.
fn echo(name: &str) -> (impl Tool + 'static, Arc<Mutex<Vec<Value>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let tool = FunctionTool::new(
        name,
        "echo",
        json!({"type": "object"}),
        move |args: Value| {
            log.lock().unwrap().push(args.clone());
            async move { Ok(args) }
        },
    );
    (tool, seen)
}

fn hook(
    event: HookEvent,
    hook: impl Fn(&HookInput) -> HookResult + Send + Sync + 'static,
) -> Arc<HookRegistry> {
    let mut registry = HookRegistry::new();
    registry.add_hook(event, hook);
    Arc::new(registry)
}

fn change(key: &str, value: Value) -> HookResult {
    HookResult::allow().with_modified_input(HashMap::from([(key.to_string(), value)]))
}

fn policy(rules: impl IntoIterator<Item = PolicyRule>) -> Arc<PolicyEngine> {
    let mut engine = PolicyEngine::new();
    for rule in rules {
        engine.try_add_rule(rule).unwrap();
    }
    Arc::new(engine)
}

fn redact(word: &str) -> PolicyRule {
    PolicyRule::new("redact")
        .keyword(word)
        .action(PolicyAction::Redact)
        .replacement("[X]")
}

fn on_failure(action: GuardrailAction) -> GuardrailConfig {
    GuardrailConfig::new().on_failure(action)
}

/// Answers every request the same way and keeps what it was asked.
#[derive(Clone)]
struct Fixed(
    ApprovalDecision,
    Arc<Mutex<Vec<(String, Value, RiskLevel)>>>,
    /// The notes of each request.
    Arc<Mutex<Vec<Vec<String>>>>,
);

impl Fixed {
    fn new(decision: ApprovalDecision) -> Self {
        Self(decision, Default::default(), Default::default())
    }
    fn asked(&self) -> Vec<(String, Value, RiskLevel)> {
        self.1.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl Approver for Fixed {
    async fn approve(&self, r: &ApprovalRequest) -> ApprovalDecision {
        assert_eq!(r.agent_name.as_deref(), Some("tester"));
        let asked = (r.tool_name.clone(), r.arguments.clone(), r.risk_level);
        self.1.lock().unwrap().push(asked);
        self.2.lock().unwrap().push(r.notes.clone());
        self.0
    }
}

/// The content of the last message the model was sent.
fn last_sent(llm: &MockLlmProvider) -> String {
    llm.requests()
        .last()
        .unwrap()
        .last()
        .unwrap()
        .content
        .clone()
}

fn as_text(messages: &[Message]) -> String {
    serde_json::to_string(messages).unwrap()
}

// --- Tool calls -------------------------------------------------------------

#[tokio::test]
async fn a_denied_call_never_runs_and_the_model_is_told() {
    let llm = calling("rm", json!({"path": "/"}));
    let (rm, seen) = echo("rm");
    let hooks = hook(HookEvent::BeforeTool, |_| HookResult::deny("too dangerous"));
    let agent = agent(&llm).tool(rm).hooks(hooks).build().unwrap();

    let output = agent.execute("clean up").await.unwrap();

    assert_eq!(output.content, "done");
    assert!(seen.lock().unwrap().is_empty());
    assert!(!output.tool_calls[0].result.success);
    assert!(last_sent(&llm).contains("too dangerous"));
}

#[tokio::test]
async fn changed_arguments_are_what_runs_and_what_is_recorded() {
    let llm = calling("send", json!({"to": "bob", "key": "s3cret"}));
    let (send, seen) = echo("send");
    let hooks = hook(HookEvent::BeforeTool, |input| {
        assert_eq!(input.session_id, "session-7");
        assert_eq!(input.agent_name.as_deref(), Some("tester"));
        change("key", json!("[hidden]"))
    });
    let agent = agent(&llm)
        .tool(send)
        .hooks(hooks)
        .session_id("session-7")
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();

    let used = json!({"to": "bob", "key": "[hidden]"});
    assert_eq!(*seen.lock().unwrap(), std::slice::from_ref(&used));
    assert_eq!(output.tool_calls[0].arguments, used);
    let history = agent.history().await.unwrap();
    let call = &history[1].tool_calls.as_ref().unwrap()[0];
    assert_eq!(
        serde_json::from_str::<Value>(call.arguments()).unwrap(),
        used
    );
    assert!(!as_text(&history).contains("s3cret"));
    assert!(!as_text(&llm.requests()[1]).contains("s3cret"));
}

#[tokio::test]
async fn results_and_error_texts_can_be_changed_or_withheld() {
    let failing = || {
        FunctionTool::new("t", "", json!({"type": "object"}), |_| async {
            Err::<Value, _>(Error::tool("bad password hunter2"))
        })
    };
    for tool_fails in [false, true] {
        for withhold in [false, true] {
            let llm = calling("t", json!({"password": "hunter2"}));
            let hooks = hook(HookEvent::AfterTool, move |input| {
                assert!(input.extra[TOOL_RESULT].to_string().contains("hunter2"));
                assert_eq!(input.error.is_some(), tool_fails);
                if withhold {
                    HookResult::deny("leak")
                } else {
                    change(TOOL_RESULT, json!("clean")).with_context("note for the model")
                }
            });
            let builder = agent(&llm).hooks(hooks);
            let builder = if tool_fails {
                builder.tool(failing())
            } else {
                builder.tool(echo("t").0)
            };
            let agent = builder.build().unwrap();
            let output = agent.execute("go").await.unwrap();

            let result = &output.tool_calls[0].result;
            assert_eq!(result.success, !tool_fails && !withhold);
            let sent = last_sent(&llm);
            assert!(!format!("{result:?}{sent}").contains("hunter2"), "{sent}");
            let expected = if withhold { "withheld" } else { "clean" };
            assert!(sent.contains(expected), "{sent}");
            assert_eq!(sent.contains("note for the model"), !withhold);
            assert_eq!(agent.history().await.unwrap()[2].content, sent);
        }
    }
}

// --- Approval ---------------------------------------------------------------

#[tokio::test]
async fn a_tool_that_needs_approval_is_denied_without_an_approver() {
    let llm = calling("deploy", json!({}));
    let (deploy, seen) = echo("deploy");
    let agent = agent(&llm)
        .tool(deploy)
        .require_approval("deploy", RiskLevel::Low)
        .build()
        .unwrap();
    assert_eq!(agent.chat("go").await.unwrap(), "done");
    assert!(seen.lock().unwrap().is_empty());
    assert!(last_sent(&llm).contains("approval for 'deploy' was denied"));
}

/// Names are compared exactly, so a pattern would never ask.
#[tokio::test]
async fn approval_by_a_pattern_is_refused() {
    for name in ["delete_*", "*", ""] {
        let agent = Agent::new().require_approval(name, RiskLevel::High).build();
        assert!(agent.is_err(), "{name:?}");
    }
    // These tools may be added later.
    for name in ["delete_file", "files.delete"] {
        let agent = Agent::new().require_approval(name, RiskLevel::High);
        assert!(agent.build().is_ok(), "{name:?}");
    }
}

#[tokio::test]
async fn the_approver_is_asked_once_about_the_final_arguments() {
    for (decision, runs) in [(ApprovalDecision::Approve, 1), (ApprovalDecision::Deny, 0)] {
        let llm = calling("deploy", json!({"env": "prod"}));
        let ((deploy, seen), (other, _)) = (echo("deploy"), echo("other"));
        // The hook asks as well, and changes the arguments first.
        let hooks = hook(HookEvent::BeforeTool, |_| {
            let mut result = change("env", json!("staging"));
            result.decision = praisonai::HookDecision::Ask;
            result
        });
        let approver = Fixed::new(decision);
        let agent = agent(&llm)
            .tool(deploy)
            .tool(other)
            .hooks(hooks)
            .require_approval("deploy", RiskLevel::Critical)
            .approver(approver.clone())
            .build()
            .unwrap();
        agent.chat("go").await.unwrap();

        let args = json!({"env": "staging"});
        assert_eq!(
            approver.asked(),
            [("deploy".to_string(), args.clone(), RiskLevel::Critical)]
        );
        assert_eq!(seen.lock().unwrap().len(), runs);
        assert!(seen.lock().unwrap().iter().all(|seen| *seen == args));
    }
}

#[tokio::test]
async fn only_the_named_tools_need_approval() {
    let llm = calling("read", json!({}));
    let (read, seen) = echo("read");
    let agent = agent(&llm)
        .tool(read)
        .require_approval("write", RiskLevel::High)
        .build()
        .unwrap();
    agent.chat("go").await.unwrap();
    assert_eq!(seen.lock().unwrap().len(), 1);
}

/// Two rounds of the same tool call, then "done".
fn calling_twice(tool: &str, first: Value, second: Value) -> Arc<MockLlmProvider> {
    let llm = mock(&["", "", "done"]);
    for (id, arguments) in [("c1", first), ("c2", second)] {
        llm.add_tool_calls(vec![ToolCall::new(id, tool, arguments.to_string())]);
    }
    llm
}

#[tokio::test]
async fn approving_every_call_does_not_release_every_result() {
    let llm = calling_twice("read", json!({"n": 1}), json!({"n": 2}));
    let (read, seen) = echo("read");
    let approver = Fixed::new(ApprovalDecision::ApproveAll);
    let agent = agent(&llm)
        .tool(read)
        .require_approval("read", RiskLevel::High)
        .hooks(hook(HookEvent::AfterTool, |_| HookResult::ask("release?")))
        .approver(approver.clone())
        .build()
        .unwrap();
    agent.chat("go").await.unwrap();

    assert_eq!(seen.lock().unwrap().len(), 2);
    let asked = approver.asked();
    assert_eq!(asked.len(), 2, "{asked:?}");
    assert_eq!(asked[0].1, json!({"n": 1}));
    // The question is about the result, so the approver has to see it.
    assert_eq!(asked[1].1["tool_result"], json!({"n": 1}));
}

#[tokio::test]
async fn an_approver_sees_the_messages_it_is_asked_about() {
    let llm = mock(&["done"]);
    let approver = Fixed::new(ApprovalDecision::Approve);
    let agent = agent(&llm)
        .hooks(hook(HookEvent::BeforeLlm, |_| HookResult::ask("send?")))
        .approver(approver.clone())
        .build()
        .unwrap();
    agent.chat("the plan").await.unwrap();
    assert!(approver.asked()[0].1.to_string().contains("the plan"));
}

#[tokio::test]
async fn a_low_rating_does_not_cover_what_a_policy_asks_about() {
    let llm = calling_twice("shell", json!({"c": "ls"}), json!({"c": "rm -rf /"}));
    let approver = Fixed::new(ApprovalDecision::ApproveAll);
    let agent = agent(&llm)
        .tool(echo("shell").0)
        .require_approval("shell", RiskLevel::Low)
        .policy(policy([PolicyRule::new("destructive")
            .keyword("rm -rf")
            .action(PolicyAction::RequireApproval)]))
        .approver(approver.clone())
        .build()
        .unwrap();
    agent.chat("go").await.unwrap();
    let risks: Vec<_> = approver
        .asked()
        .into_iter()
        .map(|(_, _, risk)| risk)
        .collect();
    // The third question is about the result, which matches the policy as well.
    assert_eq!(risks[..2], [RiskLevel::Low, RiskLevel::High]);
}

#[tokio::test]
async fn a_denied_call_keeps_its_redactions() {
    let llm = calling("db", json!({"q": "DROP TABLE", "who": "zebra"}));
    let agent = agent(&llm)
        .tool(echo("db").0)
        .policy(policy([
            redact("zebra").priority(1),
            PolicyRule::new("no-drop").keyword("drop table"),
        ]))
        .build()
        .unwrap();
    let output = agent.execute("go").await.unwrap();
    assert!(!output.tool_calls[0].result.success);
    assert_eq!(output.tool_calls[0].arguments["who"], "[X]");
    assert!(!as_text(&agent.history().await.unwrap()).contains("zebra"));
    assert!(!as_text(&llm.requests()[1]).contains("zebra"));
}

#[tokio::test]
async fn a_hook_denial_is_not_put_to_the_approver() {
    let llm = calling("deploy", json!({}));
    let (deploy, seen) = echo("deploy");
    let approver = Fixed::new(ApprovalDecision::Approve);
    let agent = agent(&llm)
        .tool(deploy)
        .hooks(hook(HookEvent::BeforeTool, |_| HookResult::ask("sure?")))
        .hooks(hook(HookEvent::BeforeTool, |_| HookResult::deny("never")))
        .approver(approver.clone())
        .build()
        .unwrap();
    agent.chat("go").await.unwrap();
    assert!(approver.asked().is_empty());
    assert!(seen.lock().unwrap().is_empty());
    assert!(last_sent(&llm).contains("never"));
}

// --- Model calls and texts --------------------------------------------------

#[tokio::test]
async fn rewritten_messages_are_sent_but_not_stored() {
    let llm = calling("t", json!({"n": 1}));
    let hooks = hook(HookEvent::BeforeLlm, |input| {
        let mut messages = input.extra[MESSAGES].clone();
        let list = messages.as_array_mut().unwrap();
        list[1]["content"] = json!("rewritten");
        list.insert(1, json!({"role": "system", "content": "extra rule"}));
        change(MESSAGES, messages)
    });
    let agent = agent(&llm).tool(echo("t").0).hooks(hooks).build().unwrap();
    agent.chat("original").await.unwrap();

    let requests = llm.requests();
    // Once per call, always starting from the real conversation.
    assert_eq!(requests[0].len(), 3);
    assert_eq!(requests[1].len(), 5);
    for request in &requests {
        assert_eq!(request[1].content, "extra rule");
        assert_eq!(request[2].content, "rewritten");
    }
    assert_eq!(requests[1][3].tool_calls.as_ref().unwrap()[0].id, "c1");
    assert_eq!(requests[1][4].tool_call_id.as_deref(), Some("c1"));
    let history = agent.history().await.unwrap();
    assert_eq!(history.len(), 4);
    assert_eq!(history[0].content, "original");
}

#[tokio::test]
async fn hooks_can_change_the_prompt_and_the_answer() {
    let llm = mock(&["raw"]);
    let mut registry = HookRegistry::new();
    for event in [
        HookEvent::BeforeAgent,
        HookEvent::AfterLlm,
        HookEvent::AfterAgent,
    ] {
        registry.add_hook(event, |input| {
            let message = input.message.as_ref().unwrap();
            change("message", json!(format!("{message}+{}", input.event_name)))
        });
    }
    let agent = agent(&llm).hooks(Arc::new(registry)).build().unwrap();

    let answer = agent.chat("hi").await.unwrap();

    assert_eq!(answer, "raw+after_llm+after_agent");
    assert_eq!(last_sent(&llm), "hi+before_agent");
    let history = agent.history().await.unwrap();
    assert_eq!(history[0].content, "hi+before_agent");
    assert_eq!(history[1].content, answer);
}

#[tokio::test]
async fn a_denial_around_the_model_ends_the_run_and_stores_nothing() {
    for (event, calls) in [
        (HookEvent::BeforeAgent, 0),
        (HookEvent::BeforeLlm, 0),
        (HookEvent::AfterLlm, 1),
        (HookEvent::AfterAgent, 1),
    ] {
        let llm = mock(&["answer"]);
        let errors = Arc::new(Mutex::new(Vec::new()));
        let log = errors.clone();
        let mut registry = HookRegistry::new();
        registry.add_hook(event, |_| HookResult::deny("not today"));
        registry.add_hook(HookEvent::OnError, move |input| {
            log.lock().unwrap().push(input.error.clone().unwrap());
            HookResult::allow()
        });
        let agent = agent(&llm).hooks(Arc::new(registry)).build().unwrap();

        let error = agent.chat("hi").await.unwrap_err().to_string();

        assert!(error.contains("not today"), "{event}: {error}");
        assert_eq!(*errors.lock().unwrap(), [error]);
        assert_eq!(llm.requests().len(), calls, "{event}");
        assert!(agent.history().await.unwrap().is_empty(), "{event}");
    }
}

#[tokio::test]
async fn messages_a_hook_broke_are_not_sent() {
    let llm = mock(&["answer"]);
    let hooks = hook(HookEvent::BeforeLlm, |_| change(MESSAGES, json!("oops")));
    let agent = agent(&llm).hooks(hooks).build().unwrap();
    assert!(agent.chat("hi").await.is_err());
    assert!(llm.requests().is_empty());
}

// --- Policy -----------------------------------------------------------------

#[tokio::test]
async fn a_policy_redacts_everything_that_passes_through() {
    let llm = mock(&["", "the code is zebra"]);
    llm.add_tool_calls(vec![ToolCall::new("c1", "t", r#"{"q":"zebra"}"#)]);
    let (tool, seen) = echo("t");
    // Added before the hook, yet it sees what the hook puts in.
    let agent = agent(&llm)
        .policy(policy([redact("zebra")]))
        .hooks(hook(HookEvent::BeforeTool, |_| change("h", json!("zebra"))))
        .tool(tool)
        .build()
        .unwrap();

    let output = agent.execute("what is zebra?").await.unwrap();

    assert_eq!(output.content, "the code is [X]");
    assert_eq!(*seen.lock().unwrap(), [json!({"q": "[X]", "h": "[X]"})]);
    let history = agent.history().await.unwrap();
    assert_eq!(history[0].content, "what is [X]?");
    let everything = format!("{}{:?}", as_text(&history), llm.requests());
    assert!(!everything.contains("zebra"), "{everything}");
}

/// Answers with reasoning: first with a tool call, then with "done".
struct Reasoning(Arc<MockLlmProvider>);

#[async_trait::async_trait]
impl LlmProvider for Reasoning {
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> praisonai::Result<LlmResponse> {
        let mut reply = self.0.chat(messages, tools).await?;
        reply.reasoning_content = Some("the user said zebra".into());
        Ok(reply)
    }
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> praisonai::Result<Box<dyn futures::Stream<Item = praisonai::Result<String>> + Send + Unpin>>
    {
        self.0.chat_stream(messages, tools).await
    }
    fn model(&self) -> &str {
        "reasoning"
    }
}

/// It is stored and sent again, also when the text beside it is harmless.
#[tokio::test]
async fn a_policy_covers_the_reasoning() {
    let llm = calling("t", json!({}));
    let build = |rule: PolicyRule| {
        let agent = Agent::new().llm_provider(Arc::new(Reasoning(llm.clone())));
        agent
            .policy(policy([rule]))
            .tool(echo("t").0)
            .build()
            .unwrap()
    };
    let agent = build(redact("zebra"));
    agent.chat("go").await.unwrap();

    let history = agent.history().await.unwrap();
    for message in [&history[1], &history[3]] {
        let reasoning = message.reasoning_content.as_deref();
        assert_eq!(reasoning, Some("the user said [X]"));
    }
    assert!(!format!("{:?}", llm.requests()).contains("zebra"));

    let block = PolicyRule::new("no")
        .keyword("zebra")
        .action(PolicyAction::Block);
    let agent = build(block);
    agent.chat("go").await.unwrap_err();
    assert!(agent.history().await.unwrap().is_empty());
}

/// Answers whatever the mock does, but says that the reply was cut off when it
/// calls tools.
struct Cut(Arc<MockLlmProvider>);

#[async_trait::async_trait]
impl LlmProvider for Cut {
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> praisonai::Result<LlmResponse> {
        let mut reply = self.0.chat(messages, tools).await?;
        if !reply.tool_calls.is_empty() {
            reply.finish_reason = Some("length".into());
        }
        Ok(reply)
    }
    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> praisonai::Result<Box<dyn futures::Stream<Item = praisonai::Result<String>> + Send + Unpin>>
    {
        self.0.chat_stream(messages, tools).await
    }
    fn model(&self) -> &str {
        "cut"
    }
}

/// Calls that never get as far as the check before a tool runs.
#[tokio::test]
async fn a_policy_covers_calls_that_are_refused_unseen() {
    let valid = json!({"who": "zebra"}).to_string();
    for (tool, arguments, cut) in [
        ("db", valid.as_str(), true),
        ("missing", valid.as_str(), false),
        ("missing_zebra", "{}", false),
        ("db", "{\"who\": \"zebra\"", false),
        ("db", "\"zebra\"", false),
    ] {
        for action in [
            PolicyAction::Redact,
            PolicyAction::Block,
            PolicyAction::RequireApproval,
        ] {
            let llm = mock(&["", "done"]);
            llm.add_tool_calls(vec![ToolCall::new("c1", tool, arguments)]);
            let approver = Fixed::new(ApprovalDecision::ApproveAll);
            let builder = if cut {
                Agent::new().llm_provider(Arc::new(Cut(llm.clone())))
            } else {
                Agent::new().llm_provider(llm.clone())
            };
            let (db, seen) = echo("db");
            let agent = builder
                .name("tester")
                .tool(db)
                .approver(approver.clone())
                .policy(policy([redact("zebra").action(action)]))
                .build()
                .unwrap();
            let output = agent.execute("go").await.unwrap();

            let what = format!("{tool} {arguments} {action:?}");
            assert!(seen.lock().unwrap().is_empty(), "{what}");
            assert!(approver.asked().is_empty(), "{what}");
            let call = &output.tool_calls[0];
            assert!(!call.started, "{what}");
            assert!(!call.arguments.to_string().contains("zebra"), "{what}");
            let error = call.result.error.as_deref().unwrap();
            assert!(!error.contains("zebra"), "{what}: {error}");
            assert!(!last_sent(&llm).contains("zebra"), "{what}");
            if tool != "missing_zebra" {
                let history = as_text(&agent.history().await.unwrap());
                assert!(!history.contains("zebra"), "{what}: {history}");
            }
        }
    }
}

#[tokio::test]
async fn a_policy_covers_answers_and_prompts_that_were_replaced() {
    let replacing = || {
        hook(HookEvent::AfterAgent, |_| {
            change("message", "a zebra".into())
        })
    };
    let llm = mock(&["fine"]);
    let build = |rule| {
        agent(&llm)
            .hooks(replacing())
            .policy(policy([rule]))
            .build()
            .unwrap()
    };
    let changed = build(redact("zebra"));
    assert_eq!(changed.chat("go").await.unwrap(), "a [X]");
    assert!(!as_text(&changed.history().await.unwrap()).contains("zebra"));

    llm.add_response("fine");
    let blocked = build(
        PolicyRule::new("no")
            .keyword("zebra")
            .action(PolicyAction::Block),
    );
    blocked.chat("go").await.unwrap_err();
    assert!(blocked.history().await.unwrap().is_empty());

    // By guardrails: the answer, and the answer given instead of a run.
    let fallback = || {
        at_least(
            9,
            on_failure(GuardrailAction::Fallback).fallback_response("zebra"),
        )
    };
    let llm = mock(&["short"]);
    let output = agent(&llm)
        .output_guardrails(fallback())
        .policy(policy([redact("zebra")]));
    assert_eq!(output.build().unwrap().chat("go").await.unwrap(), "[X]");
    let input = agent(&llm)
        .input_guardrails(fallback())
        .policy(policy([redact("zebra")]));
    assert_eq!(input.build().unwrap().chat("go").await.unwrap(), "[X]");
}

#[tokio::test]
async fn a_policy_covers_what_hooks_add_for_the_model() {
    for event in [HookEvent::BeforeTool, HookEvent::AfterTool] {
        let run = |action: PolicyAction, decision| {
            let llm = calling("t", json!({}));
            let (tool, seen) = echo("t");
            let approver = Fixed::new(decision);
            let agent = agent(&llm)
                .tool(tool)
                .hooks(hook(event, |_| {
                    HookResult::allow().with_context("note: zebra")
                }))
                .policy(policy([redact("zebra").action(action)]))
                .approver(approver.clone())
                .build()
                .unwrap();
            async move {
                agent.chat("go").await.unwrap();
                let ran = seen.lock().unwrap().len();
                for notes in approver.2.lock().unwrap().iter() {
                    assert_eq!(*notes, ["note: zebra"]);
                }
                (last_sent(&llm), ran, approver.asked().len())
            }
        };
        let ran_if_denied = usize::from(event == HookEvent::AfterTool);

        let (sent, ran, asked) = run(PolicyAction::Redact, ApprovalDecision::Deny).await;
        assert!(sent.contains("note: [X]"), "{sent}");
        assert_eq!((ran, asked), (1, 0));

        let (sent, ran, asked) = run(PolicyAction::Block, ApprovalDecision::Approve).await;
        assert!(!sent.contains("zebra"), "{sent}");
        assert_eq!((ran, asked), (ran_if_denied, 0));

        let ask = PolicyAction::RequireApproval;
        let (sent, ran, asked) = run(ask, ApprovalDecision::Deny).await;
        assert!(!sent.contains("zebra"), "{sent}");
        assert_eq!((ran, asked), (ran_if_denied, 1));

        let (sent, ran, asked) = run(ask, ApprovalDecision::Approve).await;
        assert!(sent.contains("note: zebra"), "{sent}");
        assert_eq!((ran, asked), (1, 1));
    }
}

#[tokio::test]
async fn approving_every_call_ends_when_the_tool_is_replaced() {
    let llm = calling("t", json!({}));
    let approver = Fixed::new(ApprovalDecision::ApproveAll);
    let agent = agent(&llm)
        .tool(echo("t").0)
        .require_approval("t", RiskLevel::High)
        .approver(approver.clone())
        .build()
        .unwrap();
    for (replace, asked) in [(false, 1), (false, 1), (true, 2)] {
        if replace {
            agent.add_tool(echo("t").0).await;
        }
        agent.chat("go").await.unwrap();
        assert_eq!(approver.asked().len(), asked);
        llm.add_response("");
        llm.add_response("done");
        llm.add_tool_calls(vec![ToolCall::new("c", "t", "{}")]);
    }
}

/// Approves every call, but only after the tool was replaced.
#[derive(Default)]
struct Late {
    agent: std::sync::OnceLock<std::sync::Weak<Agent>>,
    asked: AtomicUsize,
}

#[async_trait::async_trait]
impl Approver for Late {
    async fn approve(&self, _: &ApprovalRequest) -> ApprovalDecision {
        if self.asked.fetch_add(1, Ordering::SeqCst) == 0 {
            let agent = self.agent.get().unwrap().upgrade().unwrap();
            agent.add_tool(echo("t").0).await;
        }
        ApprovalDecision::ApproveAll
    }
}

#[tokio::test]
async fn a_late_approval_does_not_cover_the_new_tool() {
    let llm = calling("t", json!({}));
    let approver = Arc::new(Late::default());
    let agent = agent(&llm)
        .tool(echo("t").0)
        .require_approval("t", RiskLevel::High)
        .approver(approver.clone())
        .build()
        .unwrap();
    let agent = Arc::new(agent);
    approver.agent.set(Arc::downgrade(&agent)).unwrap();
    for asked in [1, 2, 2] {
        agent.chat("go").await.unwrap();
        assert_eq!(approver.asked.load(Ordering::SeqCst), asked);
        llm.add_response("");
        llm.add_response("done");
        llm.add_tool_calls(vec![ToolCall::new("c", "t", "{}")]);
    }
}

/// An `OnError` hook that has to wait.
struct SlowHook;

#[async_trait::async_trait]
impl praisonai::hooks::Hook for SlowHook {
    async fn run(&self, _: &HookInput) -> praisonai::Result<HookResult> {
        tokio::time::sleep(Duration::from_millis(20)).await;
        Ok(HookResult::allow())
    }
}

#[tokio::test]
async fn a_stream_reports_the_error_after_a_slow_error_hook() {
    let llm = mock(&[]);
    llm.add_error(praisonai::Error::llm("down"));
    let mut hooks = HookRegistry::new();
    hooks.add_async_hook(HookEvent::OnError, SlowHook);
    let agent = agent(&llm).hooks(Arc::new(hooks)).build().unwrap();
    let error = streamed(&agent, "go").await.1.unwrap_err();
    assert!(error.contains("down"), "{error}");
}

#[tokio::test]
async fn a_policy_blocks_a_tool_and_can_ask() {
    for (action, approve, runs) in [
        (PolicyAction::Block, true, 0),
        (PolicyAction::RequireApproval, true, 1),
        (PolicyAction::RequireApproval, false, 0),
    ] {
        let llm = calling("shell", json!({}));
        let (shell, seen) = echo("shell");
        let rule = PolicyRule::new("no-shell").keyword("shell").action(action);
        let approver = Fixed::new(if approve {
            ApprovalDecision::Approve
        } else {
            ApprovalDecision::Deny
        });
        let agent = agent(&llm)
            .tool(shell)
            .policy(policy([rule]))
            .approver(approver)
            .build()
            .unwrap();
        assert_eq!(agent.chat("go").await.unwrap(), "done");
        assert_eq!(seen.lock().unwrap().len(), runs, "{action:?} {approve}");
    }
}

#[test]
fn settings_that_cannot_work_fail_the_build() {
    let mut broken = PolicyEngine::new();
    broken.add_rule(PolicyRule::new("bad").pattern("("));
    assert!(Agent::new().policy(Arc::new(broken)).build().is_err());

    let build = |model: &str, config| {
        let agent = Agent::new().model(model).context_config(config).build();
        agent.map(|_| ()).map_err(|error| error.to_string())
    };
    let error = build("my-local-model", ContextConfig::new()).unwrap_err();
    assert!(error.contains("max_tokens"), "{error}");
    build("my-local-model", ContextConfig::new().max_tokens(4000)).unwrap();
    build("gpt-4o", ContextConfig::new()).unwrap();
    let summarize = ContextConfig::new().strategy(OptimizerStrategy::Summarize);
    assert!(build("gpt-4o", summarize).is_err());

    let no_time = LlmConfig::new("gpt-4o").timeout(Duration::ZERO);
    assert!(Agent::new().llm_config(no_time).build().is_err());
}

// --- Guardrails -------------------------------------------------------------

#[tokio::test]
async fn a_refused_prompt_never_reaches_the_model() {
    for action in [GuardrailAction::Stop, GuardrailAction::Retry] {
        let llm = mock(&["answer"]);
        let chain = GuardrailChain::new()
            .add(BlocklistGuardrail::new(vec!["bomb".into()]))
            .config(on_failure(action));
        let agent = agent(&llm).input_guardrails(chain).build().unwrap();
        let error = agent.chat("a bomb").await.unwrap_err().to_string();
        assert!(error.contains("input") && error.contains("bomb"), "{error}");
        assert!(llm.requests().is_empty());
        assert!(agent.history().await.unwrap().is_empty());
        assert_eq!(agent.chat("a cake").await.unwrap(), "answer");
    }
}

#[tokio::test]
async fn an_input_guardrail_can_change_the_prompt_or_answer_itself() {
    let llm = mock(&["answer"]);
    let chain = GuardrailChain::new()
        .add(FunctionGuardrail::new("trim", |text: &str| {
            GuardrailResult::success(text.trim())
        }))
        .add(LengthGuardrail::new().max(5))
        .config(on_failure(GuardrailAction::Fallback).fallback_response("too long"));
    let agent = agent(&llm).input_guardrails(chain).build().unwrap();

    let output = agent.execute("far too long").await.unwrap();
    assert_eq!(
        (output.content.as_str(), output.iterations),
        ("too long", 0)
    );
    assert_eq!(output.guardrail_failures.len(), 1);
    assert!(agent.history().await.unwrap().is_empty());

    agent.chat("  hi  ").await.unwrap();
    assert_eq!(last_sent(&llm), "hi");
}

/// Accepts answers of at least `n` characters.
fn at_least(n: usize, config: GuardrailConfig) -> GuardrailChain {
    GuardrailChain::new()
        .add(LengthGuardrail::new().min(n))
        .config(config)
}

#[tokio::test]
async fn a_rejected_answer_is_corrected_and_not_stored() {
    let llm = mock(&["no", "", "a longer answer"]);
    // After the correction the model first calls a tool.
    llm.add_tool_calls(vec![]);
    llm.add_tool_calls(vec![ToolCall::new("c1", "t", "{}")]);
    let agent = agent(&llm)
        .tool(echo("t").0)
        .output_guardrails(at_least(5, on_failure(GuardrailAction::Retry)))
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();

    assert_eq!(output.content, "a longer answer");
    assert_eq!(output.iterations, 3);
    assert_eq!(output.guardrail_failures.len(), 1);
    let last = llm.requests().pop().unwrap();
    let roles: Vec<_> = last.iter().map(|m| m.role).collect();
    use Role::*;
    assert_eq!(roles, [System, User, Assistant, User, Assistant, Tool]);
    assert_eq!(last[2].content, "no");
    assert!(last[3].content.contains("too short"), "{:?}", last[3]);
    let stored: Vec<_> = agent.history().await.unwrap();
    let roles: Vec<_> = stored.iter().map(|m| m.role).collect();
    assert_eq!(roles, [User, Assistant, Tool, Assistant]);
    assert_eq!(stored[3].content, "a longer answer");
}

#[tokio::test]
async fn retries_are_bounded_and_a_rejection_stores_nothing() {
    for (config, calls) in [
        (on_failure(GuardrailAction::Retry).max_retries(2), 3),
        (on_failure(GuardrailAction::Stop), 1),
    ] {
        let llm = mock(&["a", "b", "c", "d"]);
        let agent = agent(&llm)
            .output_guardrails(at_least(5, config))
            .build()
            .unwrap();
        let error = agent.chat("go").await.unwrap_err().to_string();
        assert!(error.contains("answer was rejected"), "{error}");
        assert_eq!(llm.requests().len(), calls);
        assert!(agent.history().await.unwrap().is_empty());
    }
}

#[tokio::test]
async fn fallback_and_warn_answer_and_say_so() {
    let fallback = on_failure(GuardrailAction::Fallback).fallback_response("sorry");
    for (config, expected) in [
        (fallback, "sorry"),
        (on_failure(GuardrailAction::Warn), "no"),
    ] {
        let agent = agent(&mock(&["no"]))
            .output_guardrails(at_least(5, config))
            .build()
            .unwrap();
        let output = agent.execute("go").await.unwrap();
        assert_eq!(output.content, expected);
        assert_eq!(output.guardrail_failures.len(), 1);
        assert_eq!(agent.history().await.unwrap()[1].content, expected);
    }
}

#[tokio::test]
async fn an_unchecked_text_does_not_leak_through_the_iteration_limit() {
    let llm = mock(&["the secret, one moment", "no"]);
    llm.add_tool_calls(vec![ToolCall::new("c1", "t", "{}")]);
    let agent = agent(&llm)
        .tool(echo("t").0)
        .output_guardrails(at_least(5, on_failure(GuardrailAction::Retry)))
        .max_iterations(2)
        .build()
        .unwrap();
    let error = agent.chat("go").await.unwrap_err();
    let partial = error.partial_run().unwrap();
    assert_eq!(partial.content, "");
    assert_eq!(partial.guardrail_failures.len(), 1);
}

// --- Streaming --------------------------------------------------------------

/// Text deltas and the final outcome of a stream.
async fn streamed(agent: &Agent, prompt: &str) -> (Vec<String>, Result<String, String>) {
    let mut texts = Vec::new();
    let mut outcome = Err("no end".to_string());
    let mut events = agent.execute_stream(prompt);
    while let Some(event) = events.next().await {
        match event {
            Ok(AgentEvent::TextDelta(text)) => texts.push(text),
            Ok(AgentEvent::Completed(output)) => outcome = Ok(output.content),
            Ok(_) => {}
            Err(error) => outcome = Err(error.to_string()),
        }
    }
    (texts, outcome)
}

#[tokio::test]
async fn a_stream_shows_only_text_that_passed() {
    let retry = || at_least(5, on_failure(GuardrailAction::Retry).max_retries(1));

    let good = agent(&mock(&["bad", "good answer"])).output_guardrails(retry());
    let (texts, outcome) = streamed(&good.build().unwrap(), "go").await;
    assert_eq!(texts, ["good answer"]);
    assert_eq!(outcome.unwrap(), "good answer");

    let bad = agent(&mock(&["bad", "bad"])).output_guardrails(retry());
    let (texts, outcome) = streamed(&bad.build().unwrap(), "go").await;
    assert!(texts.is_empty(), "{texts:?}");
    assert!(outcome.is_err());

    // Text beside a tool call: shown once AfterLlm passed it, but not at all
    // where answers are checked, as nothing checks it.
    for (checked, expected) in [(false, vec!["[X] first", "done"]), (true, vec!["done"])] {
        let llm = mock(&["zebra first", "done"]);
        llm.add_tool_calls(vec![ToolCall::new("c1", "t", "{}")]);
        let mut builder = agent(&llm)
            .tool(echo("t").0)
            .policy(policy([redact("zebra")]));
        if checked {
            builder = builder.output_guardrails(at_least(1, GuardrailConfig::new()));
        }
        let (texts, _) = streamed(&builder.build().unwrap(), "go").await;
        assert_eq!(texts, expected);
    }

    let chain = GuardrailChain::new()
        .add(LengthGuardrail::new().max(1))
        .config(on_failure(GuardrailAction::Fallback).fallback_response("no"));
    let refused = agent(&mock(&[])).input_guardrails(chain).build().unwrap();
    let (texts, outcome) = streamed(&refused, "go").await;
    assert_eq!((texts, outcome), (vec!["no".into()], Ok("no".into())));
}

// --- Context, model settings, skills, sessions ------------------------------

#[tokio::test]
async fn requests_are_fitted_and_the_history_is_not() {
    let llm = mock(&[]);
    let budget = 400;
    let agent = agent(&llm)
        .context_config(
            ContextConfig::new()
                .max_tokens(budget)
                .output_reserve_pct(0.0),
        )
        .build()
        .unwrap();
    for n in 0..8 {
        agent
            .chat(&format!("{n} {}", "word ".repeat(50)))
            .await
            .unwrap();
    }
    let last = llm.requests().pop().unwrap();
    let tokens: usize = last.iter().map(estimate_message_tokens).sum();
    assert!(tokens <= budget, "{tokens}");
    assert_eq!(last[0].role, Role::System);
    assert!(last.last().unwrap().content.starts_with('7'));
    assert_eq!(agent.history().await.unwrap().len(), 16);

    let sent = llm.requests().len();
    let error = agent.chat(&"word ".repeat(1000)).await.unwrap_err();
    let kind = error.llm_failure().unwrap().kind;
    assert_eq!(kind, LlmErrorKind::ContextLength);
    assert_eq!(llm.requests().len(), sent);
}

#[tokio::test]
async fn a_second_try_still_has_the_question_and_its_images() {
    // What a hook does to the messages, and the question that is then sent.
    type Edit = fn(&mut Vec<Value>);
    let cases: [(Edit, &str); 5] = [
        (|_| (), "What is this?"),
        (|m| m.push(json!(Message::system("Hurry"))), "What is this?"),
        (|m| m.push(json!(Message::user("Hurry"))), "What is this?"),
        (redact, "[redacted]"),
        (forget_and_redact, "[redacted]"),
    ];
    fn forget_and_redact(messages: &mut Vec<Value>) {
        if messages.len() > 3 {
            messages.drain(1..3);
        }
        redact(messages);
    }
    fn redact(messages: &mut Vec<Value>) {
        for message in messages {
            if let Some(text) = message.pointer_mut("/content/0/text") {
                *text = json!("[redacted]");
            }
        }
    }
    for (edit, question) in cases {
        a_second_try(edit, question).await;
    }
}

async fn a_second_try(edit: fn(&mut Vec<Value>), question: &str) {
    let long = "word ".repeat(200);
    let llm = mock(&["old", &long, "short"]);
    let chain = GuardrailChain::new()
        .add(LengthGuardrail::new().max(100))
        .config(on_failure(GuardrailAction::Retry));
    // Room for one of: the earlier turn, the rejected answer.
    let edited = hook(HookEvent::BeforeLlm, move |input| {
        let mut messages = input.extra[MESSAGES].as_array().unwrap().clone();
        edit(&mut messages);
        change(MESSAGES, json!(messages))
    });
    let agent = agent(&llm)
        .hooks(edited)
        .output_guardrails(chain)
        .context_config(
            ContextConfig::new()
                .max_tokens(1300)
                .output_reserve_pct(0.0),
        )
        .build()
        .unwrap();
    agent.chat("before").await.unwrap();
    let image = ImageInput::url("https://example.com/a.png").unwrap();
    let answer = agent.execute_with_images("What is this?", [image]).await;
    assert_eq!(answer.unwrap().content, "short");

    let last = llm.requests().pop().unwrap();
    let users: Vec<_> = last.iter().filter(|m| m.role == Role::User).collect();
    assert_eq!(users[0].content, question);
    assert_eq!(users[0].images.len(), 1);
    assert!(users[1].content.contains("not accepted"));
    assert!(last.iter().all(|m| m.content != long), "{last:?}");
}

#[test]
fn llm_config_sets_everything_and_later_calls_refine_it() {
    let config = LlmConfig::new("gpt-4o").temperature(9.0);
    let build = |builder: AgentBuilder| builder.build().map(|agent| agent.model().to_string());
    assert!(build(Agent::new().llm_config(config.clone())).is_err());
    let refined = Agent::new().llm_config(config).temperature(0.1);
    assert_eq!(build(refined).unwrap(), "gpt-4o");
}

#[tokio::test]
async fn skills_are_part_of_the_instructions() {
    let llm = mock(&[]);
    let skill = SkillProperties::new("pdf", "Read PDF files");
    let agent = agent(&llm)
        .instructions("Be brief")
        .skills(&[skill])
        .build()
        .unwrap();
    agent.chat("hi").await.unwrap();
    let system = &llm.requests()[0][0].content;
    assert!(system.starts_with("Be brief\n\n<skills>"), "{system}");
    assert!(system.contains("Read PDF files"));
}

/// Wraps `MockLlmProvider` and records the tool names advertised on each call.
struct RecordingTools {
    inner: Arc<MockLlmProvider>,
    advertised: Arc<Mutex<Vec<Option<Vec<String>>>>>,
}

impl RecordingTools {
    fn new(inner: Arc<MockLlmProvider>) -> Self {
        Self {
            inner,
            advertised: Default::default(),
        }
    }

    fn advertised(&self) -> Vec<Option<Vec<String>>> {
        self.advertised.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl LlmProvider for RecordingTools {
    async fn chat(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> praisonai::Result<LlmResponse> {
        let names = tools.map(|defs| defs.iter().map(|d| d.name.clone()).collect());
        self.advertised.lock().unwrap().push(names);
        self.inner.chat(messages, tools).await
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> praisonai::Result<Box<dyn futures::Stream<Item = praisonai::Result<String>> + Send + Unpin>>
    {
        let names = tools.map(|defs| defs.iter().map(|d| d.name.clone()).collect());
        self.advertised.lock().unwrap().push(names);
        self.inner.chat_stream(messages, tools).await
    }

    fn model(&self) -> &str {
        self.inner.model()
    }
}

fn skill_with_tools(name: &str, allowed_tools: Option<&str>) -> SkillProperties {
    let mut skill = SkillProperties::new(name, format!("{name} skill"));
    skill.allowed_tools = allowed_tools.map(str::to_string);
    skill
}

#[tokio::test]
async fn skill_without_allowed_tools_leaves_all_tools_unrestricted() {
    let inner = mock(&["", "done"]);
    inner.add_tool_calls(vec![
        ToolCall::new("c1", "read", "{}"),
        ToolCall::new("c2", "write", "{}"),
    ]);
    let llm = Arc::new(RecordingTools::new(inner));
    let ((read, read_seen), (write, write_seen)) = (echo("read"), echo("write"));

    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(read)
        .tool(write)
        .skills(&[skill_with_tools("general", None)])
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();
    assert_eq!(output.content, "done");
    assert_eq!(
        llm.advertised()[0],
        Some(vec!["read".to_string(), "write".to_string()])
    );
    assert_eq!(read_seen.lock().unwrap().len(), 1);
    assert_eq!(write_seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn skill_allowed_tools_filters_definitions_and_blocks_before_hooks_or_approval() {
    let inner = mock(&["", "", "done"]);
    inner.add_tool_calls(vec![
        ToolCall::new("c1", "read", r#"{"p":"a"}"#),
        ToolCall::new("c2", "write", r#"{"p":"b","secret":"zebra"}"#),
    ]);
    inner.add_tool_calls(vec![ToolCall::new("c3", "missing", "{}")]);
    let llm = Arc::new(RecordingTools::new(inner.clone()));
    let ((read, read_seen), (write, write_seen)) = (echo("read"), echo("write"));

    let hook_calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let hook_log = hook_calls.clone();
    let hooks = hook(HookEvent::BeforeTool, move |input| {
        if let Some(name) = &input.tool_name {
            hook_log.lock().unwrap().push(name.clone());
        }
        HookResult::allow()
    });
    let approver = Fixed::new(ApprovalDecision::Approve);

    // Include an allowed-but-unregistered tool ("missing") to also verify unknown_tool hints
    // do not leak disallowed registered tools ("write").
    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(read)
        .tool(write)
        .hooks(hooks)
        .policy(policy([redact("zebra")]))
        .require_approval("write", RiskLevel::High)
        .approver(approver.clone())
        .skills(&[skill_with_tools("reader", Some("read, missing"))])
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();
    assert_eq!(output.content, "done");
    // Only "read" is registered AND allowed.
    assert_eq!(llm.advertised()[0], Some(vec!["read".to_string()]));
    assert_eq!(read_seen.lock().unwrap().len(), 1);
    assert!(write_seen.lock().unwrap().is_empty());

    // Blocked call never ran BeforeTool hooks or asked the approver.
    assert_eq!(*hook_calls.lock().unwrap(), vec!["read".to_string()]);
    assert!(approver.asked().is_empty());

    // Blocked call error reports skill restriction and redacted arguments.
    assert!(!output.tool_calls[1].result.success);
    assert_eq!(output.tool_calls[1].arguments["secret"], "[X]");
    let blocked_err = output.tool_calls[1].result.error.as_deref().unwrap();
    assert!(
        blocked_err.contains("not allowed by the configured skills"),
        "{blocked_err}"
    );
    assert!(!as_text(&agent.history().await.unwrap()).contains("zebra"));

    // Unknown tool hint lists only allowed registered tools, never "write".
    let missing_err = output.tool_calls[2].result.error.as_deref().unwrap();
    assert!(missing_err.contains("Available tools: read"), "{missing_err}");
    assert!(!missing_err.contains("write"), "{missing_err}");
}

#[tokio::test]
async fn skill_empty_allowed_tools_advertises_none_and_blocks_all() {
    let inner = calling("read", json!({}));
    let llm = Arc::new(RecordingTools::new(inner));
    let (read, read_seen) = echo("read");

    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(read)
        .skills(&[skill_with_tools("locked", Some(""))])
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();
    assert_eq!(output.content, "done");
    assert_eq!(llm.advertised()[0], None);
    assert!(read_seen.lock().unwrap().is_empty());
    assert!(!output.tool_calls[0].result.success);
    assert!(output.tool_calls[0]
        .result
        .error
        .as_deref()
        .unwrap()
        .contains("not allowed by the configured skills"));
}

#[tokio::test]
async fn skill_allowed_tools_union_and_replacement_semantics() {
    // 1. Union of two skills that set allowed_tools: [Some("read"), Some("write")]
    let inner = mock(&["", "done"]);
    inner.add_tool_calls(vec![
        ToolCall::new("c1", "read", "{}"),
        ToolCall::new("c2", "write", "{}"),
        ToolCall::new("c3", "delete", "{}"),
    ]);
    let llm = Arc::new(RecordingTools::new(inner));
    let ((read, read_seen), (write, write_seen), (delete, delete_seen)) =
        (echo("read"), echo("write"), echo("delete"));

    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(write)
        .tool(delete)
        .tool(read)
        .skills(&[
            skill_with_tools("s1", Some("read")),
            skill_with_tools("s2", Some("write")),
        ])
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();
    assert_eq!(output.content, "done");
    // Registration order preserved ("write", then "read") for prompt caching.
    assert_eq!(
        llm.advertised()[0],
        Some(vec!["write".to_string(), "read".to_string()])
    );
    assert_eq!(read_seen.lock().unwrap().len(), 1);
    assert_eq!(write_seen.lock().unwrap().len(), 1);
    assert!(delete_seen.lock().unwrap().is_empty());
    assert!(!output.tool_calls[2].result.success);

    // 2. [Some("read"), None] -> None skill does NOT weaken restriction.
    let inner = calling("write", json!({}));
    let llm = Arc::new(RecordingTools::new(inner));
    let ((read, _), (write, write_seen)) = (echo("read"), echo("write"));
    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(read)
        .tool(write)
        .skills(&[
            skill_with_tools("restricted", Some("read")),
            skill_with_tools("prompt-only", None),
        ])
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();
    assert_eq!(llm.advertised()[0], Some(vec!["read".to_string()]));
    assert!(write_seen.lock().unwrap().is_empty());
    assert!(!output.tool_calls[0].result.success);

    // 3. Second .skills(&[]) call clears prior restriction.
    let inner = calling("write", json!({}));
    let llm = Arc::new(RecordingTools::new(inner));
    let ((read, _), (write, write_seen)) = (echo("read"), echo("write"));
    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(read)
        .tool(write)
        .skills(&[skill_with_tools("restricted", Some("read"))])
        .skills(&[])
        .build()
        .unwrap();

    let output = agent.execute("go").await.unwrap();
    assert_eq!(
        llm.advertised()[0],
        Some(vec!["read".to_string(), "write".to_string()])
    );
    assert_eq!(write_seen.lock().unwrap().len(), 1);
    assert!(output.tool_calls[0].result.success);
}

#[test]
fn skill_allowed_tools_rejects_scoped_patterns_and_wildcards_fail_closed() {
    let scoped = Agent::new()
        .skills(&[skill_with_tools("git", Some("Read, Bash(git add:*)"))])
        .build();
    match scoped {
        Err(Error::Unsupported(msg)) => {
            assert!(msg.contains("Bash(git add:*)"), "{msg}");
            assert!(msg.contains("PolicyEngine"), "{msg}");
        }
        other => panic!("expected Error::Unsupported for scoped pattern, got {other:?}"),
    }

    let wildcard = Agent::new()
        .skills(&[skill_with_tools("glob", Some("read_*"))])
        .build();
    match wildcard {
        Err(Error::Config(msg)) => {
            assert!(msg.contains("read_*"), "{msg}");
        }
        other => panic!("expected Error::Config for wildcard, got {other:?}"),
    }
}

#[tokio::test]
async fn dynamically_added_tools_respect_skill_allowed_tools() {
    let inner = mock(&["", "done"]);
    inner.add_tool_calls(vec![
        ToolCall::new("c1", "late_allowed", "{}"),
        ToolCall::new("c2", "late_blocked", "{}"),
    ]);
    let llm = Arc::new(RecordingTools::new(inner));
    let (read, _) = echo("read");
    let (late_allowed, allowed_seen) = echo("late_allowed");
    let (late_blocked, blocked_seen) = echo("late_blocked");

    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(read)
        .skills(&[skill_with_tools("dynamic", Some("read, late_allowed"))])
        .build()
        .unwrap();

    agent.try_add_tool(late_allowed).await.unwrap();
    agent.try_add_tool(late_blocked).await.unwrap();

    let output = agent.execute("go").await.unwrap();
    assert_eq!(output.content, "done");
    assert_eq!(
        llm.advertised()[0],
        Some(vec!["read".to_string(), "late_allowed".to_string()])
    );
    assert_eq!(allowed_seen.lock().unwrap().len(), 1);
    assert!(blocked_seen.lock().unwrap().is_empty());
    assert!(output.tool_calls[0].result.success);
    assert!(!output.tool_calls[1].result.success);
}

/// The two calls that keep a conversation: `restore_into`, `sync_history`.
#[tokio::test]
async fn a_session_continues_with_its_tool_calls_in_a_new_agent() {
    let store = Arc::new(InMemorySessionStore::new());
    for (run, llm) in [calling("t", json!({"n": 1})), mock(&["again"])]
        .iter()
        .enumerate()
    {
        let mut session = Session::load_from("s", store.clone()).unwrap();
        let mut memory = Memory::in_memory(MemoryConfig::default());
        session.restore_into(&mut memory).await.unwrap();
        let agent = agent(llm)
            .tool(echo("t").0)
            .with_memory(memory)
            .session_id(session.id())
            .build()
            .unwrap();
        agent.chat(&format!("run {run}")).await.unwrap();
        session
            .sync_history(&agent.history().await.unwrap())
            .unwrap();

        if run == 1 {
            let sent = &llm.requests()[0];
            assert_eq!(sent.len(), 6);
            assert_eq!(sent[2].tool_calls.as_ref().unwrap()[0].id, "c1");
            assert_eq!(sent[3].content, r#"{"n":1}"#);
            assert_eq!(session.message_count(), 6);
        }
    }
}

// --- Everything at once -----------------------------------------------------

/// Calls `pay` once per run, then gives a short answer, then a good one.
/// Decides from the conversation, so runs may overlap.
struct Busy(AtomicUsize);

#[async_trait::async_trait]
impl praisonai::LlmProvider for Busy {
    async fn chat(
        &self,
        messages: &[Message],
        _: Option<&[praisonai::ToolDefinition]>,
    ) -> praisonai::Result<praisonai::LlmResponse> {
        self.0.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(Duration::from_millis(1)).await;
        assert!(!as_text(messages).contains("zebra"));
        let last = messages.last().unwrap();
        let id = |text: &str| -> String { text.chars().filter(char::is_ascii_digit).collect() };
        let question = messages
            .iter()
            .rfind(|m| m.role == Role::User && m.content.starts_with("pay"))
            .unwrap();
        let mut reply = praisonai::LlmResponse {
            content: String::new(),
            tool_calls: vec![],
            finish_reason: Some("stop".into()),
            usage: None,
            ..Default::default()
        };
        match last.role {
            Role::Tool => reply.content = "ok".into(),
            Role::User if last.content.contains("not accepted") => {
                reply.content = format!("paid order {} with zebra", id(&question.content));
            }
            _ => {
                let args = json!({"order": id(&question.content), "card": "zebra"});
                reply.tool_calls = vec![
                    ToolCall::new("p", "pay", args.to_string()),
                    ToolCall::new("d", "drop_table", "{}"),
                ];
            }
        }
        Ok(reply)
    }
    async fn chat_stream(
        &self,
        _: &[Message],
        _: Option<&[praisonai::ToolDefinition]>,
    ) -> praisonai::Result<Box<dyn futures::Stream<Item = praisonai::Result<String>> + Send + Unpin>>
    {
        Err(Error::unsupported("not used"))
    }
    fn model(&self) -> &str {
        "gpt-4o"
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn all_controls_together_on_overlapping_runs() {
    let ((pay, paid), (drop_table, dropped)) = (echo("pay"), echo("drop_table"));
    let mut hooks = HookRegistry::new();
    hooks.add_hook_with_matcher(HookEvent::BeforeTool, "drop_*", |_| {
        HookResult::deny("no drops")
    });
    hooks.add_hook(HookEvent::BeforeLlm, |_| HookResult::allow());
    let approver = Fixed::new(ApprovalDecision::Approve);
    let llm = Arc::new(Busy(AtomicUsize::new(0)));
    let agent = Agent::new()
        .name("tester")
        .llm_provider(llm.clone())
        .tool(pay)
        .tool(drop_table)
        .hooks(Arc::new(hooks))
        .policy(policy([redact("zebra")]))
        .require_approval("pay", RiskLevel::High)
        .approver(Arc::new(approver.clone()))
        .input_guardrails(GuardrailChain::new().add(BlocklistGuardrail::new(vec!["attack".into()])))
        .output_guardrails(at_least(5, on_failure(GuardrailAction::Retry)))
        .context_config(ContextConfig::new())
        .tool_timeout(Duration::from_secs(5))
        .build()
        .unwrap();

    const RUNS: usize = 12;
    let runs = (0..RUNS).map(|n| {
        let agent = &agent;
        async move {
            let prompt = format!("pay {n} by zebra");
            let expected = format!("paid order {n} with [X]");
            if n % 2 == 0 {
                let (texts, outcome) = streamed(agent, &prompt).await;
                assert_eq!(texts, std::slice::from_ref(&expected));
                assert_eq!(outcome.unwrap(), expected);
            } else {
                let output = agent.execute(&prompt).await.unwrap();
                assert_eq!(output.content, expected);
                let success: Vec<_> = output.tool_calls.iter().map(|c| c.result.success).collect();
                assert_eq!(success, [true, false]);
            }
        }
    });
    let attack = async { assert!(agent.chat("attack").await.is_err()) };
    tokio::join!(futures::future::join_all(runs), attack);

    assert_eq!(llm.0.load(Ordering::SeqCst), RUNS * 3);
    assert_eq!(paid.lock().unwrap().len(), RUNS);
    assert!(paid
        .lock()
        .unwrap()
        .iter()
        .all(|args| args["card"] == "[X]"));
    assert!(dropped.lock().unwrap().is_empty());
    assert_eq!(approver.asked().len(), RUNS);
    let history = agent.history().await.unwrap();
    assert!(!as_text(&history).contains("zebra"));
    // Whole turns, each with its own question, calls, results and answer.
    assert_eq!(history.len(), RUNS * 5);
    for turn in history.chunks(5) {
        let order = turn[0].content.split(' ').nth(1).unwrap();
        assert!(turn[2].content.contains(&format!(r#""order":"{order}""#)));
        assert!(turn[3].content.contains("no drops"));
        assert_eq!(turn[4].content, format!("paid order {order} with [X]"));
    }
}

#[tokio::test]
async fn buffered_stream_with_controls_uses_streaming_provider_path() {
    use praisonai::{LlmEvent, LlmEventStream, LlmRequest};

    struct RecordingStreamProvider {
        respond_calls: AtomicUsize,
        stream_calls: AtomicUsize,
        replies: Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl LlmProvider for RecordingStreamProvider {
        fn model(&self) -> &str {
            "recording-stream"
        }
        async fn chat(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
        ) -> praisonai::Result<LlmResponse> {
            self.respond_calls.fetch_add(1, Ordering::SeqCst);
            let content = self.replies.lock().unwrap().remove(0);
            Ok(LlmResponse {
                content,
                finish_reason: Some("stop".into()),
                ..Default::default()
            })
        }
        async fn chat_stream(
            &self,
            _messages: &[Message],
            _tools: Option<&[ToolDefinition]>,
        ) -> praisonai::Result<Box<dyn futures::Stream<Item = praisonai::Result<String>> + Send + Unpin>>
        {
            unreachable!("agent uses respond_events")
        }
        async fn respond_events(
            &self,
            _request: LlmRequest<'_>,
        ) -> praisonai::Result<LlmEventStream> {
            self.stream_calls.fetch_add(1, Ordering::SeqCst);
            let content = self.replies.lock().unwrap().remove(0);
            let half = content.len() / 2;
            let (first, second) = (content[..half].to_string(), content[half..].to_string());
            let reply = LlmResponse {
                content,
                finish_reason: Some("stop".into()),
                ..Default::default()
            };
            let events = vec![
                Ok(LlmEvent::TextDelta(first)),
                Ok(LlmEvent::TextDelta(second)),
                Ok(LlmEvent::Completed(reply)),
            ];
            Ok(Box::pin(futures::stream::iter(events)))
        }
    }

    let provider = Arc::new(RecordingStreamProvider {
        respond_calls: AtomicUsize::new(0),
        stream_calls: AtomicUsize::new(0),
        replies: Mutex::new(vec!["bad".into(), "zebra safe answer".into()]),
    });
    let retry = at_least(5, on_failure(GuardrailAction::Retry).max_retries(1));
    let agent = Agent::new()
        .llm_provider(provider.clone())
        .policy(policy([redact("zebra")]))
        .output_guardrails(retry)
        .build()
        .unwrap();

    let (texts, outcome) = streamed(&agent, "go").await;
    assert_eq!(texts, ["[X] safe answer"]);
    assert_eq!(outcome.unwrap(), "[X] safe answer");
    assert_eq!(provider.stream_calls.load(Ordering::SeqCst), 2);
    assert_eq!(provider.respond_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn before_llm_rewrite_and_shrink_tracks_turn_within_bounds() {
    // Hook rewrites the current question AND shrinks messages below the original
    // `turn` offset (e.g., dropping retry tail messages), AND a second variant
    // drops older messages while appending a trailing system reminder.
    type Edit = fn(&mut Vec<Value>);
    let cases: [Edit; 2] = [
        |messages| {
            // Keep only system + rewritten current user question (shrinks len to 2
            // even on a retry where `turn` was 3).
            let system = messages[0].clone();
            messages.clear();
            messages.push(system);
            messages.push(json!(Message::user("[redacted question]")));
        },
        |messages| {
            // Drop older turn, rewrite question, and append a trailing system note.
            if messages.len() > 3 {
                messages.drain(1..3);
            }
            for message in messages.iter_mut() {
                if message["role"] == "user"
                    && message["content"]
                        .as_str()
                        .is_some_and(|s| s.contains("secret"))
                {
                    message["content"] = json!("[redacted question]");
                }
            }
            messages.push(json!(Message::system("Be concise")));
        },
    ];

    for edit in cases {
        let long = "word ".repeat(200);
        let llm = mock(&["old reply", &long, "short"]);
        let chain = GuardrailChain::new()
            .add(LengthGuardrail::new().max(100))
            .config(on_failure(GuardrailAction::Retry));
        let edited = hook(HookEvent::BeforeLlm, move |input| {
            let mut messages = input.extra[MESSAGES].as_array().unwrap().clone();
            edit(&mut messages);
            change(MESSAGES, json!(messages))
        });
        let agent = agent(&llm)
            .hooks(edited)
            .output_guardrails(chain)
            .context_config(
                ContextConfig::new()
                    .max_tokens(300)
                    .output_reserve_pct(0.0),
            )
            .build()
            .unwrap();
        agent.chat("earlier turn").await.unwrap();
        let answer = agent.chat("my secret prompt").await.unwrap();
        assert_eq!(answer, "short");
        let last = llm.requests().pop().unwrap();
        assert!(
            last.iter()
                .any(|m| m.role == Role::User && m.content == "[redacted question]"),
            "{last:?}"
        );
    }
}
