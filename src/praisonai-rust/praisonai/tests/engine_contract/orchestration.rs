//! Teams, flows and sessions, on top of the same runs.

use praisonai::session::InMemorySessionStore;
use praisonai::workflows::FlowStep;
use praisonai::{
    AgentFlow, AgentTeam, Memory, MemoryConfig, Parallel, Process, Repeat, Route, Session,
};

use super::support::{Reply, Request};
use super::*;

const X: &str = r#"{"query":"x"}"#;

/// Each agent is told its name, and the model answers with it.
fn named(server: &Server, name: &str) -> Agent {
    agent(server).name(name).instructions(name).build().unwrap()
}

fn signed(request: &Request) -> Reply {
    let name = request.with_role("system")[0].to_string();
    if name.starts_with("broken") {
        return Reply::error("400 Bad Request", "no");
    }
    Reply::text(format!("{}, {name}", request.last_user()))
}

#[tokio::test]
async fn a_sequential_team_hands_results_on() {
    let server = Server::answering(signed);
    let team = AgentTeam::new()
        .agent(named(&server, "researcher"))
        .agent(named(&server, "writer"))
        .build();
    let result = team.start("task").await.unwrap();
    assert!(result.ends_with(", writer"), "{result}");
    let requests = server.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].last_user(), "task");
    assert!(requests[1].last_user().contains("task, researcher"));
}

#[tokio::test]
async fn a_sequential_team_stops_at_the_first_failure() {
    let server = Server::answering(signed);
    let team = AgentTeam::new()
        .agent(named(&server, "broken"))
        .agent(named(&server, "writer"))
        .build();
    let error = team.start("task").await.unwrap_err();
    assert!(error.to_string().contains("broken"), "{error}");
    assert_eq!(server.request_count(), 1);
}

#[tokio::test]
async fn a_parallel_team_answers_in_the_order_of_its_agents() {
    let barrier = Arc::new(tokio::sync::Barrier::new(3));
    let server = Server::answering(move |request| signed(request).together(&barrier));
    let team = ["one", "two", "three"]
        .iter()
        .fold(AgentTeam::new().process(Process::Parallel), |team, name| {
            team.agent(named(&server, name))
        })
        .build();
    let result = Box::pin(support::soon("the team", team.start("task")))
        .await
        .unwrap();
    let at = |name: &str| result.find(&format!("task, {name}")).expect(name);
    assert!(at("one") < at("two") && at("two") < at("three"), "{result}");
}

#[tokio::test]
async fn a_flow_runs_its_steps_in_order() {
    let server = Server::answering(signed);
    let arc = |name: &str| Arc::new(named(&server, name));
    let flow = AgentFlow::new()
        .step(FlowStep::Agent(arc("a")))
        .step(FlowStep::Route(Route {
            condition: Box::new(|text| text.ends_with(", a")),
            if_true: arc("b"),
            if_false: Some(arc("wrong")),
        }))
        .step(FlowStep::Repeat(Repeat {
            agent: arc("c"),
            times: 2,
        }))
        .step(FlowStep::Parallel(Parallel {
            agents: vec![arc("d"), arc("e")],
        }));
    assert_eq!(
        flow.run("task").await.unwrap(),
        "task, a, b, c, c, d\n\ntask, a, b, c, c, e"
    );
    assert_eq!(server.request_count(), 6);
}

#[tokio::test]
async fn a_failing_step_ends_the_flow() {
    let server = Server::answering(signed);
    let flow = AgentFlow::new()
        .agent(named(&server, "broken"))
        .agent(named(&server, "b"));
    let error = flow.run("task").await.unwrap_err();
    assert_eq!(
        error.llm_failure().unwrap().kind,
        LlmErrorKind::InvalidRequest
    );
    assert_eq!(server.request_count(), 1);
}

/// A conversation with tools, saved, loaded and continued by another agent,
/// looks to the model as if it had never stopped.
#[tokio::test]
async fn a_session_continues_where_it_stopped() {
    let store = Arc::new(InMemorySessionStore::new());
    let server = Server::script([
        Reply::calls([("call_1", "lookup", X)]),
        Reply::text("one"),
        Reply::text("two"),
        Reply::text("three"),
    ]);
    for (process, prompts) in [["first", "second"].as_slice(), &["third"]]
        .iter()
        .enumerate()
    {
        let mut session = Session::load_from("s", store.clone()).unwrap();
        let mut memory = Memory::in_memory(MemoryConfig::new());
        session.restore_into(&mut memory).await.unwrap();
        let agent = agent(&server)
            .tool(lookup())
            .with_memory(memory)
            .build()
            .unwrap();
        for prompt in *prompts {
            turn(&agent, MODES[process], prompt).await.unwrap();
            session
                .sync_history(&agent.history().await.unwrap())
                .unwrap();
        }
    }
    let requests = server.requests();
    let before = requests[2].messages();
    let after = requests[3].messages();
    assert_eq!(&after[..before.len()], before);
    assert_eq!(requests[3].with_role("user"), ["first", "second", "third"]);
    assert_eq!(requests[3].with_role("assistant"), ["", "one", "two"]);
    let session = Session::load_from("s", store).unwrap();
    assert_eq!(session.message_count(), 8);
}
