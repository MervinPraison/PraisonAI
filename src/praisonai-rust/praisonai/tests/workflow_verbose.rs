//! In its own test binary, because display callbacks are global to the process.

use std::sync::{Arc, Mutex};

use praisonai::{register_display_callback, Agent, AgentTeam, DisplayType, MockLlmProvider};

#[tokio::test]
async fn a_verbose_team_reports_each_agent() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    register_display_callback(DisplayType::Interaction, move |event| {
        let entry = (event.agent_name.clone(), event.content.clone());
        // The tests here run at the same time and share the callbacks.
        if entry.0.as_deref() == Some("writer") {
            log.lock().unwrap().push(entry);
        }
    });

    for (verbose, reported) in [(false, 0), (true, 1)] {
        let llm = Arc::new(MockLlmProvider::with_response("hello"));
        let agent = Agent::new().name("writer").llm_provider(llm);
        let team = AgentTeam::new()
            .agent(agent.build().unwrap())
            .verbose(verbose)
            .build();
        team.start("go").await.unwrap();
        assert_eq!(seen.lock().unwrap().len(), reported);
    }
    let last = seen.lock().unwrap().pop().unwrap();
    assert_eq!(last, (Some("writer".to_string()), "hello".to_string()));
}

#[tokio::test]
async fn a_panicking_display_callback_does_not_end_the_team() {
    register_display_callback(DisplayType::Generating, |_| panic!("callback bug"));
    let llm = Arc::new(MockLlmProvider::with_response("hello"));
    let agent = Agent::new().name("other").llm_provider(llm);
    let team = AgentTeam::new().agent(agent.build().unwrap()).verbose(true);
    assert_eq!(team.build().start("go").await.unwrap(), "hello");
}
