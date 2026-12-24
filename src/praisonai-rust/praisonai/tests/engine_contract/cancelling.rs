//! Dropping a run stops it: the socket is closed, no more tools run, and the
//! agent is as it was before.

use tokio::sync::mpsc;

use super::support::{soon, End, Reply};
use super::*;

const X: &str = r#"{"query":"x"}"#;

/// Start a run, and drop it once `moment` has come.
async fn drop_when(agent: &Agent, mode: Mode, moment: impl Future<Output = ()>) {
    tokio::select! {
        biased;
        () = moment => {}
        output = turn(agent, mode, "cancelled") => panic!("the run ended: {output:?}"),
    }
}

async fn assert_unharmed(server: &Server, agent: &Agent, mode: Mode) {
    assert!(agent.history().await.unwrap().is_empty());
    let before = server.request_count();
    server.then([Reply::text("hello")]);
    assert_eq!(turn(agent, mode, "again").await.unwrap().content, "hello");
    let requests = server.requests();
    assert_eq!(
        requests.len(),
        before + 1,
        "nothing went on in the background"
    );
    assert_eq!(requests[before].with_role("user"), ["again"]);
}

#[tokio::test]
async fn while_waiting_for_the_model() {
    for mode in MODES {
        for reply in [
            Reply::nothing(End::Hang),
            Reply::text("half a sentence").cut(End::Hang),
        ] {
            let server = Server::script([reply]);
            // Retries are on: a dropped run must not come back.
            let agent = with_llm(llm(&server).max_retries(2)).build().unwrap();
            drop_when(&agent, mode, server.arrived(1)).await;
            server.hung_up(1).await;
            assert_unharmed(&server, &agent, mode).await;
        }
    }
}

/// After text was delivered, by a reader who stops listening.
#[tokio::test]
async fn while_reading_a_stream() {
    let server = Server::script([Reply::text("half a sentence").cut(End::Hang)]);
    let agent = agent(&server).build().unwrap();
    let mut events = agent.execute_stream("cancelled");
    assert!(soon("text", events.next()).await.unwrap().is_ok());
    drop(events);
    server.hung_up(1).await;
    assert_unharmed(&server, &agent, Mode::Stream).await;
}

/// During the wait before a retry.
#[tokio::test]
async fn while_waiting_to_retry() {
    for mode in MODES {
        let limited = Reply::raw("429 Too Many Requests", "text/plain", ["later"]);
        let server = Server::script([limited.header("retry-after: 30").then(End::Hang)]);
        let agent = with_llm(llm(&server).max_retries(2)).build().unwrap();
        drop_when(&agent, mode, server.arrived(1)).await;
        assert_unharmed(&server, &agent, mode).await;
    }
}

#[tokio::test]
async fn while_a_tool_runs() {
    for mode in MODES {
        // Reports its start, and its end when it is dropped.
        let (report, mut reports) = mpsc::unbounded_channel();
        let slow = tool("slow", move |_| {
            struct Stopped(mpsc::UnboundedSender<&'static str>);
            impl Drop for Stopped {
                fn drop(&mut self) {
                    let _ = self.0.send("stopped");
                }
            }
            let report = report.clone();
            async move {
                report.send("started").unwrap();
                let _stopped = Stopped(report);
                std::future::pending().await
            }
        });
        let server = Server::script([Reply::calls([
            ("a", "slow", X),
            ("b", "slow", X),
            ("c", "slow", X),
        ])]);
        let agent = agent(&server)
            .tool(Arc::clone(&slow))
            .max_parallel_tools(2)
            .build()
            .unwrap();
        drop_when(&agent, mode, async {
            for _ in 0..2 {
                assert_eq!(soon("a tool", reports.recv()).await, Some("started"));
            }
        })
        .await;
        for _ in 0..2 {
            assert_eq!(
                soon("the end of a tool", reports.recv()).await,
                Some("stopped")
            );
        }
        assert_unharmed(&server, &agent, mode).await;
        assert_eq!(slow.calls().len(), 2, "the third call never starts");
        assert!(reports.try_recv().is_err());
    }
}

/// A tool ran, then the run is dropped during the follow-up call.
#[tokio::test]
async fn after_a_tool_ran() {
    for mode in MODES {
        let server = Server::script([
            Reply::calls([("a", "lookup", X)]),
            Reply::nothing(End::Hang),
        ]);
        let lookup = lookup();
        let agent = agent(&server).tool(Arc::clone(&lookup)).build().unwrap();
        drop_when(&agent, mode, server.arrived(2)).await;
        server.hung_up(1).await;
        assert_eq!(lookup.calls().len(), 1);
        assert_unharmed(&server, &agent, mode).await;
    }
}

/// The history before the dropped run is still there after it.
#[tokio::test]
async fn keeps_the_turns_before_it() {
    for mode in MODES {
        let server = Server::script([
            Reply::text("one"),
            Reply::nothing(End::Hang),
            Reply::text("three"),
        ]);
        let agent = agent(&server).build().unwrap();
        turn(&agent, mode, "first").await.unwrap();
        drop_when(&agent, mode, server.arrived(2)).await;
        turn(&agent, mode, "third").await.unwrap();
        let requests = server.requests();
        assert_eq!(requests[2].with_role("user"), ["first", "third"]);
        assert_eq!(requests[2].with_role("assistant"), ["one"]);
    }
}

/// A stream that nobody reads costs nothing.
#[tokio::test]
async fn before_it_starts() {
    let server = Server::script([]);
    let agent = agent(&server).build().unwrap();
    drop(agent.execute_stream("cancelled"));
    drop(agent.execute("cancelled"));
    assert_eq!(server.request_count(), 0);
    assert_unharmed(&server, &agent, Mode::Stream).await;
}
