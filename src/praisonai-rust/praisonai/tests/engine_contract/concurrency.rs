//! Many runs, on many runtimes, without mix-ups.

use std::collections::HashSet;

use futures::future::join_all;
use tokio::runtime::{Builder, Runtime};
use tokio::sync::Barrier;

use super::support::{soon, Reply, Request};
use super::*;

/// The model of these tests: look up the question, then answer with the result,
/// so that a mix-up of requests, tools or results shows in the answer.
fn echo(request: &Request) -> Reply {
    match request.last_message()["role"].as_str() {
        Some("tool") => Reply::text(format!(
            "{} -> {}",
            request.last_user(),
            request.last_message()["content"].as_str().unwrap()
        )),
        _ => {
            let arguments = json!({"query": request.last_user()}).to_string();
            Reply::calls([("call_1", "echo", arguments.as_str())])
        }
    }
}

fn echo_tool() -> Arc<TestTool> {
    tool(
        "echo",
        |arguments| async move { Ok(arguments["query"].clone()) },
    )
}

fn echoed(prompt: &str) -> String {
    format!("{prompt} -> \"{prompt}\"")
}

/// These tests open many files. One at a time, so that they fit in the limit.
fn alone() -> std::sync::MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `wanted`, or fewer where the open file limit is low (macOS: 256), leaving
/// room for the tests of the other modules.
fn at_most(wanted: usize, files_each: usize) -> usize {
    let limit = std::process::Command::new("sh")
        .args(["-c", "ulimit -n"])
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|limit| limit.trim().parse::<usize>().ok())
        .unwrap_or(usize::MAX);
    wanted.min(limit.saturating_sub(130) / files_each).max(5)
}

fn multi_thread() -> Runtime {
    Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap()
}

fn current_thread() -> Runtime {
    Builder::new_current_thread().enable_all().build().unwrap()
}

/// 300 agents, all with a request in flight at the same moment.
#[test]
fn many_agents_at_once() {
    let _alone = alone();
    for runtime in [multi_thread(), current_thread()] {
        let count = at_most(300, 2);
        let barrier = Arc::new(Barrier::new(count));
        let server =
            Server::answering(
                move |request| match request.last_message()["role"] == "tool" {
                    true => echo(request),
                    false => echo(request).together(&barrier),
                },
            );
        runtime.block_on(async {
            let echo_tool = echo_tool();
            let runs = (0..count).map(|number| {
                let agent = agent(&server).tool(Arc::clone(&echo_tool)).build().unwrap();
                tokio::spawn(async move {
                    let prompt = format!("question {number}");
                    let mode = MODES[number % 2];
                    let output = turn(&agent, mode, &prompt).await.unwrap();
                    assert_eq!(output.content, echoed(&prompt));
                    assert_eq!(agent.history().await.unwrap().len(), 4);
                })
            });
            for run in join_all(runs).await {
                run.unwrap();
            }
            assert_eq!(echo_tool.calls().len(), count);
        });
        assert_eq!(server.request_count(), 2 * count);
    }
}

/// 50 runs overlap on one agent. Each gets its own answer, and the history holds
/// every turn whole.
#[test]
fn many_runs_on_one_agent() {
    let _alone = alone();
    for runtime in [multi_thread(), current_thread()] {
        let count = at_most(50, 2);
        let barrier = Arc::new(Barrier::new(count));
        let server =
            Server::answering(
                move |request| match request.last_message()["role"] == "tool" {
                    true => echo(request),
                    false => echo(request).together(&barrier),
                },
            );
        runtime.block_on(async {
            let agent = agent(&server)
                .tool(echo_tool())
                .memory_config(praisonai::MemoryConfig::new().max_messages(1_000))
                .build()
                .unwrap();
            let agent = Arc::new(agent);
            let runs = (0..count).map(|number| {
                let agent = Arc::clone(&agent);
                tokio::spawn(async move {
                    let prompt = format!("question {number}");
                    let output = turn(&agent, MODES[number % 2], &prompt).await.unwrap();
                    assert_eq!(output.content, echoed(&prompt));
                })
            });
            for run in join_all(runs).await {
                run.unwrap();
            }

            let history = agent.history().await.unwrap();
            assert_eq!(history.len(), 4 * count);
            let mut seen = HashSet::new();
            for turn in history.chunks(4) {
                let prompt = &turn[0].content;
                assert!(seen.insert(prompt.clone()), "{prompt} is stored twice");
                assert_eq!(turn[2].content, format!("\"{prompt}\""));
                assert_eq!(turn[3].content, echoed(prompt));
            }
        });
    }
}

/// A pooled connection belongs to the runtime that opened it and dies with it.
#[test]
fn an_agent_moves_between_runtimes() {
    let _alone = alone();
    let server = Server::answering(echo);
    // Built outside of any runtime.
    let agent = agent(&server).tool(echo_tool()).build().unwrap();
    for number in 0..6 {
        let runtime = if number % 2 == 0 {
            multi_thread()
        } else {
            current_thread()
        };
        for mode in MODES {
            let prompt = format!("question {number} {mode:?}");
            let output = runtime.block_on(turn(&agent, mode, &prompt)).unwrap();
            assert_eq!(output.content, echoed(&prompt));
        }
        // The runtime ends here, with its idle connections.
    }
    let requests = server.requests();
    assert_eq!(requests.last().unwrap().with_role("user").len(), 12);
    let connections: HashSet<_> = requests.iter().map(|r| r.connection).collect();
    // Not exactly 6: another test may push this runtime's client out of the cache.
    assert!(connections.len() >= 6, "a connection outlived its runtime");
}

/// One agent and one agent each, used from several live runtimes at once. More
/// runtimes than clients are cached for, so that eviction happens too.
#[test]
fn agents_work_on_several_runtimes_at_the_same_time() {
    let _alone = alone();
    // A runtime has about four files of its own, and a connection two.
    let runtimes = at_most(40, 6);
    let server = Server::answering(echo);
    let shared = agent(&server).tool(echo_tool()).build().unwrap();
    // All runtimes live until all are done.
    let done = std::sync::Barrier::new(runtimes);
    std::thread::scope(|scope| {
        for number in 0..runtimes {
            let (server, shared, done) = (&server, &shared, &done);
            scope.spawn(move || {
                let runtime = current_thread();
                let own = agent(server).tool(echo_tool()).build().unwrap();
                let results = runtime.block_on(async {
                    let mut results = Vec::new();
                    for (kind, agent) in [("own", &own), ("shared", shared), ("own", &own)] {
                        let prompt = format!("{kind} {number}");
                        let output = turn(agent, MODES[number % 2], &prompt).await;
                        results.push((prompt, output.map(|output| output.content)));
                    }
                    results
                });
                done.wait();
                for (prompt, content) in results {
                    assert_eq!(content.unwrap(), echoed(&prompt));
                }
            });
        }
    });
    assert_eq!(server.request_count(), runtimes * 3 * 2);
}

/// Cancelled and failing neighbours do not disturb the others.
#[test]
fn trouble_stays_where_it_is() {
    let _alone = alone();
    let server = Server::answering(|request| match request.last_user() {
        prompt if prompt.starts_with("fail") => Reply::error("400 Bad Request", "no"),
        prompt if prompt.starts_with("hang") => Reply::nothing(support::End::Hang),
        _ => echo(request),
    });
    multi_thread().block_on(async {
        let agent = Arc::new(agent(&server).tool(echo_tool()).build().unwrap());
        let runs: Vec<_> = (0..45)
            .map(|number| {
                let agent = Arc::clone(&agent);
                let prompt = format!("{} {number}", ["fail", "hang", "work"][number % 3]);
                tokio::spawn(async move {
                    let result = turn(&agent, MODES[number % 2], &prompt).await;
                    (prompt, result.map(|output| output.content))
                })
            })
            .collect();
        // 15 fail, 15 hang, 15 work with two requests each.
        server.arrived(60).await;
        for (number, run) in runs.into_iter().enumerate() {
            if number % 3 == 1 {
                run.abort();
                continue;
            }
            let (prompt, result) = soon("a run", run).await.unwrap();
            match result {
                Ok(content) => assert_eq!(content, echoed(&prompt)),
                Err(_) => assert!(prompt.starts_with("fail"), "{prompt}"),
            }
        }
        server.hung_up(15).await;
        let history = agent.history().await.unwrap();
        assert_eq!(history.len(), 15 * 4);
        assert!(history
            .chunks(4)
            .all(|turn| turn[0].content.starts_with("work")));
    });
}
