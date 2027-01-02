//! Interactive chat command

use std::io::{self, BufRead, IsTerminal};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use praisonai::{Agent, FileSessionStore, LlmConfig};
use tokio::sync::mpsc;
use tokio::time::timeout;

use super::{ask, Show, INTERRUPTED};
use crate::output::{self, StdoutClosed};

const PROMPT: &str = "You: ";
const PROMPT_AFTER_INTERRUPT: &str = "\n(interrupted)\n\nYou: ";

const HELP: &str = "Commands:
  /clear  - Clear conversation history
  /help   - Show this help
  /exit   - Exit chat (also: exit, quit, Ctrl-D)
  Ctrl-C  - Stop the current answer; at the prompt, exit";

/// Run a chat session.
///
/// With a terminal as input a failed or interrupted answer returns to the
/// prompt. With a pipe or file there is nobody to react: Ctrl-C ends the
/// session, and any failed turn makes the exit code nonzero.
pub async fn run(
    config: LlmConfig,
    instructions: Option<String>,
    session: Option<String>,
    verbose: bool,
) -> Result<ExitCode> {
    let mut builder = Agent::new()
        .name("assistant")
        .instructions(instructions.unwrap_or_else(|| {
            "You are a helpful AI assistant. Be concise and helpful.".to_string()
        }))
        .llm_config(config);
    if let Some(session_id) = session {
        builder = builder
            .session_id(session_id)
            .session_store(Arc::new(session_store()));
    }
    let agent = builder.build()?;

    let interactive = io::stdin().is_terminal();
    if interactive {
        output::note_line(&format!("PraisonAI Chat (model: {})", agent.model())).await;
        output::note_line("Type '/help' for commands, 'exit' or Ctrl-D to end the session.\n")
            .await;
    }

    let mut lines = read_lines();
    // From its first use on, Ctrl-C no longer ends the process by itself. So
    // everything below that can wait, output too, is raced against it.
    let mut interrupt = Box::pin(tokio::signal::ctrl_c());
    let mut failed_turns = 0usize;
    let mut prompt = PROMPT;

    loop {
        let input = tokio::select! {
            signal = &mut interrupt => {
                signal.context("cannot listen for Ctrl-C")?;
                // Only for looks, so do not wait for a reader that has stopped.
                let _ = timeout(Duration::from_millis(100), output::note("\n")).await;
                return Ok(ExitCode::from(INTERRUPTED));
            }
            input = next_input(&agent, &mut lines, interactive.then_some(prompt), &mut failed_turns) => input?,
        };
        let Some(input) = input else { break };
        prompt = PROMPT;

        let turn = async {
            if interactive {
                output::note("\nAssistant: ").await;
            }
            let answer = ask(&agent, &input, Show::Stream, verbose).await;
            match &answer {
                Err(error) if !error.is::<StdoutClosed>() => {
                    output::note_line(&format!("Error: {error:#}")).await;
                }
                _ => {}
            }
            if interactive {
                output::note("\n").await;
            }
            answer
        };
        tokio::select! {
            signal = &mut interrupt => {
                signal.context("cannot listen for Ctrl-C")?;
                if !interactive {
                    return Ok(ExitCode::from(INTERRUPTED));
                }
                // The run was dropped, so the history has no trace of this turn.
                prompt = PROMPT_AFTER_INTERRUPT;
                interrupt.set(tokio::signal::ctrl_c());
            }
            answer = turn => match answer {
                Ok(_) => {}
                // Not a failure, but earlier ones still count below.
                Err(error) if error.is::<StdoutClosed>() => break,
                Err(_) => failed_turns += 1,
            }
        }
    }

    anyhow::ensure!(
        interactive || failed_turns == 0,
        "{failed_turns} line(s) of input got no answer"
    );
    Ok(ExitCode::SUCCESS)
}

/// The next question for the agent, or `None` at the end of the session.
/// Carries out commands, and counts lines that cannot be read as failed.
///
/// `prompt` is shown first, if there is somebody to see it.
async fn next_input(
    agent: &Agent,
    lines: &mut mpsc::Receiver<io::Result<Vec<u8>>>,
    mut prompt: Option<&str>,
    failed_turns: &mut usize,
) -> Result<Option<String>> {
    loop {
        if let Some(text) = &mut prompt {
            output::note(*text).await;
            *text = PROMPT;
        }
        let Some(line) = lines.recv().await else {
            // End of input.
            if prompt.is_some() {
                output::note("\n").await;
            }
            return Ok(None);
        };
        let line = line.context("cannot read the input")?;
        let Ok(input) = std::str::from_utf8(&line) else {
            *failed_turns += 1;
            output::note_line("Error: the input is not valid UTF-8; this line was skipped").await;
            continue;
        };

        match input.trim() {
            "" => {}
            "exit" | "quit" | "/exit" | "/quit" => return Ok(None),
            "/clear" => match agent.clear_memory().await {
                Ok(()) => output::note_line("Conversation cleared.").await,
                Err(error) => {
                    *failed_turns += 1;
                    output::note_line(&format!("Error: {error:#}")).await;
                }
            },
            "/help" => output::note_line(HELP).await,
            input => return Ok(Some(input.to_string())),
        }
    }
}

fn session_store() -> FileSessionStore {
    match std::env::var_os("PRAISONAI_HOME") {
        Some(home) if !home.is_empty() => {
            FileSessionStore::with_dir(std::path::PathBuf::from(home).join("sessions"))
        }
        _ => FileSessionStore::new(),
    }
}

/// Read stdin on a thread of its own, line by line, as raw bytes.
///
/// Not on Tokio's blocking pool: a pending read there keeps the runtime, and so
/// the process, from ending until the next line arrives.
fn read_lines() -> mpsc::Receiver<io::Result<Vec<u8>>> {
    let (sender, receiver) = mpsc::channel(1);
    std::thread::spawn(move || {
        let mut stdin = io::stdin().lock();
        loop {
            let mut line = Vec::new();
            let item = match stdin.read_until(b'\n', &mut line) {
                Ok(0) => return,
                Ok(_) => Ok(line),
                Err(error) => Err(error),
            };
            let last = item.is_err();
            if sender.blocking_send(item).is_err() || last {
                return;
            }
        }
    });
    receiver
}
