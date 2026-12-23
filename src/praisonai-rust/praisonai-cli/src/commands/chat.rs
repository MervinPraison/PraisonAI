//! Interactive chat command

use std::io::{self, BufRead, IsTerminal};
use std::process::ExitCode;

use anyhow::{Context, Result};
use praisonai::Agent;
use tokio::sync::mpsc;

use super::{ask, Show};
use crate::output::{self, StdoutClosed};

/// Exit code of a program ended by Ctrl-C (128 + SIGINT).
const INTERRUPTED: u8 = 130;

/// Run a chat session.
///
/// With a terminal as input a failed or interrupted answer returns to the
/// prompt. With a pipe or file there is nobody to react: Ctrl-C ends the
/// session, and any failed turn makes the exit code nonzero.
pub async fn run(model: String, instructions: Option<String>, verbose: bool) -> Result<ExitCode> {
    let agent = Agent::new()
        .name("assistant")
        .instructions(instructions.unwrap_or_else(|| {
            "You are a helpful AI assistant. Be concise and helpful.".to_string()
        }))
        .model(model)
        .build()?;

    let interactive = io::stdin().is_terminal();
    if interactive {
        output::note_line(&format!("PraisonAI Chat (model: {})", agent.model()));
        output::note_line("Type '/help' for commands, 'exit' or Ctrl-D to end the session.\n");
    }

    let mut lines = read_lines();
    // From its first use on, Ctrl-C no longer ends the process by itself.
    let mut interrupt = Box::pin(tokio::signal::ctrl_c());
    let mut failed_turns = 0usize;

    loop {
        if interactive {
            output::note("You: ");
        }
        let line = tokio::select! {
            signal = &mut interrupt => {
                signal.context("cannot listen for Ctrl-C")?;
                output::note("\n");
                return Ok(ExitCode::from(INTERRUPTED));
            }
            line = lines.recv() => line,
        };
        let Some(line) = line else {
            // End of input.
            if interactive {
                output::note("\n");
            }
            break;
        };
        let line = line.context("cannot read the input")?;
        let Ok(input) = std::str::from_utf8(&line) else {
            output::note_line("Error: the input is not valid UTF-8; this line was skipped");
            failed_turns += 1;
            continue;
        };

        let input = input.trim();
        match input {
            "" => continue,
            "exit" | "quit" | "/exit" | "/quit" => break,
            "/clear" => {
                agent.clear_memory().await?;
                output::note_line("Conversation cleared.");
                continue;
            }
            "/help" => {
                output::note_line("Commands:");
                output::note_line("  /clear  - Clear conversation history");
                output::note_line("  /help   - Show this help");
                output::note_line("  /exit   - Exit chat (also: exit, quit, Ctrl-D)");
                output::note_line("  Ctrl-C  - Stop the current answer; at the prompt, exit");
                continue;
            }
            _ => {}
        }

        if interactive {
            output::note("\nAssistant: ");
        }
        tokio::select! {
            signal = &mut interrupt => {
                signal.context("cannot listen for Ctrl-C")?;
                if !interactive {
                    return Ok(ExitCode::from(INTERRUPTED));
                }
                // The run was dropped, so the history has no trace of this turn.
                output::note_line("\n(interrupted)");
                interrupt.set(tokio::signal::ctrl_c());
            }
            answer = ask(&agent, input, Show::Stream, verbose) => {
                if let Err(error) = answer {
                    if error.is::<StdoutClosed>() {
                        return Err(error);
                    }
                    output::note_line(&format!("Error: {error:#}"));
                    failed_turns += 1;
                }
            }
        }
        if interactive {
            output::note("\n");
        }
    }

    anyhow::ensure!(
        interactive || failed_turns == 0,
        "{failed_turns} line(s) of input got no answer"
    );
    Ok(ExitCode::SUCCESS)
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
