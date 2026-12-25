//! CLI command implementations

pub mod chat;
pub mod jobs;
pub mod prompt;
pub mod run;

use anyhow::Result;
use futures::StreamExt;
use praisonai::{Agent, AgentEvent, RunOutput};

use crate::output;

/// Exit code of a program ended by Ctrl-C (128 + SIGINT).
pub const INTERRUPTED: u8 = 130;

/// Where the text of a run goes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Show {
    /// To stdout, as it arrives.
    Stream,
    /// Nowhere. The caller uses the returned output.
    Nothing,
}

/// Run one prompt. Every command that talks to a model goes through here.
///
/// Warns on stderr when the answer is incomplete.
pub async fn ask(agent: &Agent, prompt: &str, show: Show, verbose: bool) -> Result<RunOutput> {
    let mut events = agent.execute_stream(prompt);
    let mut line_open = false;
    let outcome = loop {
        match events.next().await {
            Some(Ok(AgentEvent::TextDelta(text))) if show == Show::Stream => {
                if !text.is_empty() {
                    line_open = !text.ends_with('\n');
                }
                output::answer(text).await?;
            }
            Some(Ok(AgentEvent::Completed(output))) => break Ok(output),
            Some(Ok(_)) => {}
            Some(Err(error)) => break Err(error.into()),
            None => break Err(anyhow::anyhow!("the run ended without a result")),
        }
    };
    // Also after a failure, so that the error starts on a line of its own.
    let line_ended = if line_open {
        output::answer("\n").await
    } else {
        Ok(())
    };
    // Reported first: a closed stdout must not hide a failed run.
    let run = outcome?;
    line_ended?;

    let name = agent.name();
    if run.content.trim().is_empty() {
        let reason = match run.finish_reason.as_deref() {
            Some("length" | "max_tokens") => Some("the model used up its tokens before it"),
            Some("content_filter") => Some("the provider's content filter stopped it"),
            _ => None,
        };
        if let Some(reason) = reason {
            anyhow::bail!("{name:?} gave no answer: {reason}");
        }
    }
    match run.finish_reason.as_deref() {
        Some("length" | "max_tokens") => output::note_line(&format!(
            "warning: the answer of {name:?} is incomplete: it was cut off at the token limit"
        )).await,
        Some("content_filter") => output::note_line(&format!(
            "warning: the answer of {name:?} is incomplete: the provider's content filter stopped it"
        )).await,
        _ => {}
    }
    if verbose {
        let tokens = match &run.usage {
            Some(usage) => format!(
                "{} prompt + {} completion tokens",
                usage.prompt_tokens, usage.completion_tokens
            ),
            None => "token usage not reported".to_string(),
        };
        output::note_line(&format!("[{name}] {}: {tokens}", agent.model())).await;
    }
    Ok(run)
}
