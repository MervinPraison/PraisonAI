//! CLI command implementations

pub mod chat;
pub mod jobs;
pub mod prompt;
pub mod run;

use std::num::NonZeroU32;

use anyhow::Result;
use futures::StreamExt;
use praisonai::llm::DEFAULT_MODEL;
use praisonai::parity::config_loader::load_config;
use praisonai::{Agent, AgentEvent, ImageInput, LlmConfig, RunOutput};

use crate::output;

/// Exit code of a program ended by Ctrl-C (128 + SIGINT).
pub const INTERRUPTED: u8 = 130;

/// The options about the model, for every command that asks one.
#[derive(clap::Args)]
pub struct ModelArgs {
    #[arg(short, long, global = true, help = format!(
        "Model to use. In a workflow, for agents that name none. Not for `jobs`, where the \
         request names it. Default: `model` under [defaults] in the PraisonAI config file, \
         else {DEFAULT_MODEL}"
    ))]
    pub model: Option<String>,

    /// How much a reasoning model thinks: none, low, medium, high, or another
    /// level that the model knows
    #[arg(long, global = true, value_name = "LEVEL")]
    reasoning_effort: Option<String>,

    /// The most tokens of one reply. Reasoning counts too
    #[arg(long, global = true, value_name = "N")]
    max_tokens: Option<NonZeroU32>,

    /// Let the server choose HTTP/2
    #[arg(long, global = true)]
    http2: bool,
}

impl ModelArgs {
    /// Whether any model option is set.
    pub fn has_settings(&self) -> bool {
        self.model.is_some()
            || self.reasoning_effort.is_some()
            || self.max_tokens.is_some()
            || self.http2
    }

    /// The model and its settings: the options first, then `[defaults]` of the
    /// config files that the Python SDK reads too, then the built-in defaults.
    pub async fn llm_config(self, verbose: bool) -> Result<LlmConfig> {
        let defaults = load_config()?.defaults;
        let is_set = |value: &String| !value.trim().is_empty();
        let from_file = defaults.model.filter(is_set);
        if let (None, Some(model), true) = (&self.model, &from_file, verbose) {
            output::note_line(&format!("Model {model:?} comes from the config file")).await;
        }
        let model = self.model.or(from_file);
        let mut config = LlmConfig::new(model.unwrap_or_else(|| DEFAULT_MODEL.to_string()));
        // The key belongs to that server. Alone it could go to another vendor's.
        // An empty one stays: it means that no key is sent.
        if let Some(base_url) = defaults.base_url.filter(is_set) {
            config.base_url = Some(base_url);
            config.api_key = defaults.api_key;
        } else if defaults.api_key.is_some_and(|key| !key.trim().is_empty()) {
            let warning =
                "warning: api_key in the config file is not used, because it has no base_url";
            output::note_line(warning).await;
        }
        config.reasoning_effort = self.reasoning_effort;
        config.max_tokens = self.max_tokens.map(NonZeroU32::get);
        config.http2 = self.http2;
        Ok(config)
    }
}

/// Where the text of a run goes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Show {
    /// To stdout, as it arrives.
    Stream,
    /// Nowhere. The caller uses the returned output.
    Nothing,
}

/// Run one prompt without images.
pub async fn ask(agent: &Agent, prompt: &str, show: Show, verbose: bool) -> Result<RunOutput> {
    ask_about(agent, prompt, Vec::new(), show, verbose).await
}

/// Run one prompt. Every command that talks to a model goes through here.
///
/// Warns on stderr when the answer is incomplete.
pub async fn ask_about(
    agent: &Agent,
    prompt: &str,
    images: Vec<ImageInput>,
    show: Show,
    verbose: bool,
) -> Result<RunOutput> {
    let mut events = agent.execute_stream_with_images(prompt, images);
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
