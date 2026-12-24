//! A temperature that the model does not take must not vanish without a word.

use std::io::Write;
use std::sync::{Arc, Mutex};

use praisonai::llm::provider_for;
use praisonai::{Agent, LlmConfig, OpenAiProvider};

#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// How many warnings `work` logs about a temperature.
fn warnings(work: impl FnOnce()) -> usize {
    let log = Log::default();
    let writer = log.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::WARN)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, work);
    let logged = String::from_utf8(log.0.lock().unwrap().clone()).unwrap();
    assert!(!logged.contains("SECRET"), "{logged}");
    logged.matches("has no effect").count()
}

#[test]
fn an_ignored_temperature_gives_one_warning() {
    let config = |model: &str, effort: Option<&str>| {
        let mut config = LlmConfig::new(model).api_key("SECRET");
        config.reasoning_effort = effort.map(str::to_string);
        config
    };
    for (model, effort, expected) in [
        ("o3", None, 1),
        ("gpt-5.4", Some("none"), 1),
        ("gpt-6-luna", Some("low"), 1),
        ("gpt-6-luna", Some("none"), 0),
        ("gpt-6-luna", None, 0),
        ("gpt-4o", None, 0),
        ("some-other-model", None, 0),
    ] {
        let config = config(model, effort);
        let set = config.clone().temperature(0.5);
        let both_apis = [
            warnings(|| drop(provider_for(set.clone()))),
            warnings(|| drop(OpenAiProvider::new(set))),
        ];
        assert_eq!(both_apis, [expected; 2], "{model} {effort:?}");
        // Nobody chose the default one.
        assert_eq!(warnings(|| drop(provider_for(config))), 0, "{model}");
    }
}

#[test]
fn building_an_agent_warns() {
    let agent = Agent::new().api_key("SECRET").model("o3").temperature(0.5);
    assert_eq!(warnings(|| drop(agent.build().unwrap())), 1);
}
