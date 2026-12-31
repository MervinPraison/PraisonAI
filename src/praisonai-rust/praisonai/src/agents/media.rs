//! What the media agents share: an authenticated endpoint and reading the
//! files and URLs they are given.

use std::path::Path;
use std::time::Duration;

use base64::Engine as _;
use reqwest::multipart::Form;
use reqwest::{RequestBuilder, Url};
use serde_json::Value;
use tokio::io::AsyncReadExt;

use super::text::unusable;
use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::llm::{self, ImageInput};

const MISTRAL_BASE_URL: &str = "https://api.mistral.ai/v1";

/// Largest image or document sent inside a request.
const MAX_INLINE_BYTES: u64 = 50 * 1024 * 1024;

/// A provider's API: where it is and how to sign in. Nothing is retried here,
/// because a repeated generation is paid for twice; callers can decide with
/// [`Error::is_retryable`].
pub(super) struct Endpoint {
    base: Url,
    key: Option<String>,
    timeout: Duration,
    /// Set when requests go to the provider itself and not to a gateway.
    provider: Option<&'static str>,
}

impl Endpoint {
    /// OpenAI, or the compatible server at `api_base` / `OPENAI_BASE_URL`.
    pub fn openai(api_base: Option<&str>, api_key: Option<&str>, timeout: u32) -> Result<Self> {
        let base = parse_base(&llm::resolve_base_url(api_base))?;
        let provider = llm::is_openai_host(&base).then_some("openai");
        Self::new(base, provider, api_key, "OPENAI_API_KEY", timeout)
    }

    /// Mistral, or a server at `api_base` with the same OCR endpoint.
    pub fn mistral(api_base: Option<&str>, api_key: Option<&str>, timeout: u32) -> Result<Self> {
        let given = api_base.filter(|url| !url.trim().is_empty());
        let base = parse_base(given.unwrap_or(MISTRAL_BASE_URL))?;
        let provider = (base.host_str() == Some("api.mistral.ai")).then_some("mistral");
        Self::new(base, provider, api_key, "MISTRAL_API_KEY", timeout)
    }

    /// As for chat: a blank explicit key means "no key", and only the provider
    /// itself always needs one.
    fn new(
        base: Url,
        provider: Option<&'static str>,
        api_key: Option<&str>,
        key_name: &str,
        timeout: u32,
    ) -> Result<Self> {
        if timeout == 0 {
            return Err(Error::config("timeout must be at least 1 second"));
        }
        let key = api_key
            .map(str::to_string)
            .or_else(|| std::env::var(key_name).ok())
            .map(|key| key.trim().to_string())
            .filter(|key| !key.is_empty());
        if provider.is_some() && key.is_none() {
            let message = format!("{key_name} not set");
            return Err(LlmFailure::new(LlmErrorKind::Authentication, message).into());
        }
        Ok(Self {
            base,
            key,
            timeout: Duration::from_secs(timeout.into()),
            provider,
        })
    }

    /// Whether requests go to the provider itself.
    pub fn is_official(&self) -> bool {
        self.provider.is_some()
    }

    /// The model name to send. The provider wants it without its own prefix;
    /// gateways route on the prefix and get it as given.
    pub fn model<'a>(&self, model: &'a str) -> Result<&'a str> {
        let Some(provider) = self.provider else {
            return Ok(model);
        };
        let bare = model
            .strip_prefix(provider)
            .and_then(|rest| rest.strip_prefix('/'))
            .unwrap_or(model);
        if bare.contains('/') {
            return Err(Error::config(format!(
                "model {model:?} is not one of {provider}. Set api_base to a server that offers it"
            )));
        }
        Ok(bare)
    }

    pub async fn post_json(&self, path: &[&str], body: &Value) -> Result<Vec<u8>> {
        self.send(path, |request| request.json(body)).await
    }

    pub async fn post_form(&self, path: &[&str], form: Form) -> Result<Vec<u8>> {
        self.send(path, |request| request.multipart(form)).await
    }

    async fn send(
        &self,
        path: &[&str],
        with_body: impl FnOnce(RequestBuilder) -> RequestBuilder,
    ) -> Result<Vec<u8>> {
        let mut url = self.base.clone();
        url.path_segments_mut()
            .map_err(|()| Error::config("api_base has no path"))?
            .pop_if_empty()
            .extend(path);
        let sent = async {
            let client =
                llm::http_client(llm::DEFAULT_CONNECT_TIMEOUT, true).map_err(llm::transport_failure)?;
            let mut request = client.post(url).timeout(self.timeout);
            if let Some(key) = &self.key {
                llm::warn_if_unencrypted(&self.base);
                request = request.bearer_auth(key);
            }
            let response = with_body(request)
                .send()
                .await
                .map_err(llm::transport_failure)?;
            if !response.status().is_success() {
                return Err(llm::failure_from_response(response, self.timeout).await);
            }
            llm::read_reply(response).await
        };
        sent.await.map_err(|failure| self.clean(failure))
    }

    /// Read a JSON reply; some servers report errors with status 200.
    pub fn parse(&self, reply: &[u8]) -> Result<Value> {
        let json: Value = serde_json::from_slice(reply)
            .map_err(|e| unusable(format!("the reply is not valid JSON: {e}")))?;
        match llm::find_error(&json) {
            Some(error) => Err(self.clean(llm::failure_from_error(error, None))),
            None => Ok(json),
        }
    }

    /// The error to show, without the key.
    pub fn clean(&self, failure: LlmFailure) -> Error {
        llm::sanitize(failure, self.key.as_deref()).into()
    }
}

pub(super) fn parse_base(url: &str) -> Result<Url> {
    Url::parse(url.trim())
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https"))
        .ok_or_else(|| Error::config("api_base must be a full http:// or https:// URL"))
}

/// An image or document as it goes into a request: a URL or a `data:` URI.
pub(super) struct Source {
    pub url: String,
    pub is_image: bool,
}

/// Accept an http(s) URL, a `data:` URI, or the path of a local file. A file
/// is only sent if its content is an image or a PDF, whatever its name says,
/// so that a wrong path cannot upload something else.
pub(super) async fn load_source(source: &str) -> Result<Source> {
    let source = source.trim();
    let lower = source.to_ascii_lowercase();
    if lower.starts_with("data:") {
        let is_image = lower.starts_with("data:image/");
        if !is_image && !lower.starts_with("data:application/pdf") {
            return Err(Error::config("the data: URI is neither an image nor a PDF"));
        }
        let url = source.to_string();
        return Ok(Source { url, is_image });
    }
    if source.contains("://") {
        let url = Url::parse(source)
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https"))
            .ok_or_else(|| Error::config("the source must be an http(s) URL or a file path"))?;
        let path = url.path().to_ascii_lowercase();
        let is_image = [".png", ".jpg", ".jpeg", ".gif", ".webp"]
            .iter()
            .any(|extension| path.ends_with(extension));
        return Ok(Source {
            url: url.into(),
            is_image,
        });
    }
    let bytes = read_file(source, MAX_INLINE_BYTES).await?;
    let mime = mime_type(&bytes)
        .ok_or_else(|| Error::config(format!("{source:?} is not a PNG, JPEG, GIF, WebP or PDF")))?;
    let data = base64::engine::general_purpose::STANDARD.encode(&bytes);
    Ok(Source {
        url: format!("data:{mime};base64,{data}"),
        is_image: mime.starts_with("image/"),
    })
}

impl ImageInput {
    /// Read an image file, or take a web address or `data:` URI as it is. A file
    /// must be a PNG, JPEG, GIF or WebP, whatever its name says, and have at most
    /// 50 MB. Providers allow less; 5 MB is safe everywhere.
    ///
    /// # Errors
    ///
    /// When the file cannot be read, is empty, too large or of another type, and
    /// when an address is one that [`url`](Self::url) refuses.
    pub async fn load(source: &str) -> Result<Self> {
        let url = load_source(source).await?.url;
        if url.starts_with("data:application/pdf") {
            let data = source.trim_start().starts_with("data:");
            let name = if data { "the data: URI" } else { source };
            return Err(Error::config(format!("{name} is a PDF, not an image")));
        }
        Self::url(url)
    }

    /// The image itself: a PNG, JPEG, GIF or WebP.
    ///
    /// ```rust
    /// use praisonai::ImageInput;
    ///
    /// assert!(ImageInput::bytes(b"GIF89a").is_ok());
    /// assert!(ImageInput::bytes(b"plain text").is_err());
    /// ```
    ///
    /// # Errors
    ///
    /// When the data is of another type.
    pub fn bytes(bytes: &[u8]) -> Result<Self> {
        let mime = mime_type(bytes)
            .filter(|mime| mime.starts_with("image/"))
            .ok_or_else(|| Error::config("the data is not a PNG, JPEG, GIF or WebP"))?;
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        Self::url(format!("data:{mime};base64,{data}"))
    }
}

fn mime_type(bytes: &[u8]) -> Option<&'static str> {
    match bytes {
        [0x89, b'P', b'N', b'G', ..] => Some("image/png"),
        [0xFF, 0xD8, 0xFF, ..] => Some("image/jpeg"),
        [b'G', b'I', b'F', b'8', ..] => Some("image/gif"),
        [b'R', b'I', b'F', b'F', _, _, _, _, b'W', b'E', b'B', b'P', ..] => Some("image/webp"),
        [b'%', b'P', b'D', b'F', b'-', ..] => Some("application/pdf"),
        _ => None,
    }
}

/// Read a regular, non-empty file of at most `limit` bytes.
pub(super) async fn read_file(path: impl AsRef<Path>, limit: u64) -> Result<Vec<u8>> {
    let path = path.as_ref();
    let failed = |source: std::io::Error| Error::WithContext {
        context: format!("cannot read {}", path.display()),
        source: Box::new(source.into()),
    };
    // Asked before opening: opening a named pipe waits for a writer.
    if !tokio::fs::metadata(path).await.map_err(failed)?.is_file() {
        return Err(Error::config(format!("{} is not a file", path.display())));
    }
    let file = tokio::fs::File::open(path).await.map_err(failed)?;
    let mut bytes = Vec::new();
    let mut limited = file.take(limit.saturating_add(1));
    limited.read_to_end(&mut bytes).await.map_err(failed)?;
    if bytes.is_empty() {
        return Err(Error::config(format!("{} is empty", path.display())));
    }
    if bytes.len() as u64 > limit {
        return Err(Error::config(format!(
            "{} is larger than the limit of {} MB",
            path.display(),
            limit / (1024 * 1024)
        )));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    use crate::llm::test_server::{Reply, TestServer};
    use crate::llm::MockLlmProvider;
    use tokio::io::AsyncWriteExt;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\nrest";

    fn temp_dir() -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("praisonai-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    fn audio(base_url: &str) -> AudioAgent {
        let config = AudioConfig {
            api_base: Some(base_url.to_string()),
            api_key: Some("sk-secret-key".to_string()),
            ..Default::default()
        };
        AudioAgent::new().config(config).build().unwrap()
    }

    fn image(server: &TestServer, model: &str) -> ImageAgent {
        let mut agent = ImageAgent::new().model(model).build().unwrap();
        agent.config.api_base = Some(server.base_url.clone());
        agent
    }

    fn vision(server: &TestServer) -> VisionAgent {
        let mut agent = VisionAgent::default();
        agent.config.api_base = Some(server.base_url.clone());
        agent
    }

    fn answer(text: &str) -> Reply {
        Reply::json(json!({"choices": [{"message": {"content": text}}]}))
    }

    fn kind(error: Error) -> LlmErrorKind {
        error
            .llm_failure()
            .unwrap_or_else(|| panic!("{error}"))
            .kind
    }

    #[tokio::test]
    async fn an_image_for_a_message_is_checked_by_its_content() {
        let dir = temp_dir();
        let path = dir.join("photo.txt");
        let path = path.to_str().unwrap();
        std::fs::write(path, PNG).unwrap();
        let image = ImageInput::load(path).await.unwrap();
        assert_eq!(image, ImageInput::bytes(PNG).unwrap());
        for other in [&b"%PDF-1.7"[..], b"root:x:0:0", b""] {
            std::fs::write(path, other).unwrap();
            assert!(ImageInput::load(path).await.is_err());
            assert!(ImageInput::bytes(other).is_err());
        }
        std::fs::write(path, "%PDF-1.7").unwrap();
        let error = ImageInput::load(path).await.unwrap_err().to_string();
        assert!(error.contains("photo.txt is a PDF"), "{error}");
        let web = ImageInput::load("https://example.com/a?b=c").await.unwrap();
        assert_eq!(web, ImageInput::url("https://example.com/a?b=c").unwrap());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn speech_writes_what_the_server_sent() {
        let dir = temp_dir();
        let path = dir.join("new/out.mp3");
        let path = path.to_str().unwrap();
        let server = TestServer::start([
            Reply::new("200 OK", "", "ID3 one"),
            Reply::new("200 OK", "", "ID3 two"),
        ])
        .await;
        let mut agent = audio(&server.base_url);
        agent.config.speed = 1.5;
        assert_eq!(agent.speech_async("hello", path).await.unwrap(), path);
        assert_eq!(std::fs::read(path).unwrap(), b"ID3 one");
        agent.speech_async("hello", path).await.unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"ID3 two");

        let requests = server.requests();
        assert!(requests[0].head.starts_with("post /v1/audio/speech "));
        assert!(requests[0].head.contains("bearer sk-secret-key"));
        // A gateway gets the model name with its prefix.
        let expected = json!({
            "model": "openai/tts-1", "input": "hello", "voice": "alloy",
            "response_format": "mp3", "speed": 1.5,
        });
        assert_eq!(requests[0].body, expected);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn a_chat_model_reads_the_text_aloud() {
        let dir = temp_dir();
        let path = dir.join("out.pcm");
        let path = path.to_str().unwrap();
        let reply = |finish_reason: &str, message: Value| {
            Reply::json(json!({"choices": [{"finish_reason": finish_reason, "message": message}]}))
        };
        let audio_of =
            |data: &str| json!({"content": null, "audio": {"data": data, "transcript": "hello"}});
        let server = TestServer::start([
            reply("stop", audio_of("SUQzIG9uZQ==")),
            reply("length", audio_of("SUQzIG9uZQ==")),
            reply("max_tokens", audio_of("SUQzIG9uZQ==")),
            reply("error", audio_of("SUQzIG9uZQ==")),
            reply("content_filter", audio_of("SUQzIG9uZQ==")),
            reply("content_filter", json!({"content": null})),
            reply("stop", json!({"content": "Hello, sk-secret-key!"})),
            reply("stop", json!({"content": null, "refusal": "I will not"})),
            reply("stop", json!({"refusal": "I will not", "audio": {"data": "SUQz"}})),
            reply("stop", audio_of("?")),
            Reply::json(json!({"choices": [{"error": {"message": "busy", "code": 429}}]})),
            Reply::json(json!({"choices": []})),
            Reply::json(json!({"error": {"message": "slow down", "code": 429}})),
        ])
        .await;
        let mut agent = audio(&server.base_url);
        agent.model = "openai/gpt-audio-1.5".into();
        agent.config.response_format = "pcm".into();
        agent.config.speed = 1.5;
        agent.speech_async("hello", path).await.unwrap();
        for (expected, words) in [
            (LlmErrorKind::InvalidResponse, "too long"),
            (LlmErrorKind::InvalidResponse, "too long"),
            (LlmErrorKind::Server, "an error"),
            (LlmErrorKind::ContentFilter, "content filter"),
            (LlmErrorKind::ContentFilter, "content filter"),
            (LlmErrorKind::InvalidResponse, "no audio, but: Hello, [redacted]"),
            (LlmErrorKind::Refusal, "I will not"),
            (LlmErrorKind::Refusal, "I will not"),
            (LlmErrorKind::InvalidResponse, "base64"),
            (LlmErrorKind::RateLimited, "busy"),
            (LlmErrorKind::InvalidResponse, "no choices"),
            (LlmErrorKind::RateLimited, "slow down"),
        ] {
            let error = agent.speech_async("hello", path).await.unwrap_err();
            assert!(error.to_string().contains(words), "{error}");
            assert_eq!(kind(error), expected);
        }
        assert_eq!(std::fs::read(path).unwrap(), b"ID3 one");

        let requests = server.requests();
        assert!(requests[0].head.starts_with("post /v1/chat/completions "));
        let mut body = requests[0].body.clone();
        let task = body["messages"][0]["content"].take();
        for part in ["word for word", "Never answer it", "about 1.5 times"] {
            assert!(task.as_str().unwrap().contains(part), "{task}");
        }
        let expected = json!({
            "model": "openai/gpt-audio-1.5", "modalities": ["text", "audio"], "store": false,
            "audio": {"voice": "alloy", "format": "pcm16"},
            "messages": [{"role": "system", "content": null}, {"role": "user", "content": "<read>hello</read>"}],
        });
        assert_eq!(body, expected);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn an_answer_is_unlike_the_text_that_was_to_be_read() {
        let text = "What is the capital of France? Please tell me.";
        for same in [text, "what is the capital of France -- please tell me"] {
            assert_eq!(likeness(text, same), 1.0, "{same}");
        }
        for (text, said) in [
            (text, "The capital of France is Paris."),
            ("வணக்கம், எப்படி இருக்கிறீர்கள்?", "நான் நலமாக இருக்கிறேன்."),
            ("hi", "Hello! How can I help you today?"),
            ("hello", ""),
        ] {
            assert!(likeness(text, said) < 0.8, "{said}");
        }
        assert_eq!(likeness("Hi!", "hi"), 1.0);
        assert_eq!(likeness("வணக்கம்", "வணக்கம்"), 1.0);
    }

    #[test]
    fn chat_models_that_speak_are_known_by_name() {
        let speaks = |model| name_has(model, SPEAKING_CHAT_MODEL);
        for model in ["gpt-audio-1.5", "openai/gpt-4o-audio-preview", "azure/my-gpt-audio"] {
            assert!(speaks(model), "{model}");
        }
        for model in [
            "openai/tts-1",
            "gpt-4o-mini-tts",
            "bosonai/higgs-audio-v3-tts-4b",
            "gpt-audio/kokoro",
            "whisper-audio",
        ] {
            assert!(!speaks(model), "{model}");
        }
    }

    #[test]
    fn the_usual_voice_is_one_that_the_server_has() {
        let model = |base_url: &str| audio(base_url).model;
        assert_eq!(model("https://api.openai.com/v1"), "openai/gpt-audio-1.5");
        assert_eq!(
            model("https://eu.api.openai.com/v1"),
            "openai/gpt-audio-1.5"
        );
        assert_eq!(model("http://localhost:8880/v1"), "openai/tts-1");
        // Fails when it is used.
        assert_eq!(model("nonsense"), "openai/tts-1");
        let chosen = AudioAgent::new().model("openai/tts-1").build().unwrap();
        assert_eq!(chosen.model, "openai/tts-1");
    }

    #[tokio::test]
    async fn failed_speech_leaves_the_old_file_alone() {
        let dir = temp_dir();
        let path = dir.join("out.mp3");
        std::fs::write(&path, "old").unwrap();
        let path = path.to_str().unwrap();
        let denied = json!({"error": {"message": "bad key sk-secret-key"}});
        let server = TestServer::start([
            Reply::new("401 Unauthorized", "", &denied.to_string()),
            Reply::json(json!({"error": {"message": "slow down", "code": 429}})),
            Reply::new("200 OK", "", "\r\n {\"error\": {\"code\": 429}}"),
            Reply::json(json!({"status": "queued"})),
            Reply::new("200 OK", "", ""),
        ])
        .await;
        let agent = audio(&server.base_url);

        let error = agent.speech_async("hi", path).await.unwrap_err();
        assert!(!error.to_string().contains("sk-secret"), "{error}");
        assert_eq!(kind(error), LlmErrorKind::Authentication);
        for expected in [
            LlmErrorKind::RateLimited,
            LlmErrorKind::RateLimited,
            LlmErrorKind::InvalidResponse,
            LlmErrorKind::InvalidResponse,
        ] {
            let error = agent.speech_async("hi", path).await.unwrap_err();
            assert_eq!(kind(error), expected);
        }
        assert_eq!(std::fs::read(path).unwrap(), b"old");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn speech_is_not_written_on_the_async_thread() {
        // The only thread for blocking work is busy, so the file has to wait.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .max_blocking_threads(1)
            .build()
            .unwrap();
        let (release, busy) = std::sync::mpsc::channel::<()>();
        runtime.spawn_blocking(move || busy.recv());
        let dir = temp_dir();
        let path = dir.join("out.mp3");
        runtime.block_on(async {
            let server = TestServer::start([Reply::new("200 OK", "", "ID3")]).await;
            let agent = audio(&server.base_url);
            let mut speech = Box::pin(agent.speech_async("hi", path.to_str().unwrap()));
            let early = tokio::time::timeout(Duration::from_millis(500), &mut speech).await;
            assert!(early.is_err() && !path.exists());
            drop(release);
            speech.await.unwrap();
        });
        assert_eq!(std::fs::read(&path).unwrap(), b"ID3");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn settings_that_cannot_work_fail_before_any_request() {
        let server = TestServer::start([]).await;
        let good = audio(&server.base_url);
        let failed = |agent: AudioAgent, text: &'static str, path: &'static str| async move {
            let result = agent.speech_async(text, path).await;
            assert!(matches!(result, Err(Error::Config(_))), "{result:?}");
        };
        failed(good.clone(), " ", "/tmp/x.mp3").await;
        failed(good.clone(), "hi", "").await;
        let directory = env!("CARGO_MANIFEST_DIR"); // one that exists on every platform
        failed(good.clone(), "hi", directory).await;
        for speed in [f32::NAN, 0.0, 5.0] {
            let mut agent = good.clone();
            agent.config.speed = speed;
            failed(agent, "hi", "/tmp/x.mp3").await;
        }
        let mut agent = good.clone();
        agent.config.response_format = "exe".into();
        failed(agent, "hi", "/tmp/x.mp3").await;
        let mut agent = good.clone();
        agent.config.timeout = 0;
        failed(agent, "hi", "/tmp/x.mp3").await;
        let mut agent = good.clone();
        agent.config.api_base = Some("file:///etc".into());
        failed(agent, "hi", "/tmp/x.mp3").await;

        // The default models cannot listen.
        for model in [good.model.as_str(), "openai/gpt-audio-1.5"] {
            let mut agent = good.clone();
            agent.model = model.into();
            let result = agent.transcribe_async("/tmp/x.mp3").await;
            assert!(matches!(result, Err(Error::Config(_))), "{result:?}");
        }
    }

    #[test]
    fn a_provider_needs_a_key_and_its_own_model_names() {
        let openai = "https://api.openai.com/v1";
        let error = Endpoint::openai(Some(openai), Some(" "), 1).err().unwrap();
        assert_eq!(kind(error), LlmErrorKind::Authentication);

        let endpoint = Endpoint::openai(Some(openai), Some("k"), 1).unwrap();
        assert_eq!(endpoint.model("openai/tts-1").unwrap(), "tts-1");
        assert_eq!(endpoint.model("tts-1").unwrap(), "tts-1");
        assert!(endpoint.model("mistral/x").is_err());

        let mistral = Endpoint::mistral(None, Some("k"), 1).unwrap();
        assert_eq!(mistral.model("mistral/ocr").unwrap(), "ocr");
    }

    /// The shared test server only reads JSON, so this one takes the raw bytes.
    #[tokio::test]
    async fn transcription_uploads_the_file() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut seen = Vec::new();
            while !seen.ends_with(b"--\r\n") {
                assert_ne!(stream.read_buf(&mut seen).await.unwrap(), 0);
            }
            let reply = "HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n{\"text\":\" hey \"}";
            stream.write_all(reply.as_bytes()).await.unwrap();
            String::from_utf8_lossy(&seen).into_owned()
        });

        let dir = temp_dir();
        let file = dir.join("my private call.wav");
        std::fs::write(&file, "RIFFdata").unwrap();
        let mut agent = audio(&base_url);
        agent.model = "whisper-1".into();
        agent.config.language = Some("en".into());
        let text = agent.transcribe_async(file.to_str().unwrap()).await;
        assert_eq!(text.unwrap(), "hey");

        let request = server.await.unwrap();
        assert!(request.starts_with("POST /v1/audio/transcriptions "));
        for part in [
            "name=\"model\"\r\n\r\nwhisper-1\r\n",
            "name=\"language\"\r\n\r\nen\r\n",
            "filename=\"audio.wav\"",
            "RIFFdata",
        ] {
            assert!(request.contains(part), "{part} not in {request}");
        }
        assert!(!request.contains("private"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn files_are_checked_before_they_are_sent() {
        let dir = temp_dir();
        let file = dir.join("a");
        assert!(read_file(&file, 4).await.is_err(), "missing");
        assert!(read_file(&dir, 4).await.is_err(), "a directory");
        std::fs::write(&file, "").unwrap();
        assert!(read_file(&file, 4).await.is_err(), "empty");
        std::fs::write(&file, "12345").unwrap();
        assert!(read_file(&file, 4).await.is_err(), "too large");
        assert_eq!(read_file(&file, 5).await.unwrap(), b"12345");
        assert_eq!(read_file(&file, u64::MAX).await.unwrap(), b"12345");

        // Not an image or a PDF, whatever it is called.
        let secret = dir.join("secret.png");
        std::fs::write(&secret, "root:x:0:0").unwrap();
        let bad = [
            secret.to_str().unwrap(),
            "file:///a.png",
            "data:text/plain,x",
            "http://",
        ];
        for source in bad {
            assert!(load_source(source).await.is_err(), "{source}");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn image_requests_fit_the_model() {
        let data = Reply::json(json!({"data": [{"b64_json": "aGk="}]}));
        let url = Reply::json(json!({"data": [{"url": "https://h/i.png", "revised_prompt": "r"}]}));
        let server = TestServer::start([data, url]).await;

        let mut agent = image(&server, "gpt-image-2.5-flare");
        agent.config.quality = Some("hd".into());
        let result = agent.generate_async("a cat").await.unwrap();
        assert_eq!(result.b64_json.as_deref(), Some("aGk="));
        assert_eq!(result.url, None);
        let result = image(&server, "flux")
            .generate_async("a cat")
            .await
            .unwrap();
        assert_eq!(result.url.as_deref(), Some("https://h/i.png"));
        assert_eq!(result.revised_prompt.as_deref(), Some("r"));

        let requests = server.requests();
        assert!(requests[0].head.starts_with("post /v1/images/generations "));
        let expected = json!({
            "model": "gpt-image-2.5-flare", "prompt": "a cat", "n": 1,
            "size": "1024x1024", "quality": "high",
        });
        assert_eq!(requests[0].body, expected);
        assert_eq!(requests[1].body["response_format"], "url");
        assert_eq!(requests[1].body["style"], "natural");
        assert_eq!(requests[1].body["quality"], "standard");
    }

    #[tokio::test]
    async fn a_reply_without_a_usable_image_is_a_failure() {
        for body in [
            json!({"data": []}),
            json!({"data": [{"url": ""}]}),
            json!({"data": [{"b64_json": "not base64!"}]}),
            json!([1]),
        ] {
            let server = TestServer::start([Reply::json(body.clone())]).await;
            let result = image(&server, "m").generate_async("a cat").await;
            assert_eq!(
                kind(result.unwrap_err()),
                LlmErrorKind::InvalidResponse,
                "{body}"
            );
        }
    }

    #[tokio::test]
    async fn vision_sends_images_as_content_parts() {
        let dir = temp_dir();
        let file = dir.join("no-extension");
        std::fs::write(&file, PNG).unwrap();
        let server = TestServer::start([answer("two cats")]).await;
        let agent = vision(&server);
        let images = ["https://h/a.jpg", file.to_str().unwrap()];
        assert_eq!(agent.compare_async(&images).await.unwrap(), "two cats");

        let requests = server.requests();
        let body = &requests[0].body;
        assert!(requests[0].head.starts_with("post /v1/chat/completions "));
        // The parameter name that this model wants.
        assert_eq!(body["max_completion_tokens"], 4096);
        let content = &body["messages"][0]["content"];
        assert_eq!(content[0]["type"], "text");
        assert_eq!(
            content[1]["image_url"],
            json!({"url": "https://h/a.jpg", "detail": "auto"})
        );
        let local = content[2]["image_url"]["url"].as_str().unwrap();
        assert!(
            local.starts_with("data:image/png;base64,iVBORw0K"),
            "{local}"
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[tokio::test]
    async fn vision_fails_without_an_answer_or_enough_images() {
        let refusal = json!({"choices": [{"message": {"refusal": "no"}}]});
        let cut = json!({"choices": [{"message": {"content": ""}, "finish_reason": "length"}]});
        let server = TestServer::start([Reply::json(refusal), Reply::json(cut)]).await;
        let agent = vision(&server);
        let look = || agent.describe_async("https://h/a.png");
        assert_eq!(kind(look().await.unwrap_err()), LlmErrorKind::Refusal);
        assert_eq!(
            kind(look().await.unwrap_err()),
            LlmErrorKind::InvalidResponse
        );
        assert!(agent.compare_async(&["https://h/a.png"]).await.is_err());
        let pdf = agent.describe_async("data:application/pdf;base64,x").await;
        assert!(matches!(pdf, Err(Error::Config(_))), "{pdf:?}");
    }

    #[tokio::test]
    async fn vision_does_not_pass_off_half_an_answer_as_whole() {
        let cut =
            json!({"choices": [{"message": {"content": "Two c"}, "finish_reason": "length"}]});
        let server = TestServer::start([Reply::json(cut)]).await;
        let error = vision(&server)
            .describe_async("https://h/a.png")
            .await
            .unwrap_err();
        assert!(error.to_string().contains("max_tokens"), "{error}");
    }

    #[tokio::test]
    async fn ocr_counts_pages_from_one() {
        let page = |index: u32, text: &str| json!({"index": index, "markdown": text, "images": [{"id": "i.png"}]});
        let pages = json!({"pages": [page(1, "two"), page(2, "three")]});
        let server = TestServer::start([Reply::json(pages), Reply::json(json!({}))]).await;
        let mut agent = OCRAgent::default();
        agent.config.api_base = Some(server.base_url.clone());
        agent.config.pages = Some(vec![2, 3]);

        let result = agent.extract_async("https://h/a.pdf").await.unwrap();
        assert_eq!(result.text, "two\n\nthree");
        assert_eq!(result.pages[0].page_number, 2);
        assert_eq!(result.pages[0].images, ["i.png"]);
        {
            let requests = server.requests();
            assert!(requests[0].head.starts_with("post /v1/ocr "));
            assert_eq!(requests[0].body["pages"], json!([1, 2]));
            assert_eq!(
                requests[0].body["document"],
                json!({"type": "document_url", "document_url": "https://h/a.pdf"})
            );
        }

        let empty = agent.extract_async("https://h/a.PNG?x=1").await;
        assert_eq!(kind(empty.unwrap_err()), LlmErrorKind::InvalidResponse);
        assert_eq!(server.requests()[1].body["document"]["type"], "image_url");
        agent.config.pages = Some(vec![0]);
        let zero = agent.extract_async("https://h/a.pdf").await;
        assert!(matches!(zero, Err(Error::Config(_))), "{zero:?}");
    }

    #[tokio::test]
    async fn code_agent_asks_the_model() {
        let provider = MockLlmProvider::new();
        provider.add_response("Here you go:\n```python\nprint(1)\n```");
        provider.add_response("Line 1 is wrong.");
        provider.add_response("```python\n```");
        let agent = CodeAgent::new().instructions("Use tabs").build().unwrap();

        let code = agent.generate_with(&provider, "print one").await.unwrap();
        assert_eq!(code, "print(1)");
        let review = agent.review_with(&provider, "x = 1").await.unwrap();
        assert_eq!(review, "Line 1 is wrong.");
        assert!(agent.generate_with(&provider, "nothing").await.is_err());
        assert!(agent.generate_with(&provider, " ").await.is_err());

        let requests = provider.requests();
        assert_eq!(requests.len(), 3);
        assert!(requests[0][0].content.contains("Use python."));
        assert!(requests[0][0].content.ends_with("Use tabs"));
        assert_eq!(requests[0][1].content, "print one");
        // The code is alone in its message, apart from the instructions.
        assert_eq!(requests[1][1].content, "x = 1");
    }

    /// So that they can run in `tokio::spawn`.
    #[test]
    fn the_calls_can_move_between_threads() {
        fn sendable(_: impl Send) {}
        sendable(AudioAgent::default().speech_async("a", "b"));
        sendable(AudioAgent::default().transcribe_async("a"));
        sendable(ImageAgent::default().generate_async("a"));
        sendable(OCRAgent::default().extract_async("a"));
        sendable(VisionAgent::default().compare_async(&["a"]));
        sendable(CodeAgent::default().generate_async("a"));
        sendable(crate::Judge::new("j").judge_async("a", "b", None));
        let rewriter = crate::QueryRewriterAgent::default();
        sendable(rewriter.rewrite("a", crate::RewriteStrategy::Auto, None, None, None));
    }

    #[test]
    fn debug_output_hides_secrets() {
        let mut agent = audio("https://user:hunter2@h/v1?key=q-secret");
        agent.config.voice = "nova".into();
        let mut code = CodeAgent::default();
        code.config
            .environment
            .insert("TOKEN".into(), "env-secret".into());
        let shown = format!("{agent:?} {code:?}");
        for secret in ["sk-secret", "hunter2", "q-secret", "env-secret"] {
            assert!(!shown.contains(secret), "{shown}");
        }
        assert!(shown.contains("nova") && shown.contains("TOKEN"), "{shown}");
    }
}
