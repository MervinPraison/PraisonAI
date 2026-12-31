//! Embedding Module for PraisonAI Rust SDK
//!
//! Provides text embedding capabilities with support for multiple providers.
//!
//! # Example
//!
//! ```rust,no_run
//! use praisonai::EmbeddingAgent;
//!
//! # async fn demo() -> praisonai::Result<()> {
//! let agent = EmbeddingAgent::new()
//!     .model("text-embedding-3-small")
//!     .build()?;
//!
//! let embedding = agent.embed("Hello world").await?;
//! println!("Dimension: {}", embedding.len());
//! # Ok(())
//! # }
//! ```

use async_trait::async_trait;
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::time::Duration;

use crate::error::{Error, LlmErrorKind, LlmFailure, Result};
use crate::llm::{
    printable_url, with_retries, Deadline, Endpoint, DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_RETRIES,
};

/// Turns text into vectors. Implemented by [`EmbeddingAgent`]; implement it to
/// plug a local model or another service into `knowledge`.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Embed every text. Returns exactly one vector per text, in input order.
    async fn embed_texts(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;
}

/// Configuration for embedding generation.
#[derive(Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    /// Number of dimensions for the embedding (model-dependent)
    pub dimensions: Option<usize>,
    /// Encoding format: "float" or "base64"
    pub encoding_format: String,
    /// Timeout of one attempt, in seconds
    pub timeout: u64,
    /// Custom API base URL
    pub api_base: Option<String>,
    /// API key for authentication. When absent, `OPENAI_API_KEY` from the
    /// environment is used, also for a custom `api_base`. An empty key sends
    /// none, which every server but OpenAI's own may accept.
    pub api_key: Option<String>,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            dimensions: None,
            encoding_format: "float".to_string(),
            timeout: 60,
            api_base: None,
            api_key: None,
        }
    }
}

/// Leaves out the API key and credentials in the URL, so that logging a config
/// or an agent is safe.
impl std::fmt::Debug for EmbeddingConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingConfig")
            .field("dimensions", &self.dimensions)
            .field("encoding_format", &self.encoding_format)
            .field("timeout", &self.timeout)
            .field("api_base", &self.api_base.as_deref().map(printable_url))
            .field("api_key", &self.api_key.as_ref().map(|_| "[redacted]"))
            .finish()
    }
}

impl EmbeddingConfig {
    /// Reject values that no request can succeed with.
    fn validate(&self) -> Result<()> {
        if !matches!(self.encoding_format.as_str(), "float" | "base64") {
            return Err(Error::config(format!(
                "encoding_format must be \"float\" or \"base64\", not {:?}",
                self.encoding_format
            )));
        }
        if self.dimensions == Some(0) {
            return Err(Error::config("embedding dimensions must be at least 1"));
        }
        if self.timeout == 0 {
            return Err(Error::config("embedding timeout must be at least 1 second"));
        }
        Ok(())
    }

    /// Create a new EmbeddingConfig with defaults
    pub fn new() -> Self {
        Self::default()
    }

    /// Set dimensions
    pub fn dimensions(mut self, dimensions: usize) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// Set encoding format
    pub fn encoding_format(mut self, format: impl Into<String>) -> Self {
        self.encoding_format = format.into();
        self
    }

    /// Set timeout
    pub fn timeout(mut self, timeout: u64) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set API base URL
    pub fn api_base(mut self, url: impl Into<String>) -> Self {
        self.api_base = Some(url.into());
        self
    }

    /// Set API key
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }
}

/// Result of an embedding operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResult {
    /// The embedding vectors
    pub embeddings: Vec<Vec<f32>>,
    /// Model used for embedding
    pub model: String,
    /// Token usage information
    pub usage: EmbeddingUsage,
}

impl EmbeddingResult {
    /// Get the first embedding vector
    pub fn first(&self) -> Option<&Vec<f32>> {
        self.embeddings.first()
    }

    /// Get the number of embeddings
    pub fn len(&self) -> usize {
        self.embeddings.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.embeddings.is_empty()
    }

    /// Get embedding dimension
    pub fn dimension(&self) -> usize {
        self.embeddings.first().map(|e| e.len()).unwrap_or(0)
    }
}

/// Token usage for embedding operations.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Number of prompt tokens
    pub prompt_tokens: u32,
    /// Total tokens used
    pub total_tokens: u32,
}

/// Similarity search result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimilarityResult {
    /// The text that was compared
    pub text: String,
    /// Cosine similarity (-1.0 to 1.0)
    pub score: f32,
    /// Index in the original list
    pub index: usize,
}

/// Builder for EmbeddingAgent.
#[derive(Debug, Clone)]
pub struct EmbeddingAgentBuilder {
    name: String,
    model: String,
    config: EmbeddingConfig,
    verbose: bool,
}

impl Default for EmbeddingAgentBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl EmbeddingAgentBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            name: "EmbeddingAgent".to_string(),
            model: non_blank(std::env::var("PRAISONAI_EMBEDDING_MODEL").ok())
                .unwrap_or_else(|| "text-embedding-3-small".to_string()),
            config: EmbeddingConfig::default(),
            verbose: true,
        }
    }

    /// Set agent name
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Set model name
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Set embedding config
    pub fn config(mut self, config: EmbeddingConfig) -> Self {
        self.config = config;
        self
    }

    /// Set verbose mode. Has no effect.
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// Set API key
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.config.api_key = Some(key.into());
        self
    }

    /// Set API base URL
    pub fn api_base(mut self, url: impl Into<String>) -> Self {
        self.config.api_base = Some(url.into());
        self
    }

    /// Build the EmbeddingAgent. Fails on a configuration that cannot work.
    pub fn build(self) -> Result<EmbeddingAgent> {
        if self.model.trim().is_empty() {
            return Err(Error::config("embedding model name is empty"));
        }
        self.config.validate()?;
        Ok(self.into_agent())
    }

    fn into_agent(self) -> EmbeddingAgent {
        EmbeddingAgent {
            name: self.name,
            model: self.model,
            config: self.config,
            verbose: self.verbose,
        }
    }
}

/// Agent for generating text embeddings.
///
/// Provides embedding capabilities for text using AI embedding models,
/// with support for batch processing and similarity calculations.
///
/// # Supported Providers
///
/// Any endpoint that speaks the OpenAI embeddings API: OpenAI itself by
/// default, or the one at `api_base` (or `OPENAI_BASE_URL`). The model name is
/// sent as given, so names such as `cohere/embed-english-v3.0` need an
/// `api_base` that points at a gateway which understands them.
#[derive(Debug, Clone)]
pub struct EmbeddingAgent {
    /// Agent name
    pub name: String,
    /// Model name
    pub model: String,
    /// Embedding configuration
    pub config: EmbeddingConfig,
    /// Verbose output
    pub verbose: bool,
}

impl EmbeddingAgent {
    /// Create a new builder
    pub fn new() -> EmbeddingAgentBuilder {
        EmbeddingAgentBuilder::new()
    }

    /// Create a simple embedding agent with default settings
    pub fn simple() -> Result<Self> {
        Self::new().build()
    }

    /// Generate embedding for a single text.
    ///
    /// # Arguments
    ///
    /// * `text` - Text to embed
    ///
    /// # Returns
    ///
    /// Vector of floats representing the embedding
    pub async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let result = self.embed_batch(&[text]).await?;
        result
            .embeddings
            .into_iter()
            .next()
            .ok_or_else(|| Error::Embedding("No embedding returned".to_string()))
    }

    /// Generate embeddings for multiple texts.
    ///
    /// Long lists are sent as several requests, one after another.
    ///
    /// # Arguments
    ///
    /// * `texts` - Slice of texts to embed
    ///
    /// # Returns
    ///
    /// EmbeddingResult with exactly one vector per text, in input order.
    ///
    /// # Errors
    ///
    /// A failed request is reported as [`Error::LlmFailure`], so callers can
    /// use [`Error::is_retryable`]. Rate limits, server errors, timeouts and
    /// lost connections were retried by then, as for chat models.
    pub async fn embed_batch(&self, texts: &[&str]) -> Result<EmbeddingResult> {
        let mut embeddings = Vec::with_capacity(texts.len());
        let mut usage = EmbeddingUsage::default();

        if !texts.is_empty() {
            // The fields are public, so `build` is not the only way in.
            self.config.validate()?;
            let endpoint = Endpoint::new(
                self.config.api_base.as_deref(),
                &["embeddings"],
                self.config.api_key.as_deref(),
                DEFAULT_CONNECT_TIMEOUT,
            )
            .map_err(|failure| Error::config(format!("embeddings: {}", failure.message)))?;

            for batch in split_batches(texts, MAX_BATCH_INPUTS, MAX_BATCH_BYTES) {
                let (vectors, batch_usage) = self.request(batch, &endpoint).await?;
                embeddings.extend(vectors);
                usage.prompt_tokens = usage
                    .prompt_tokens
                    .saturating_add(batch_usage.prompt_tokens);
                usage.total_tokens = usage.total_tokens.saturating_add(batch_usage.total_tokens);
            }
            self.check_dimensions(&embeddings)?;
        }

        Ok(EmbeddingResult {
            embeddings,
            model: self.model.clone(),
            usage,
        })
    }

    /// Send one request and return its vectors in input order.
    async fn request(
        &self,
        texts: &[&str],
        endpoint: &Endpoint,
    ) -> Result<(Vec<Vec<f32>>, EmbeddingUsage)> {
        let mut body = serde_json::json!({
            "model": self.model,
            "input": texts,
        });
        if let Some(dims) = self.config.dimensions {
            body["dimensions"] = serde_json::json!(dims);
        }
        if self.config.encoding_format != "float" {
            body["encoding_format"] = serde_json::json!(self.config.encoding_format);
        }

        let body = serde_json::to_vec(&body)?;
        let timeout = Duration::from_secs(self.config.timeout);
        let parse = |bytes: &[u8]| read_vectors(bytes, texts.len());
        with_retries(DEFAULT_MAX_RETRIES, timeout, |limit| {
            endpoint.call(body.clone(), Deadline::after(limit), parse)
        })
        .await
        .map_err(|failure| {
            let mut failure = endpoint.sanitize(failure);
            failure.message.insert_str(0, "embeddings: ");
            failure.into()
        })
    }

    /// Vectors of different lengths cannot be compared with each other.
    fn check_dimensions(&self, embeddings: &[Vec<f32>]) -> Result<()> {
        let expected = self
            .config
            .dimensions
            .or_else(|| embeddings.first().map(Vec::len))
            .unwrap_or(0);
        match embeddings.iter().find(|v| v.len() != expected) {
            Some(vector) => Err(invalid_response(format!(
                "embeddings: expected {expected} dimensions, got {}",
                vector.len()
            ))
            .into()),
            None => Ok(()),
        }
    }

    /// Calculate cosine similarity between two texts.
    ///
    /// # Arguments
    ///
    /// * `text1` - First text
    /// * `text2` - Second text
    ///
    /// # Returns
    ///
    /// Cosine similarity score (-1.0 to 1.0)
    pub async fn similarity(&self, text1: &str, text2: &str) -> Result<f32> {
        let result = self.embed_batch(&[text1, text2]).await?;
        match result.embeddings.as_slice() {
            [a, b] => Ok(cosine_similarity(a, b)),
            _ => Err(Error::Embedding(
                "Not enough embeddings returned".to_string(),
            )),
        }
    }

    /// Find the most similar texts to a query.
    ///
    /// # Arguments
    ///
    /// * `query` - Query text
    /// * `candidates` - List of candidate texts to compare
    /// * `top_k` - Number of top results to return
    ///
    /// # Returns
    ///
    /// List of SimilarityResult sorted by score (descending)
    pub async fn find_most_similar(
        &self,
        query: &str,
        candidates: &[&str],
        top_k: usize,
    ) -> Result<Vec<SimilarityResult>> {
        if candidates.is_empty() || top_k == 0 {
            return Ok(vec![]);
        }

        // Embed query and all candidates together
        let mut all_texts: Vec<&str> = vec![query];
        all_texts.extend(candidates);

        let result = self.embed_batch(&all_texts).await?;
        let Some((query_embedding, candidate_embeddings)) = result.embeddings.split_first() else {
            return Ok(vec![]);
        };

        let mut scores: Vec<SimilarityResult> = candidates
            .iter()
            .zip(candidate_embeddings)
            .enumerate()
            .map(|(index, (text, embedding))| SimilarityResult {
                text: text.to_string(),
                score: cosine_similarity(query_embedding, embedding),
                index,
            })
            .collect();
        scores.sort_by(|a, b| best_first(a.score, b.score));

        // Return top_k
        scores.truncate(top_k);
        Ok(scores)
    }
}

impl Default for EmbeddingAgent {
    fn default() -> Self {
        Self::new().into_agent()
    }
}

#[async_trait]
impl EmbeddingProvider for EmbeddingAgent {
    async fn embed_texts(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        Ok(self.embed_batch(texts).await?.embeddings)
    }
}

/// Most inputs the API accepts in one request.
const MAX_BATCH_INPUTS: usize = 2048;

/// Most text to put in one request. The API limit is 300,000 tokens in all; at
/// 2 bytes per token this keeps English, code and most other scripts below it.
const MAX_BATCH_BYTES: usize = 600_000;

/// Split `texts` into consecutive batches within both limits. A single text
/// over `max_bytes` gets its own batch, for the API to judge.
fn split_batches<'a, 'b>(
    texts: &'a [&'b str],
    max_inputs: usize,
    max_bytes: usize,
) -> Vec<&'a [&'b str]> {
    let mut batches = Vec::new();
    let (mut start, mut bytes) = (0, 0);
    for (i, text) in texts.iter().enumerate() {
        if i > start && (i - start >= max_inputs || bytes + text.len() > max_bytes) {
            batches.push(&texts[start..i]);
            (start, bytes) = (i, 0);
        }
        bytes += text.len();
    }
    if start < texts.len() {
        batches.push(&texts[start..]);
    }
    batches
}

#[derive(Deserialize)]
struct ApiReply {
    data: Vec<ApiEmbedding>,
    #[serde(default)]
    usage: serde_json::Value,
}

#[derive(Deserialize)]
struct ApiEmbedding {
    index: Option<usize>,
    #[serde(deserialize_with = "floats_or_base64")]
    embedding: Vec<f32>,
}

/// Read a vector sent as a JSON array or, with `encoding_format: "base64"`, as
/// base64 of little-endian `f32`s. A visitor rather than an untagged enum,
/// which would first buffer every number of a large reply.
fn floats_or_base64<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Vec<f32>, D::Error> {
    struct Floats;
    impl<'de> serde::de::Visitor<'de> for Floats {
        type Value = Vec<f32>;

        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("an array of numbers or a base64 string")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(
            self,
            mut seq: A,
        ) -> std::result::Result<Self::Value, A::Error> {
            let mut values = Vec::new();
            while let Some(value) = seq.next_element()? {
                values.push(value);
            }
            Ok(values)
        }

        fn visit_str<E: serde::de::Error>(self, text: &str) -> std::result::Result<Self::Value, E> {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(text)
                .map_err(E::custom)?;
            let (words, rest) = bytes.as_chunks();
            if !rest.is_empty() {
                return Err(E::custom("base64 vector is not a whole number of floats"));
            }
            Ok(words.iter().copied().map(f32::from_le_bytes).collect())
        }
    }
    deserializer.deserialize_any(Floats)
}

/// Read a reply to a request with `expected` texts.
fn read_vectors(
    bytes: &[u8],
    expected: usize,
) -> std::result::Result<(Vec<Vec<f32>>, EmbeddingUsage), LlmFailure> {
    let reply: ApiReply = serde_json::from_slice(bytes)
        .map_err(|e| invalid_response(format!("unexpected reply: {e}")))?;
    let tokens = |name: &str| {
        let count = reply.usage[name].as_u64().unwrap_or(0);
        u32::try_from(count).unwrap_or(u32::MAX)
    };
    let usage = EmbeddingUsage {
        prompt_tokens: tokens("prompt_tokens"),
        total_tokens: tokens("total_tokens"),
    };
    Ok((in_input_order(reply.data, expected)?, usage))
}

/// Put the vectors in the order of the inputs. The API numbers them, and the
/// order of the list itself is not promised.
fn in_input_order(
    data: Vec<ApiEmbedding>,
    expected: usize,
) -> std::result::Result<Vec<Vec<f32>>, LlmFailure> {
    if data.len() != expected {
        return Err(invalid_response(format!(
            "sent {expected} texts, got {} vectors",
            data.len()
        )));
    }
    let mut slots: Vec<Option<Vec<f32>>> = vec![None; expected];
    for (position, item) in data.into_iter().enumerate() {
        // Some compatible servers leave the number out.
        let index = item.index.unwrap_or(position);
        if item.embedding.is_empty() || item.embedding.iter().any(|v| !v.is_finite()) {
            return Err(invalid_response(format!(
                "vector {index} is empty or not finite"
            )));
        }
        match slots.get_mut(index) {
            Some(slot @ None) => *slot = Some(item.embedding),
            _ => {
                return Err(invalid_response(format!(
                    "vector index {index} is repeated or out of range"
                )))
            }
        }
    }
    // As many distinct slots were filled as there are slots.
    Ok(slots.into_iter().flatten().collect())
}

fn non_blank(value: Option<String>) -> Option<String> {
    value.filter(|v| !v.trim().is_empty())
}

fn invalid_response(message: String) -> LlmFailure {
    LlmFailure::new(LlmErrorKind::InvalidResponse, message)
}

/// Calculate cosine similarity between two vectors (-1.0 to 1.0).
///
/// Returns 0.0 when there is no meaningful answer: different lengths, empty or
/// all-zero vectors, or values that are not finite. The result is never NaN.
pub fn cosine_similarity(vec1: &[f32], vec2: &[f32]) -> f32 {
    if vec1.len() != vec2.len() {
        return 0.0;
    }
    similarity_of_length(vec1, length(vec1), vec2, length(vec2))
}

/// The length of a vector, for [`similarity_of_length`].
pub(crate) fn length(vector: &[f32]) -> f64 {
    dot(vector, vector).sqrt()
}

/// [`cosine_similarity`] of vectors with known lengths, which take twice as long
/// to work out as the rest.
pub(crate) fn similarity_of_length(vec1: &[f32], len1: f64, vec2: &[f32], len2: f64) -> f32 {
    let similarity = dot(vec1, vec2) / (len1 * len2);
    if similarity.is_finite() {
        similarity.clamp(-1.0, 1.0) as f32
    } else {
        0.0
    }
}

/// Sum of the products, in f64 because the square of a large f32 overflows f32.
fn dot(a: &[f32], b: &[f32]) -> f64 {
    // Eight sums side by side. The compiler may not reorder one long sum of
    // floats, so that would be added up one number at a time.
    const LANES: usize = 8;
    let product = |(x, y): (&f32, &f32)| f64::from(*x) * f64::from(*y);
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let rest: f64 = a_rest.iter().zip(b_rest).map(product).sum();
    let mut sums = [0.0; LANES];
    for (a, b) in a.iter().zip(b) {
        for (sum, pair) in sums.iter_mut().zip(a.iter().zip(b)) {
            *sum += product(pair);
        }
    }
    sums.iter().sum::<f64>() + rest
}

/// Sort order for scores: highest first, NaN last. A total order, which
/// `sort_by` needs: it may panic on `partial_cmp(..).unwrap_or(Equal)`.
pub(crate) fn best_first(a: f32, b: f32) -> Ordering {
    let key = |score: f32| {
        if score.is_nan() {
            f32::NEG_INFINITY
        } else {
            score
        }
    };
    key(b).total_cmp(&key(a))
}

/// Get embedding dimensions for a model.
pub fn get_dimensions(model: &str) -> Option<usize> {
    let model = ["openai/", "azure/"]
        .iter()
        .find_map(|prefix| model.strip_prefix(prefix))
        .unwrap_or(model);
    match model {
        "text-embedding-3-small" => Some(1536),
        "text-embedding-3-large" => Some(3072),
        "text-embedding-ada-002" => Some(1536),
        "cohere/embed-english-v3.0" => Some(1024),
        "cohere/embed-multilingual-v3.0" => Some(1024),
        "voyage/voyage-3" => Some(1024),
        "voyage/voyage-3-lite" => Some(512),
        "mistral/mistral-embed" => Some(1024),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedding_config_default() {
        let config = EmbeddingConfig::default();
        assert_eq!(config.encoding_format, "float");
        assert_eq!(config.timeout, 60);
        assert!(config.dimensions.is_none());
    }

    #[test]
    fn test_embedding_config_builder() {
        let config = EmbeddingConfig::new()
            .dimensions(1536)
            .timeout(30)
            .api_key("test-key");

        assert_eq!(config.dimensions, Some(1536));
        assert_eq!(config.timeout, 30);
        assert_eq!(config.api_key, Some("test-key".to_string()));
    }

    #[test]
    fn test_embedding_agent_builder() {
        let agent = EmbeddingAgent::new()
            .name("TestAgent")
            .model("text-embedding-3-small")
            .verbose(false)
            .build()
            .unwrap();

        assert_eq!(agent.name, "TestAgent");
        assert_eq!(agent.model, "text-embedding-3-small");
        assert!(!agent.verbose);
    }

    #[test]
    fn test_cosine_similarity() {
        let vec1 = vec![1.0, 0.0, 0.0];
        let vec2 = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&vec1, &vec2) - 1.0).abs() < 0.001);

        let vec3 = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&vec1, &vec3)).abs() < 0.001);

        let vec4 = vec![0.707, 0.707, 0.0];
        let sim = cosine_similarity(&vec1, &vec4);
        assert!(sim > 0.7 && sim < 0.71);
    }

    #[test]
    fn test_cosine_similarity_empty() {
        let empty: Vec<f32> = vec![];
        assert_eq!(cosine_similarity(&empty, &empty), 0.0);
    }

    #[test]
    fn test_cosine_similarity_different_lengths() {
        let vec1 = vec![1.0, 0.0];
        let vec2 = vec![1.0, 0.0, 0.0];
        assert_eq!(cosine_similarity(&vec1, &vec2), 0.0);
    }

    #[test]
    fn test_get_dimensions() {
        assert_eq!(get_dimensions("text-embedding-3-small"), Some(1536));
        assert_eq!(get_dimensions("text-embedding-3-large"), Some(3072));
        assert_eq!(get_dimensions("unknown-model"), None);
    }

    #[test]
    fn test_embedding_result() {
        let result = EmbeddingResult {
            embeddings: vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]],
            model: "test".to_string(),
            usage: EmbeddingUsage::default(),
        };

        assert_eq!(result.len(), 2);
        assert!(!result.is_empty());
        assert_eq!(result.dimension(), 3);
        assert_eq!(result.first(), Some(&vec![1.0, 2.0, 3.0]));
    }

    #[test]
    fn test_similarity_result() {
        let result = SimilarityResult {
            text: "test".to_string(),
            score: 0.95,
            index: 0,
        };

        assert_eq!(result.text, "test");
        assert_eq!(result.score, 0.95);
        assert_eq!(result.index, 0);
    }

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Answers each connection with the next reply and returns the request
    /// bodies it received. Repeat a reply for a failure that is retried.
    async fn mock_server(
        replies: Vec<(&'static str, String)>,
    ) -> (String, tokio::task::JoinHandle<Vec<serde_json::Value>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let mut bodies = Vec::new();
            for (head, body) in replies {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let received = loop {
                    socket.read_buf(&mut request).await.unwrap();
                    let text = String::from_utf8_lossy(&request);
                    if let Some((_, body)) = text.split_once("\r\n\r\n") {
                        if let Ok(json) = serde_json::from_str(body) {
                            break json;
                        }
                    }
                };
                bodies.push(received);
                let reply = format!(
                    "HTTP/1.1 {head}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(reply.as_bytes()).await.unwrap();
            }
            bodies
        });
        (url, server)
    }

    fn agent(url: &str) -> EmbeddingAgent {
        EmbeddingAgent::new()
            .api_key("sk-secret")
            .api_base(url)
            .build()
            .unwrap()
    }

    async fn embed_ab(agent: EmbeddingAgent, reply: &str) -> Result<EmbeddingResult> {
        let (url, _server) = mock_server(vec![("200 OK", reply.to_string())]).await;
        let agent = EmbeddingAgent {
            config: agent.config.api_base(url),
            ..agent
        };
        agent.embed_batch(&["a", "b"]).await
    }

    #[tokio::test]
    async fn vectors_follow_the_index_not_the_list_order() {
        let reply = r#"{"data":[{"index":1,"embedding":[2,2.5]},{"index":0,"embedding":[1,1]}],
                        "usage":{"prompt_tokens":3,"total_tokens":4}}"#;
        let result = embed_ab(agent(""), reply).await.unwrap();
        assert_eq!(result.embeddings, [[1.0, 1.0], [2.0, 2.5]]);
        assert_eq!(
            (result.usage.prompt_tokens, result.usage.total_tokens),
            (3, 4)
        );
    }

    #[tokio::test]
    async fn base64_vectors_are_decoded() {
        // 1.0 and -2.0, little-endian; the second item is plain numbers.
        let reply = r#"{"data":[{"embedding":"AACAPwAAAMA="},{"embedding":[3,4]}]}"#;
        let mut agent = agent("");
        agent.config.encoding_format = "base64".into();
        let result = embed_ab(agent, reply).await.unwrap();
        assert_eq!(result.embeddings, [[1.0, -2.0], [3.0, 4.0]]);
    }

    #[tokio::test]
    async fn unusable_replies_are_errors_not_short_or_empty_vectors() {
        for reply in [
            "not json",
            r#"{"object":"list"}"#,
            r#"{"data":[{"index":0,"embedding":[1]}]}"#,
            r#"{"data":[{"index":0,"embedding":[1]},{"index":0,"embedding":[1]}]}"#,
            r#"{"data":[{"index":0,"embedding":[1]},{"index":7,"embedding":[1]}]}"#,
            r#"{"data":[{"index":0,"embedding":[1,2]},{"index":1,"embedding":[1,null]}]}"#,
            r#"{"data":[{"index":0,"embedding":[1,2]},{"index":1,"embedding":[1]}]}"#,
            r#"{"data":[{"index":0,"embedding":[1]},{"index":1,"embedding":[1e300]}]}"#,
            r#"{"data":[{"index":0,"embedding":[1]},{"index":1}]}"#,
            r#"{"data":[{"index":0,"embedding":[]},{"index":1,"embedding":[]}]}"#,
            r#"{"data":[{"index":0,"embedding":"AAA="},{"index":1,"embedding":[1]}]}"#,
        ] {
            let error = embed_ab(agent(""), reply).await.expect_err(reply);
            let failure = error.llm_failure().expect(reply);
            assert_eq!(failure.kind, LlmErrorKind::InvalidResponse, "{reply}");
        }
    }

    #[tokio::test]
    async fn reply_must_have_the_requested_dimensions() {
        let reply = r#"{"data":[{"embedding":[1,2]},{"embedding":[1,2]}]}"#;
        let mut agent = agent("");
        agent.config.dimensions = Some(3);
        let error = embed_ab(agent, reply).await.unwrap_err();
        assert!(
            error.to_string().contains("expected 3 dimensions, got 2"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn api_errors_are_typed_and_hide_the_key() {
        let body = r#"{"error":{"message":"slow down, sk-secret","code":"rate_limit_exceeded"}}"#;
        // Longer than the retries wait, so it is returned at once.
        let head = "429 Too Many Requests\r\nretry-after: 70\r\nx-request-id: req_1";
        let (url, _server) = mock_server(vec![(head, body.to_string())]).await;
        let error = agent(&url).embed("a").await.unwrap_err();

        assert!(error.is_retryable());
        assert!(!error.to_string().contains("sk-secret"), "{error}");
        let failure = error.llm_failure().unwrap();
        assert_eq!(failure.kind, LlmErrorKind::RateLimited);
        assert_eq!(failure.status, Some(429));
        assert_eq!(failure.retry_after, Some(Duration::from_secs(70)));
        assert_eq!(failure.request_id.as_deref(), Some("req_1"));

        for (head, body, kind) in [
            ("401 Unauthorized", "bad key", LlmErrorKind::Authentication),
            ("400 Bad Request", "{}", LlmErrorKind::InvalidRequest),
            ("503 Unavailable", "<html>", LlmErrorKind::Server),
            (
                "429 Too Many Requests",
                r#"{"error":{"code":"insufficient_quota"}}"#,
                LlmErrorKind::QuotaExceeded,
            ),
        ] {
            let (url, _server) = mock_server(vec![(head, body.to_string()); 3]).await;
            let error = agent(&url).embed("a").await.unwrap_err();
            assert_eq!(error.llm_failure().unwrap().kind, kind, "{head}");
        }
    }

    #[tokio::test]
    async fn passing_failures_are_retried() {
        let ok = r#"{"data":[{"index":0,"embedding":[1]}]}"#.to_string();
        let busy = ("503 Unavailable\r\nretry-after-ms: 1", String::new());
        let (url, server) = mock_server(vec![busy.clone(), busy, ("200 OK", ok)]).await;
        assert_eq!(agent(&url).embed("a").await.unwrap(), [1.0]);
        assert_eq!(server.await.unwrap().len(), 3);
    }

    #[tokio::test]
    async fn a_custom_server_needs_no_key_but_openai_does() {
        let ok = r#"{"data":[{"index":0,"embedding":[1]}]}"#.to_string();
        let (url, _server) = mock_server(vec![("200 OK", ok)]).await;
        let mut agent = agent(&format!("{url}/v1/?api-version=1"));
        agent.config.api_key = Some(String::new());
        assert_eq!(agent.embed("a").await.unwrap(), [1.0]);

        agent.config.api_base = Some("https://api.openai.com/v1".into());
        let error = agent.embed("a").await.unwrap_err();
        assert!(matches!(error, Error::Config(_)), "{error}");
        assert!(error.to_string().contains("OPENAI_API_KEY"), "{error}");
    }

    #[tokio::test]
    async fn silent_and_closed_servers_are_retryable_failures() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let mut silent = agent(&url);
        silent.config.timeout = 1;

        let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mut agent = agent(&format!("http://{}", closed.local_addr().unwrap()));
        drop(closed);
        agent.config.timeout = 30; // Windows takes about 2 s to refuse a connection

        // Both wait between their retries, so they do it at the same time.
        let (timeout, refused) = tokio::join!(silent.embed("a"), agent.embed("a"));
        drop(listener);
        let kind = |error: Error| error.llm_failure().unwrap().kind;
        assert_eq!(kind(timeout.unwrap_err()), LlmErrorKind::Timeout);
        assert_eq!(kind(refused.unwrap_err()), LlmErrorKind::Connection);

        agent.config.api_base = Some("not a url".into());
        let error = agent.embed("a").await.unwrap_err();
        assert!(matches!(error, Error::Config(_)), "{error}");
    }

    #[tokio::test]
    async fn long_lists_are_sent_in_batches_and_joined_in_order() {
        let texts: Vec<String> = (0..MAX_BATCH_INPUTS + 1).map(|i| i.to_string()).collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        let reply = |range: std::ops::Range<usize>| {
            let data: Vec<_> = range
                .map(|i| serde_json::json!({ "embedding": [i as f32] }))
                .collect();
            let usage = serde_json::json!({ "prompt_tokens": 5, "total_tokens": 5 });
            (
                "200 OK",
                serde_json::json!({ "data": data, "usage": usage }).to_string(),
            )
        };
        let last = MAX_BATCH_INPUTS;
        let (url, server) = mock_server(vec![reply(0..last), reply(last..last + 1)]).await;
        let result = agent(&url).embed_batch(&texts).await.unwrap();

        assert_eq!(result.len(), texts.len());
        assert_eq!(result.embeddings[last], [last as f32]);
        assert_eq!(result.usage.total_tokens, 10);
        let requests = server.await.unwrap();
        assert_eq!(
            requests[0]["input"].as_array().unwrap().len(),
            MAX_BATCH_INPUTS
        );
        assert_eq!(requests[1]["input"], serde_json::json!(["2048"]));
    }

    #[test]
    fn batches_respect_the_byte_limit() {
        let texts = ["aa", "bb", "cccccc", "d", ""];
        let batches = split_batches(&texts, 10, 4);
        let expected: [&[&str]; 3] = [&["aa", "bb"], &["cccccc"], &["d", ""]];
        assert_eq!(batches, expected);
        assert!(split_batches(&[], 10, 4).is_empty());
    }

    #[test]
    fn debug_output_hides_the_key() {
        let shown = format!(
            "{:?} {:?}",
            agent("http://me:sk-secret@host/v1?key=sk-secret"),
            EmbeddingAgent::new().api_key("sk-secret")
        );
        assert!(!shown.contains("sk-secret"), "{shown}");
        assert!(shown.contains("http://host/v1"), "{shown}");
        assert!(shown.contains("[redacted]"));
    }

    #[test]
    fn unusable_configuration_fails_at_build() {
        let build = |config| EmbeddingAgent::new().config(config).build();
        assert!(build(EmbeddingConfig::new().encoding_format("hex")).is_err());
        assert!(build(EmbeddingConfig::new().dimensions(0)).is_err());
        assert!(build(EmbeddingConfig::new().timeout(0)).is_err());
        assert!(EmbeddingAgent::new().model(" ").build().is_err());
    }

    #[test]
    fn cosine_similarity_is_always_finite() {
        assert_eq!(cosine_similarity(&[1e30, 1e30], &[1e30, 1e30]), 1.0);
        assert_eq!(cosine_similarity(&[1.0], &[-1.0]), -1.0);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::NAN, 1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(cosine_similarity(&[f32::INFINITY, 1.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn every_number_of_a_vector_counts() {
        // Around the number of sums that are kept side by side.
        for len in 1..=17 {
            let one = |at: usize| Vec::from_iter((0..len).map(|i| f32::from(u8::from(i == at))));
            for at in 0..len {
                assert_eq!(cosine_similarity(&one(at), &one(at)), 1.0, "{at} of {len}");
                let other = one((at + 1) % len);
                assert_eq!(cosine_similarity(&one(at), &other), f32::from(u8::from(len == 1)));
            }
        }
    }

    #[test]
    fn nan_scores_sort_last() {
        let mut scores = [0.1, f32::NAN, 0.9, -1.0];
        scores.sort_by(|a, b| best_first(*a, *b));
        assert_eq!(scores[..3], [0.9, 0.1, -1.0]);
        assert!(scores[3].is_nan());
    }
}
