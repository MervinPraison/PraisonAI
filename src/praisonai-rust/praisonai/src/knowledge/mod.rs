//! Knowledge System Module
//!
//! This module provides the full knowledge management system:
//! - `Knowledge` - Main knowledge manager
//! - `KnowledgeConfig` - Configuration for knowledge
//! - `Document` - Document representation
//! - `VectorStore` - Vector store trait and implementations
//! - `Retriever` - Retrieval strategies
//! - `Reranker` - Result reranking
//!
//! # Example
//!
//! ```rust,no_run
//! use praisonai::embedding::EmbeddingAgent;
//! use praisonai::knowledge::{Knowledge, RetrieverProtocol};
//! use std::sync::Arc;
//!
//! # async fn demo() -> praisonai::Result<()> {
//! // Keyword search, no network:
//! let mut knowledge = Knowledge::new().build()?;
//! knowledge.add("Some document content", None)?;
//! let results = knowledge.search("document", 10)?;
//!
//! // Semantic search:
//! let mut knowledge = Knowledge::new()
//!     .embedding_provider(Arc::new(EmbeddingAgent::simple()?))
//!     .build()?;
//! knowledge.add_file("handbook.md")?;
//! knowledge.index().await?;
//! let nearest = knowledge.retrieve("How long do refunds take?", 5).await?;
//! # Ok(())
//! # }
//! ```

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::embedding::{best_first, length, similarity_of_length, EmbeddingProvider};
use crate::error::{Error, Result};

mod index;
use index::{chunk_result, Keyed, VectorIndex};

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

// =============================================================================
// DOCUMENT
// =============================================================================

/// A document in the knowledge base.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    /// Document ID
    pub id: String,
    /// Document content
    pub content: String,
    /// Document metadata
    pub metadata: HashMap<String, String>,
    /// Source path or URL
    pub source: Option<String>,
    /// Filename if from file
    pub filename: Option<String>,
    /// Creation timestamp
    pub created_at: Option<u64>,
    /// Update timestamp
    pub updated_at: Option<u64>,
}

impl Document {
    /// Create a new document
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            content: content.into(),
            metadata: HashMap::new(),
            source: None,
            filename: None,
            created_at: Some(unix_now()),
            updated_at: None,
        }
    }

    /// Set metadata
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Set source
    pub fn source(mut self, source: impl Into<String>) -> Self {
        self.source = Some(source.into());
        self
    }

    /// Set filename
    pub fn filename(mut self, filename: impl Into<String>) -> Self {
        self.filename = Some(filename.into());
        self
    }

    fn to_result(&self, score: f32) -> SearchResultItem {
        SearchResultItem {
            id: self.id.clone(),
            text: self.content.clone(),
            score,
            metadata: self.metadata.clone(),
            source: self.source.clone(),
            filename: self.filename.clone(),
            created_at: self.created_at,
            updated_at: self.updated_at,
        }
    }
}

// =============================================================================
// SEARCH RESULT
// =============================================================================

/// A single search result item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResultItem {
    /// Result ID
    pub id: String,
    /// Result text content
    pub text: String,
    /// Relevance score
    pub score: f32,
    /// Metadata (always a HashMap, never None)
    pub metadata: HashMap<String, String>,
    /// Source
    pub source: Option<String>,
    /// Filename
    pub filename: Option<String>,
    /// Creation timestamp
    pub created_at: Option<u64>,
    /// Update timestamp
    pub updated_at: Option<u64>,
}

impl Default for SearchResultItem {
    fn default() -> Self {
        Self {
            id: String::new(),
            text: String::new(),
            score: 0.0,
            metadata: HashMap::new(),
            source: None,
            filename: None,
            created_at: None,
            updated_at: None,
        }
    }
}

impl SearchResultItem {
    /// Create a new search result item
    pub fn new(id: impl Into<String>, text: impl Into<String>, score: f32) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            score,
            ..Default::default()
        }
    }
}

/// Container for search results.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SearchResult {
    /// List of result items
    pub results: Vec<SearchResultItem>,
    /// Search metadata
    pub metadata: HashMap<String, String>,
    /// Original query
    pub query: String,
    /// Total count (may differ from results.len() if paginated)
    pub total_count: Option<usize>,
}

impl SearchResult {
    /// Create a new search result
    pub fn new(query: impl Into<String>, results: Vec<SearchResultItem>) -> Self {
        let len = results.len();
        Self {
            results,
            metadata: HashMap::new(),
            query: query.into(),
            total_count: Some(len),
        }
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    /// Get result count
    pub fn len(&self) -> usize {
        self.results.len()
    }
}

/// Result of adding content to knowledge store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddResult {
    /// ID of added item
    pub id: String,
    /// Whether operation succeeded
    pub success: bool,
    /// Optional message
    pub message: String,
    /// Metadata
    pub metadata: HashMap<String, String>,
}

impl Default for AddResult {
    fn default() -> Self {
        Self {
            id: String::new(),
            success: true,
            message: String::new(),
            metadata: HashMap::new(),
        }
    }
}

impl AddResult {
    /// Create a successful add result
    pub fn success(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            success: true,
            ..Default::default()
        }
    }

    /// Create a failed add result
    pub fn failure(message: impl Into<String>) -> Self {
        Self {
            success: false,
            message: message.into(),
            ..Default::default()
        }
    }
}

// =============================================================================
// VECTOR STORE PROTOCOL
// =============================================================================

/// A vector record in the store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VectorRecord {
    /// Record ID
    pub id: String,
    /// Text content
    pub text: String,
    /// Embedding vector
    pub embedding: Vec<f32>,
    /// Metadata
    pub metadata: HashMap<String, String>,
}

impl VectorRecord {
    /// Create a new vector record
    pub fn new(id: impl Into<String>, text: impl Into<String>, embedding: Vec<f32>) -> Self {
        Self {
            id: id.into(),
            text: text.into(),
            embedding,
            metadata: HashMap::new(),
        }
    }
}

/// Protocol for vector store implementations.
#[async_trait]
pub trait VectorStoreProtocol: Send + Sync {
    /// Add a record to the store, replacing any record with the same ID
    async fn add(&mut self, record: VectorRecord) -> Result<String>;

    /// Search for similar records
    async fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchResultItem>>;

    /// Get a record by ID
    async fn get(&self, id: &str) -> Result<Option<VectorRecord>>;

    /// Delete a record by ID
    async fn delete(&mut self, id: &str) -> Result<bool>;

    /// Get all records
    async fn get_all(&self, limit: usize) -> Result<Vec<VectorRecord>>;

    /// Clear all records
    async fn clear(&mut self) -> Result<()>;

    /// Get record count
    fn len(&self) -> usize;

    /// Check if empty
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// In-memory vector store implementation.
///
/// Compares the query with every record. All vectors must have the same length.
#[derive(Debug, Default)]
pub struct InMemoryVectorStore {
    /// Each with the length of its vector.
    records: Keyed<(VectorRecord, f64)>,
}

impl InMemoryVectorStore {
    /// Create a new in-memory vector store
    pub fn new() -> Self {
        Self::default()
    }

    /// Vectors of another length (from another model) would silently score 0.
    fn check_dimensions(&self, vector: &[f32]) -> Result<()> {
        match self.records.items().first() {
            Some((first, _)) if first.embedding.len() != vector.len() => Err(Error::Embedding(format!(
                "the store holds vectors of {} dimensions, got {}",
                first.embedding.len(),
                vector.len()
            ))),
            _ if vector.is_empty() => Err(Error::Embedding("the vector is empty".into())),
            _ => Ok(()),
        }
    }
}

#[async_trait]
impl VectorStoreProtocol for InMemoryVectorStore {
    async fn add(&mut self, record: VectorRecord) -> Result<String> {
        self.check_dimensions(&record.embedding)?;
        let id = record.id.clone();
        let length = length(&record.embedding);
        self.records.insert(id.clone(), (record, length));
        Ok(id)
    }

    async fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchResultItem>> {
        self.check_dimensions(query_embedding)?;
        let query_length = length(query_embedding);
        let score = |record: &VectorRecord, length: f64| {
            similarity_of_length(query_embedding, query_length, &record.embedding, length)
        };
        let records = self.records.items().iter();
        let mut scored: Vec<(f32, &VectorRecord)> = records
            .map(|(record, length)| (score(record, *length), record))
            .collect();

        scored.sort_by(|a, b| best_first(a.0, b.0));

        Ok(scored
            .into_iter()
            .take(limit)
            .map(|(score, record)| SearchResultItem {
                metadata: record.metadata.clone(),
                ..SearchResultItem::new(&record.id, &record.text, score)
            })
            .collect())
    }

    async fn get(&self, id: &str) -> Result<Option<VectorRecord>> {
        Ok(self.records.get(id).map(|(record, _)| record.clone()))
    }

    async fn delete(&mut self, id: &str) -> Result<bool> {
        Ok(self.records.remove(id).is_some())
    }

    async fn get_all(&self, limit: usize) -> Result<Vec<VectorRecord>> {
        let records = self.records.items().iter().take(limit);
        Ok(records.map(|(record, _)| record.clone()).collect())
    }

    async fn clear(&mut self) -> Result<()> {
        self.records.clear();
        Ok(())
    }

    fn len(&self) -> usize {
        self.records.items().len()
    }
}

// =============================================================================
// RETRIEVAL
// =============================================================================

/// Retrieval strategy enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalStrategy {
    /// Simple similarity search
    #[default]
    Similarity,
    /// Keyword-based search
    Keyword,
    /// Hybrid (similarity + keyword)
    Hybrid,
    /// Multi-query retrieval. Not implemented: retrieving with it is an error.
    MultiQuery,
}

/// Retrieval result with additional metadata.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalResult {
    /// Retrieved items
    pub items: Vec<SearchResultItem>,
    /// Strategy used
    pub strategy: RetrievalStrategy,
    /// Query used
    pub query: String,
    /// Time taken in ms
    pub time_ms: u64,
}

impl RetrievalResult {
    /// Create a new retrieval result
    pub fn new(query: impl Into<String>, items: Vec<SearchResultItem>, strategy: RetrievalStrategy) -> Self {
        Self {
            items,
            strategy,
            query: query.into(),
            time_ms: 0,
        }
    }
}

/// Protocol for retriever implementations.
#[async_trait]
pub trait RetrieverProtocol: Send + Sync {
    /// Retrieve relevant documents
    async fn retrieve(&self, query: &str, limit: usize) -> Result<RetrievalResult>;

    /// Get retrieval strategy
    fn strategy(&self) -> RetrievalStrategy;
}

// =============================================================================
// RERANKER
// =============================================================================

/// Rerank result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankResult {
    /// Reranked items
    pub items: Vec<SearchResultItem>,
    /// Original query
    pub query: String,
}

/// Protocol for reranker implementations. Call them on your search results;
/// `Knowledge` does not take one.
#[async_trait]
pub trait RerankerProtocol: Send + Sync {
    /// Rerank search results
    async fn rerank(&self, query: &str, items: Vec<SearchResultItem>, limit: usize) -> Result<RerankResult>;
}

/// Zero-dependency lexical reranker that blends query term overlap and
/// exact-phrase matches with original retrieval scores.
///
/// When no item shares lexical overlap with the query, original score ordering
/// is preserved.
#[derive(Debug, Default)]
pub struct SimpleReranker;

impl SimpleReranker {
    /// Create a new simple reranker
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl RerankerProtocol for SimpleReranker {
    async fn rerank(&self, query: &str, items: Vec<SearchResultItem>, limit: usize) -> Result<RerankResult> {
        Ok(RerankResult {
            items: rerank_items(query, items, limit),
            query: query.to_string(),
        })
    }
}

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in", "is", "it",
    "of", "on", "or", "that", "the", "to", "was", "were", "will", "with",
];

/// Tokenize text into lowercase alphanumeric terms, dropping common stopwords
/// whenever at least one non-stopword term exists.
fn content_tokens(text: &str) -> HashSet<String> {
    let lower = text.to_lowercase();
    let all: HashSet<String> = words(&lower).map(str::to_string).collect();
    let filtered: HashSet<String> = all
        .iter()
        .filter(|term| !STOPWORDS.contains(&term.as_str()))
        .cloned()
        .collect();
    if filtered.is_empty() {
        all
    } else {
        filtered
    }
}

/// Rerank retrieved items by blending lexical query overlap and exact-phrase
/// matches with each item's original score.
///
/// When no item has lexical overlap with `query`, original scores and ordering
/// are preserved.
pub(crate) fn rerank_items(
    query: &str,
    mut items: Vec<SearchResultItem>,
    limit: usize,
) -> Vec<SearchResultItem> {
    if limit == 0 || items.is_empty() {
        return Vec::new();
    }

    let terms = content_tokens(query);
    let query_lower = query.to_lowercase();
    let query_ordered: Vec<&str> = words(&query_lower).collect();
    let has_phrase = query_ordered.len() >= 2
        || (!query_ordered.is_empty() && query.trim().chars().count() >= 3);

    let lexical_scores: Vec<f32> = items
        .iter()
        .map(|item| {
            if terms.is_empty() {
                return 0.0;
            }
            let lower = item.text.to_lowercase();
            let item_ordered: Vec<&str> = words(&lower).collect();
            let item_tokens: HashSet<&str> = item_ordered.iter().copied().collect();
            let matched = terms
                .iter()
                .filter(|term| item_tokens.contains(term.as_str()))
                .count();
            let overlap = matched as f32 / terms.len() as f32;
            let phrase_bonus =
                if has_phrase && contains_token_sequence(&item_ordered, &query_ordered) {
                    0.15
                } else {
                    0.0
                };
            (0.85 * overlap + phrase_bonus).min(1.0)
        })
        .collect();

    if lexical_scores.iter().any(|&score| score > 0.0) {
        for (item, lexical) in items.iter_mut().zip(lexical_scores) {
            if !item.score.is_nan() {
                item.score = 0.5 * item.score + 0.5 * lexical;
            }
        }
    }

    items.sort_by(|a, b| best_first(a.score, b.score));
    items.truncate(limit);
    items
}

fn contains_token_sequence(haystack: &[&str], needle: &[&str]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|window| window == needle)
}

// =============================================================================
// INDEX
// =============================================================================

/// Index type enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IndexType {
    /// Vector index
    #[default]
    Vector,
    /// Keyword index
    Keyword,
    /// Hybrid index
    Hybrid,
}

/// Index statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    /// Number of documents
    pub document_count: usize,
    /// Index type
    pub index_type: IndexType,
    /// Last updated timestamp
    pub last_updated: Option<u64>,
}

// =============================================================================
// QUERY ENGINE
// =============================================================================

/// Query mode enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryMode {
    /// Simple query
    #[default]
    Simple,
    /// Sub-question decomposition
    SubQuestion,
    /// Tree-based query
    Tree,
}

/// Query result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResult {
    /// Answer text
    pub answer: String,
    /// Source documents
    pub sources: Vec<SearchResultItem>,
    /// Query mode used
    pub mode: QueryMode,
}

// =============================================================================
// CHUNKING
// =============================================================================

/// Chunking strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkingStrategy {
    /// Fixed size chunks
    #[default]
    FixedSize,
    /// One chunk per sentence
    Sentence,
    /// One chunk per paragraph (paragraphs are separated by blank lines)
    Paragraph,
    /// Group adjacent sentences by lexical token cohesion (no embeddings required)
    Semantic,
}

/// Chunking configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkingConfig {
    /// Chunk size in characters. Sentences and paragraphs over it are split.
    pub chunk_size: usize,
    /// Characters repeated from the end of the previous fixed-size chunk
    pub chunk_overlap: usize,
    /// Chunking strategy
    pub strategy: ChunkingStrategy,
}

impl Default for ChunkingConfig {
    fn default() -> Self {
        Self {
            chunk_size: 1000,
            chunk_overlap: 200,
            strategy: ChunkingStrategy::FixedSize,
        }
    }
}

impl ChunkingConfig {
    /// Check that chunking can make progress. `KnowledgeBuilder::build` does.
    pub fn validate(&self) -> Result<()> {
        if self.chunk_size == 0 {
            return Err(Error::config("chunk_size must be at least 1"));
        }
        if self.chunk_overlap >= self.chunk_size {
            return Err(Error::config(format!(
                "chunk_overlap ({}) must be smaller than chunk_size ({})",
                self.chunk_overlap, self.chunk_size
            )));
        }
        Ok(())
    }
}

/// Chunking utility.
#[derive(Debug, Default)]
pub struct Chunking {
    config: ChunkingConfig,
}

impl Chunking {
    /// Create a new chunking utility
    pub fn new(config: ChunkingConfig) -> Self {
        Self { config }
    }

    /// Chunk text into smaller pieces
    ///
    /// This cannot report an error, so a configuration that
    /// [`ChunkingConfig::validate`] rejects is corrected: a size of 0 becomes
    /// the default size, and too large an overlap becomes half the size.
    pub fn chunk(&self, text: &str) -> Vec<String> {
        let size = match self.config.chunk_size {
            0 => ChunkingConfig::default().chunk_size,
            size => size,
        };
        let overlap = match self.config.chunk_overlap {
            overlap if overlap < size => overlap,
            _ => size / 2,
        };
        match self.config.strategy {
            ChunkingStrategy::Semantic => semantic_chunks(text, size, overlap),
            ChunkingStrategy::FixedSize => windows(text, size, overlap)
                .into_iter()
                .map(str::to_string)
                .collect(),
            ChunkingStrategy::Sentence => sentences(text)
                .into_iter()
                .flat_map(|piece| windows(piece, size, overlap))
                .map(str::to_string)
                .collect(),
            ChunkingStrategy::Paragraph => paragraphs(text)
                .into_iter()
                .flat_map(|piece| windows(piece, size, overlap))
                .map(str::to_string)
                .collect(),
        }
    }
}

const SEMANTIC_SIMILARITY_THRESHOLD: f32 = 0.15;

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let shared = a.intersection(b).count();
    let union = a.len() + b.len() - shared;
    if union == 0 {
        0.0
    } else {
        shared as f32 / union as f32
    }
}

/// Group consecutive sentences with sufficient adjacent-sentence lexical token
/// overlap while respecting `chunk_size` (in characters). Oversized single
/// sentences are split with [`windows`].
fn semantic_chunks(text: &str, chunk_size: usize, overlap: usize) -> Vec<String> {
    let sents = sentences(text);
    if sents.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;
    let mut prev_tokens: Option<HashSet<String>> = None;

    for sentence in sents {
        let sent_chars = sentence.chars().count();
        let sent_tokens = content_tokens(sentence);

        if sent_chars > chunk_size {
            if !current.is_empty() {
                chunks.push(std::mem::take(&mut current));
                current_chars = 0;
            }
            chunks.extend(windows(sentence, chunk_size, overlap).into_iter().map(str::to_string));
            prev_tokens = None;
            continue;
        }

        if current.is_empty() {
            current.push_str(sentence);
            current_chars = sent_chars;
            prev_tokens = Some(sent_tokens);
            continue;
        }

        let sim = prev_tokens
            .as_ref()
            .map_or(0.0, |prev| jaccard_similarity(prev, &sent_tokens));
        let fits = current_chars.saturating_add(1).saturating_add(sent_chars) <= chunk_size;

        if sim >= SEMANTIC_SIMILARITY_THRESHOLD && fits {
            current.push(' ');
            current.push_str(sentence);
            current_chars += 1 + sent_chars;
        } else {
            chunks.push(std::mem::take(&mut current));
            current.push_str(sentence);
            current_chars = sent_chars;
        }
        prev_tokens = Some(sent_tokens);
    }

    if !current.is_empty() {
        chunks.push(current);
    }
    chunks
}

/// Cut `text` into pieces of `size` characters, each starting `overlap`
/// characters before the end of the previous one. Needs `overlap < size`.
fn windows(text: &str, size: usize, overlap: usize) -> Vec<&str> {
    let advance = |from: usize, chars: usize| {
        let rest = &text[from..];
        from + rest.char_indices().nth(chars).map_or(rest.len(), |(i, _)| i)
    };
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let end = advance(start, size);
        pieces.push(&text[start..end]);
        if end == text.len() {
            break;
        }
        start = advance(start, size - overlap);
    }
    pieces
}

/// Split after sentence punctuation. A `.`, `!` or `?` only ends a sentence
/// before white space, so that "3.14" and "example.com" stay whole.
fn sentences(text: &str) -> Vec<&str> {
    let mut ends = Vec::new();
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let next = chars.peek().map(|&(_, next)| next);
        let ends_here = match c {
            '.' | '!' | '?' => next.is_none_or(char::is_whitespace),
            '。' | '！' | '？' => true,
            _ => false,
        };
        if ends_here {
            ends.push(i + c.len_utf8());
        }
    }
    split_trimmed(text, ends)
}

/// Split at blank lines, whatever the line endings.
fn paragraphs(text: &str) -> Vec<&str> {
    let mut ends = Vec::new();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        offset += line.len();
        if line.trim().is_empty() {
            ends.push(offset);
        }
    }
    split_trimmed(text, ends)
}

/// Cut `text` at the given ascending offsets and drop pieces that are blank.
fn split_trimmed(text: &str, mut ends: Vec<usize>) -> Vec<&str> {
    ends.push(text.len());
    let mut start = 0;
    ends.into_iter()
        .map(|end| text[std::mem::replace(&mut start, end)..end].trim())
        .filter(|piece| !piece.is_empty())
        .collect()
}

// =============================================================================
// KNOWLEDGE CONFIG
// =============================================================================

/// Knowledge configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeConfig {
    /// Chunking configuration
    pub chunking: ChunkingConfig,
    /// Retrieval strategy
    pub retrieval_strategy: RetrievalStrategy,
    /// Default search limit
    pub default_limit: usize,
    /// Enable lexical reranking during [`RetrieverProtocol::retrieve`],
    /// over-fetching candidates and blending query overlap with retrieval scores.
    pub enable_reranking: bool,
    /// User ID for scoping: stored with every document that is added, and only
    /// documents that carry it are found
    pub user_id: Option<String>,
    /// Agent ID for scoping, used like `user_id`
    pub agent_id: Option<String>,
}

impl Default for KnowledgeConfig {
    fn default() -> Self {
        Self {
            chunking: ChunkingConfig::default(),
            retrieval_strategy: RetrievalStrategy::Similarity,
            default_limit: 10,
            enable_reranking: false,
            user_id: None,
            agent_id: None,
        }
    }
}

impl KnowledgeConfig {
    /// Create a new config
    pub fn new() -> Self {
        Self::default()
    }

    /// Set chunking config
    pub fn chunking(mut self, config: ChunkingConfig) -> Self {
        self.chunking = config;
        self
    }

    /// Set retrieval strategy
    pub fn retrieval_strategy(mut self, strategy: RetrievalStrategy) -> Self {
        self.retrieval_strategy = strategy;
        self
    }

    /// Set default limit, for your own use: each search takes its limit.
    pub fn default_limit(mut self, limit: usize) -> Self {
        self.default_limit = limit;
        self
    }

    /// Enable lexical reranking during [`RetrieverProtocol::retrieve`].
    pub fn enable_reranking(mut self, enable: bool) -> Self {
        self.enable_reranking = enable;
        self
    }

    /// Set user ID
    pub fn user_id(mut self, id: impl Into<String>) -> Self {
        self.user_id = Some(id.into());
        self
    }

    /// Set agent ID
    pub fn agent_id(mut self, id: impl Into<String>) -> Self {
        self.agent_id = Some(id.into());
        self
    }
}

// =============================================================================
// KNOWLEDGE STORE PROTOCOL
// =============================================================================

/// Protocol for knowledge store backends. `Knowledge` does not take one.
#[async_trait]
pub trait KnowledgeStoreProtocol: Send + Sync {
    /// Search for relevant content
    async fn search(
        &self,
        query: &str,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        limit: usize,
    ) -> Result<SearchResult>;

    /// Add content to the store
    async fn add(
        &mut self,
        content: &str,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        metadata: Option<HashMap<String, String>>,
    ) -> Result<AddResult>;

    /// Get item by ID
    async fn get(&self, item_id: &str) -> Result<Option<SearchResultItem>>;

    /// Get all items
    async fn get_all(
        &self,
        user_id: Option<&str>,
        agent_id: Option<&str>,
        limit: usize,
    ) -> Result<SearchResult>;

    /// Update an item
    async fn update(&mut self, item_id: &str, content: &str) -> Result<AddResult>;

    /// Delete an item
    async fn delete(&mut self, item_id: &str) -> Result<bool>;

    /// Delete all items
    async fn delete_all(&mut self, user_id: Option<&str>, agent_id: Option<&str>) -> Result<bool>;
}

// =============================================================================
// KNOWLEDGE
// =============================================================================

/// Largest file that [`Knowledge::add_file`] reads.
const MAX_FILE_BYTES: u64 = 20 * 1024 * 1024;

/// Main knowledge manager.
///
/// [`search`](Self::search) finds whole documents by keyword.
/// [`retrieve`](RetrieverProtocol::retrieve) finds chunks: by meaning when an
/// embedding provider was given, else by keyword.
#[derive(Debug, Default)]
pub struct Knowledge {
    /// Configuration
    pub config: KnowledgeConfig,
    /// Documents
    documents: Keyed<Document>,
    /// Chunking utility
    chunking: Chunking,
    /// Vectors of the documents, when there is an embedding provider
    vectors: Option<VectorIndex>,
}

impl Knowledge {
    /// Create a new knowledge builder
    #[allow(clippy::new_ret_no_self)]
    pub fn new() -> KnowledgeBuilder {
        KnowledgeBuilder::default()
    }

    /// Add content to knowledge base
    pub fn add(&mut self, content: &str, metadata: Option<HashMap<String, String>>) -> Result<AddResult> {
        let mut doc = Document::new(content);
        doc.metadata.extend(metadata.unwrap_or_default());
        self.add_document(doc)
    }

    /// Add a document. One with the same ID is replaced.
    pub fn add_document(&mut self, mut document: Document) -> Result<AddResult> {
        require_content(&document.content)?;
        for (key, value) in self.scope() {
            document
                .metadata
                .entry(key.to_string())
                .or_insert_with(|| value.to_string());
        }
        let id = document.id.clone();
        if let Some(vectors) = &mut self.vectors {
            vectors.changed(&id);
        }
        let mut result = AddResult::success(id.clone());
        if self.documents.insert(id, document).is_some() {
            result.message = "replaced the document with this ID".to_string();
        }
        Ok(result)
    }

    /// Add a UTF-8 text file. Binary, oversized and missing files are errors.
    pub fn add_file(&mut self, path: impl AsRef<Path>) -> Result<AddResult> {
        let path = path.as_ref();
        let mut document = Document::new(crate::fsutil::read_text_file(path, MAX_FILE_BYTES)?)
            .source(path.display().to_string());
        document.filename = path.file_name().map(|n| n.to_string_lossy().into_owned());
        self.add_document(document)
            .map_err(|e| e.with_context(path.display().to_string()))
    }

    /// Replace the content of a document.
    pub fn update(&mut self, id: &str, content: &str) -> Result<AddResult> {
        require_content(content)?;
        let document = self
            .documents
            .get_mut(id)
            .ok_or_else(|| Error::memory(format!("no knowledge document with ID {id:?}")))?;
        document.content = content.to_string();
        document.updated_at = Some(unix_now());
        if let Some(vectors) = &mut self.vectors {
            vectors.changed(id);
        }
        Ok(AddResult::success(id))
    }

    /// Embed the documents added or changed since the last call, and store
    /// their vectors. Returns how many documents that were.
    ///
    /// Call it before retrieving by meaning. After an error, calling it again
    /// continues with the documents that are left.
    pub async fn index(&mut self) -> Result<usize> {
        match &mut self.vectors {
            Some(vectors) => vectors.update(&self.documents, &self.chunking).await,
            None => Err(Error::config(
                "indexing needs an embedding provider: set KnowledgeBuilder::embedding_provider",
            )),
        }
    }

    /// Find documents by keyword, best match first.
    ///
    /// A document that contains the whole query scores 1.0. Otherwise the score
    /// is the share of the query's words that it contains. For search by
    /// meaning, see [`RetrieverProtocol::retrieve`].
    pub fn search(&self, query: &str, limit: usize) -> Result<SearchResult> {
        let matches = self.keyword_matches(query, |doc| vec![(doc.content.as_str().into(), None)]);
        let total = matches.len();
        let results = matches
            .into_iter()
            .take(limit)
            .map(|m| m.doc.to_result(m.score))
            .collect();
        let mut result = SearchResult::new(query, results);
        result.total_count = Some(total);
        Ok(result)
    }

    /// Chunks that match by keyword, best first.
    fn keyword_chunks(&self, query: &str, limit: usize) -> Vec<SearchResultItem> {
        let chunks = |doc: &Document| {
            let chunks = self.chunking.chunk(&doc.content);
            let numbered = chunks.into_iter().enumerate();
            numbered.map(|(n, text)| (text.into(), Some(n))).collect()
        };
        self.keyword_matches(query, chunks)
            .into_iter()
            .take(limit)
            .map(|m| chunk_result(m.doc, m.chunk.unwrap_or(0), m.text.into_owned(), m.score))
            .collect()
    }

    /// Get document by ID
    pub fn get(&self, id: &str) -> Option<&Document> {
        self.documents.get(id)
    }

    /// Delete document by ID
    pub fn delete(&mut self, id: &str) -> bool {
        if let Some(vectors) = &mut self.vectors {
            vectors.removed(id);
        }
        self.documents.remove(id).is_some()
    }

    /// Clear all documents
    pub fn clear(&mut self) {
        if let Some(vectors) = &mut self.vectors {
            vectors.cleared();
        }
        self.documents.clear();
    }

    /// Get document count
    pub fn len(&self) -> usize {
        self.documents.items().len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Chunk text using configured strategy
    pub fn chunk(&self, text: &str) -> Vec<String> {
        self.chunking.chunk(text)
    }

    /// The metadata that a document must carry to be found.
    fn scope(&self) -> Vec<(&'static str, String)> {
        [
            ("user_id", &self.config.user_id),
            ("agent_id", &self.config.agent_id),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key, value.clone()?)))
        .collect()
    }
}

#[async_trait]
impl RetrieverProtocol for Knowledge {
    /// Find the chunks that best answer `query`.
    ///
    /// Without an embedding provider this always searches by keyword; the
    /// `strategy` of the result says so. With one, documents that were not
    /// [indexed](Knowledge::index) are an error, not a silent gap.
    async fn retrieve(&self, query: &str, limit: usize) -> Result<RetrievalResult> {
        let started = Instant::now();
        let strategy = self.strategy();
        let scope = self.scope();
        let in_scope = |item: &SearchResultItem| is_in_scope(&scope, &item.metadata);

        let fetch_limit = if self.config.enable_reranking {
            limit.saturating_mul(3).max(limit)
        } else {
            limit
        };

        let items = match (strategy, &self.vectors) {
            _ if query.trim().is_empty() || limit == 0 => Vec::new(),
            (RetrievalStrategy::MultiQuery, _) => {
                return Err(Error::unsupported(
                    "multi-query retrieval; use Similarity, Keyword or Hybrid",
                ))
            }
            (RetrievalStrategy::Similarity, Some(vectors)) => {
                vectors.search(&self.documents, query, fetch_limit, in_scope).await?
            }
            (RetrievalStrategy::Hybrid, Some(vectors)) => {
                // Look further than `fetch_limit`: an average can lift lower hits.
                let depth = fetch_limit.saturating_mul(4);
                let nearest = vectors.search(&self.documents, query, depth, in_scope).await?;
                average_scores(nearest, self.keyword_chunks(query, depth), fetch_limit)
            }
            _ => self.keyword_chunks(query, fetch_limit),
        };
        let items = if self.config.enable_reranking {
            rerank_items(query, items, limit)
        } else {
            items
        };
        let mut result = RetrievalResult::new(query, items, strategy);
        result.time_ms = started.elapsed().as_millis().try_into().unwrap_or(u64::MAX);
        Ok(result)
    }

    /// The strategy that `retrieve` uses.
    fn strategy(&self) -> RetrievalStrategy {
        match self.config.retrieval_strategy {
            RetrievalStrategy::Similarity | RetrievalStrategy::Hybrid if self.vectors.is_none() => {
                RetrievalStrategy::Keyword
            }
            configured => configured,
        }
    }
}

fn require_content(content: &str) -> Result<()> {
    if content.trim().is_empty() {
        return Err(Error::memory("knowledge content is empty"));
    }
    Ok(())
}

fn is_in_scope(scope: &[(&str, String)], metadata: &HashMap<String, String>) -> bool {
    scope.iter().all(|(key, value)| metadata.get(*key) == Some(value))
}

/// Merge two result lists by the mean of their scores. A chunk that is missing
/// from one list scores 0 there.
fn average_scores(
    a: Vec<SearchResultItem>,
    b: Vec<SearchResultItem>,
    limit: usize,
) -> Vec<SearchResultItem> {
    let mut merged = Keyed::default();
    for mut item in a.into_iter().chain(b) {
        item.score /= 2.0;
        match merged.get_mut(&item.id) {
            None => {
                merged.insert(item.id.clone(), item);
            }
            Some(SearchResultItem { score, .. }) => *score += item.score,
        }
    }
    let mut items = merged.into_items();
    items.sort_by(|a, b| best_first(a.score, b.score));
    items.truncate(limit);
    items
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty())
}

/// A text that matches a keyword query.
struct KeywordMatch<'a> {
    doc: &'a Document,
    chunk: Option<usize>,
    text: std::borrow::Cow<'a, str>,
    score: f32,
}

impl Knowledge {
    /// Score the texts that `split` takes from each document in scope, and
    /// return those that match, best first. A blank query matches nothing.
    fn keyword_matches<'a>(
        &'a self,
        query: &str,
        split: impl Fn(&'a Document) -> Vec<(std::borrow::Cow<'a, str>, Option<usize>)>,
    ) -> Vec<KeywordMatch<'a>> {
        let phrase = query.trim().to_lowercase();
        if phrase.is_empty() {
            return Vec::new();
        }
        let wanted: HashSet<&str> = words(&phrase).collect();
        let score = |text: &str| {
            let text = text.to_lowercase();
            if text.contains(&phrase) {
                return 1.0;
            }
            let found: HashSet<&str> = words(&text).filter(|w| wanted.contains(w)).collect();
            found.len() as f32 / wanted.len().max(1) as f32
        };
        let scope = self.scope();
        let documents = self.documents.items().iter();
        let mut matches: Vec<_> = documents
            .filter(|doc| is_in_scope(&scope, &doc.metadata))
            .flat_map(|doc| split(doc).into_iter().map(move |(text, chunk)| (doc, text, chunk)))
            .map(|(doc, text, chunk)| KeywordMatch { doc, chunk, score: score(&text), text })
            .filter(|m| m.score > 0.0)
            .collect();
        matches.sort_by(|a, b| best_first(a.score, b.score));
        matches
    }
}

/// Builder for Knowledge
#[derive(Default)]
pub struct KnowledgeBuilder {
    config: KnowledgeConfig,
    embedder: Option<Arc<dyn EmbeddingProvider>>,
    store: Option<Box<dyn VectorStoreProtocol>>,
}

impl std::fmt::Debug for KnowledgeBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KnowledgeBuilder")
            .field("config", &self.config)
            .field("has_embedding_provider", &self.embedder.is_some())
            .field("has_vector_store", &self.store.is_some())
            .finish()
    }
}

impl KnowledgeBuilder {
    /// Set config
    pub fn config(mut self, config: KnowledgeConfig) -> Self {
        self.config = config;
        self
    }

    /// Set chunking config
    pub fn chunking(mut self, config: ChunkingConfig) -> Self {
        self.config.chunking = config;
        self
    }

    /// Set retrieval strategy
    pub fn retrieval_strategy(mut self, strategy: RetrievalStrategy) -> Self {
        self.config.retrieval_strategy = strategy;
        self
    }

    /// Retrieve by meaning, with vectors from this provider
    pub fn embedding_provider(mut self, provider: Arc<dyn EmbeddingProvider>) -> Self {
        self.embedder = Some(provider);
        self
    }

    /// Keep the vectors here instead of in an [`InMemoryVectorStore`]
    pub fn vector_store(mut self, store: Box<dyn VectorStoreProtocol>) -> Self {
        self.store = Some(store);
        self
    }

    /// Build the Knowledge instance. Fails on a configuration that cannot work.
    pub fn build(self) -> Result<Knowledge> {
        self.config.chunking.validate()?;
        let vectors = match (self.embedder, self.store) {
            (Some(embedder), store) => Some(VectorIndex::new(
                embedder,
                store.unwrap_or_else(|| Box::new(InMemoryVectorStore::new())),
            )),
            (None, Some(_)) => {
                return Err(Error::config("a vector store needs an embedding provider"))
            }
            (None, None) => None,
        };
        Ok(Knowledge {
            chunking: Chunking::new(self.config.chunking.clone()),
            config: self.config,
            documents: Keyed::default(),
            vectors,
        })
    }
}

// =============================================================================
// ERRORS
// =============================================================================

/// Knowledge backend error.
#[derive(Debug, Clone)]
pub struct KnowledgeBackendError {
    /// Error message
    pub message: String,
    /// Backend name
    pub backend: Option<String>,
}

impl std::fmt::Display for KnowledgeBackendError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(backend) = &self.backend {
            write!(f, "Knowledge backend '{}' error: {}", backend, self.message)
        } else {
            write!(f, "Knowledge error: {}", self.message)
        }
    }
}

impl std::error::Error for KnowledgeBackendError {}

/// Scope required error.
#[derive(Debug, Clone)]
pub struct ScopeRequiredError {
    /// Backend name
    pub backend: Option<String>,
}

impl std::fmt::Display for ScopeRequiredError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "At least one of 'user_id', 'agent_id', or 'run_id' must be provided{}",
            self.backend
                .as_ref()
                .map(|b| format!(" for {} backend", b))
                .unwrap_or_default()
        )
    }
}

impl std::error::Error for ScopeRequiredError {}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedding::cosine_similarity;

    #[test]
    fn test_document_creation() {
        let doc = Document::new("Test content")
            .source("test.txt")
            .metadata("key", "value");

        assert!(!doc.id.is_empty());
        assert_eq!(doc.content, "Test content");
        assert_eq!(doc.source, Some("test.txt".to_string()));
        assert_eq!(doc.metadata.get("key"), Some(&"value".to_string()));
    }

    #[test]
    fn test_search_result_item() {
        let item = SearchResultItem::new("id1", "text", 0.95);
        assert_eq!(item.id, "id1");
        assert_eq!(item.text, "text");
        assert_eq!(item.score, 0.95);
    }

    #[test]
    fn test_search_result() {
        let items = vec![
            SearchResultItem::new("1", "text1", 0.9),
            SearchResultItem::new("2", "text2", 0.8),
        ];
        let result = SearchResult::new("query", items);

        assert_eq!(result.query, "query");
        assert_eq!(result.len(), 2);
        assert!(!result.is_empty());
    }

    #[test]
    fn test_add_result() {
        let success = AddResult::success("id123");
        assert!(success.success);
        assert_eq!(success.id, "id123");

        let failure = AddResult::failure("Something went wrong");
        assert!(!failure.success);
        assert_eq!(failure.message, "Something went wrong");
    }

    #[tokio::test]
    async fn test_in_memory_vector_store() {
        let mut store = InMemoryVectorStore::new();

        let record = VectorRecord::new("1", "test text", vec![1.0, 0.0, 0.0]);
        store.add(record).await.unwrap();

        assert_eq!(store.len(), 1);

        let results = store.search(&[1.0, 0.0, 0.0], 10).await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "1");

        let record = store.get("1").await.unwrap();
        assert!(record.is_some());

        store.delete("1").await.unwrap();
        assert!(store.is_empty());
    }

    #[tokio::test]
    async fn test_simple_reranker() {
        let reranker = SimpleReranker::new();
        let items = vec![
            SearchResultItem::new("1", "text1", 0.5),
            SearchResultItem::new("2", "text2", 0.9),
            SearchResultItem::new("3", "text3", 0.7),
        ];

        let result = reranker.rerank("query", items, 2).await.unwrap();
        assert_eq!(result.items.len(), 2);
        assert_eq!(result.items[0].id, "2"); // Highest score first
        assert_eq!(result.items[1].id, "3");
    }

    #[test]
    fn test_chunking_fixed_size() {
        let config = ChunkingConfig {
            chunk_size: 10,
            chunk_overlap: 2,
            strategy: ChunkingStrategy::FixedSize,
        };
        let chunking = Chunking::new(config);
        let chunks = chunking.chunk("Hello world, this is a test");

        assert!(!chunks.is_empty());
    }

    #[test]
    fn test_chunking_by_sentence() {
        let config = ChunkingConfig {
            chunk_size: 100,
            chunk_overlap: 0,
            strategy: ChunkingStrategy::Sentence,
        };
        let chunking = Chunking::new(config);
        let chunks = chunking.chunk("First sentence. Second sentence! Third sentence?");

        assert_eq!(chunks.len(), 3);
    }

    #[test]
    fn test_knowledge_config() {
        let config = KnowledgeConfig::new()
            .default_limit(20)
            .enable_reranking(true)
            .user_id("user123");

        assert_eq!(config.default_limit, 20);
        assert!(config.enable_reranking);
        assert_eq!(config.user_id, Some("user123".to_string()));
    }

    #[test]
    fn test_knowledge_builder() {
        let knowledge = Knowledge::new()
            .config(KnowledgeConfig::new().default_limit(5))
            .build()
            .unwrap();

        assert_eq!(knowledge.config.default_limit, 5);
        assert!(knowledge.is_empty());
    }

    #[test]
    fn test_knowledge_add_and_search() {
        let mut knowledge = Knowledge::new().build().unwrap();

        knowledge.add("Hello world", None).unwrap();
        knowledge.add("Goodbye world", None).unwrap();

        let results = knowledge.search("hello", 10).unwrap();
        assert_eq!(results.len(), 1);
        assert!(results.results[0].text.contains("Hello"));
    }

    #[test]
    fn test_knowledge_delete() {
        let mut knowledge = Knowledge::new().build().unwrap();

        let result = knowledge.add("Test content", None).unwrap();
        assert_eq!(knowledge.len(), 1);

        knowledge.delete(&result.id);
        assert!(knowledge.is_empty());
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 1.0).abs() < 0.001);

        let c = vec![0.0, 1.0, 0.0];
        let sim2 = cosine_similarity(&a, &c);
        assert!(sim2.abs() < 0.001);
    }

    fn chunks(strategy: ChunkingStrategy, size: usize, overlap: usize, text: &str) -> Vec<String> {
        Chunking::new(ChunkingConfig {
            chunk_size: size,
            chunk_overlap: overlap,
            strategy,
        })
        .chunk(text)
    }

    #[test]
    fn fixed_chunks_overlap_and_cut_between_characters() {
        let fixed = |size, overlap, text| chunks(ChunkingStrategy::FixedSize, size, overlap, text);
        assert_eq!(fixed(4, 1, "abcdefg"), ["abcd", "defg"]);
        assert_eq!(fixed(2, 0, "日本語🎉"), ["日本", "語🎉"]);
        assert!(fixed(4, 1, "").is_empty());
        // These two used to loop until memory ran out.
        assert_eq!(fixed(4, 4, "abcdefg"), ["abcd", "cdef", "efg"]);
        assert_eq!(fixed(0, 9, "abc"), ["abc"]);
    }

    #[test]
    fn sentences_keep_punctuation_numbers_and_the_size_limit() {
        let split = |size, text| chunks(ChunkingStrategy::Sentence, size, 0, text);
        assert_eq!(split(99, "Pi is 3.14. Is it? Yes!"), ["Pi is 3.14.", "Is it?", "Yes!"]);
        assert_eq!(split(99, "一。二。"), ["一。", "二。"]);
        assert_eq!(split(5, "no stop at all"), ["no st", "op at", " all"]);
    }

    #[test]
    fn paragraphs_split_at_any_blank_line() {
        let split = |text| chunks(ChunkingStrategy::Paragraph, 99, 0, text);
        assert_eq!(split("a\r\nb\r\n\r\nc\n \t\n\n\nd"), ["a\r\nb", "c", "d"]);
    }

    #[test]
    fn chunking_that_cannot_progress_fails_at_build() {
        for (chunk_size, chunk_overlap) in [(0, 0), (10, 10), (10, 20)] {
            let config = ChunkingConfig {
                chunk_size,
                chunk_overlap,
                ..Default::default()
            };
            let error = Knowledge::new().chunking(config).build().unwrap_err();
            assert!(matches!(error, Error::Config(_)), "{error}");
        }
    }

    #[tokio::test]
    async fn vector_store_replaces_by_id_and_rejects_other_dimensions() {
        let mut store = InMemoryVectorStore::new();
        for (id, text) in [("1", "one"), ("2", "two"), ("3", "three"), ("1", "ONE")] {
            store.add(VectorRecord::new(id, text, vec![1.0, 0.0])).await.unwrap();
        }
        assert_eq!(store.len(), 3);
        assert_eq!(store.get("1").await.unwrap().unwrap().text, "ONE");

        assert!(store.delete("2").await.unwrap());
        assert!(!store.delete("2").await.unwrap());
        assert_eq!(store.get("3").await.unwrap().unwrap().text, "three");

        assert!(store.add(VectorRecord::new("4", "", vec![1.0])).await.is_err());
        assert!(store.search(&[1.0], 5).await.is_err());
        assert!(store.search(&[1.0, 0.0], 0).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn the_score_of_a_replaced_vector_is_that_of_the_new_one() {
        let mut store = InMemoryVectorStore::new();
        for vector in [vec![100.0, 0.0], vec![3.0, 4.0]] {
            store.add(VectorRecord::new("a", "text", vector.clone())).await.unwrap();
            let found = store.search(&[0.0, 2.0], 1).await.unwrap();
            assert_eq!(found[0].score, cosine_similarity(&[0.0, 2.0], &vector));
        }
    }

    #[test]
    fn keyword_search_ranks_before_it_limits() {
        let mut knowledge = Knowledge::new().build().unwrap();
        knowledge.add("Shipping takes a week", None).unwrap();
        knowledge.add("Refunds take five days", None).unwrap();

        let result = knowledge.search("when do refunds take effect", 1).unwrap();
        assert_eq!(result.results[0].score, 0.4); // "refunds" and "take", of five words
        assert_eq!(result.total_count, Some(1));

        let result = knowledge.search("week refunds take", 1).unwrap();
        assert!(result.results[0].text.starts_with("Refunds"));
        assert_eq!(result.total_count, Some(2));

        assert!(knowledge.search("  ", 5).unwrap().is_empty());
        assert!(knowledge.search("refunds", 0).unwrap().is_empty());
    }

    #[test]
    fn documents_are_replaced_and_updated_by_id() {
        let mut knowledge = Knowledge::new().build().unwrap();
        let doc = |text: &str| Document {
            id: "d".into(),
            ..Document::new(text)
        };
        knowledge.add_document(doc("first")).unwrap();
        let replaced = knowledge.add_document(doc("second")).unwrap();
        assert!(replaced.message.contains("replaced"));
        assert_eq!(knowledge.len(), 1);

        knowledge.update("d", "third").unwrap();
        assert_eq!(knowledge.get("d").unwrap().content, "third");
        assert!(knowledge.get("d").unwrap().updated_at.is_some());
        assert!(knowledge.update("other", "text").is_err());
        assert!(knowledge.update("d", " ").is_err());
        assert!(knowledge.add("\n", None).is_err());
    }

    #[test]
    fn files_are_added_with_their_origin() {
        let dir = crate::fsutil::TempDir::new();
        let mut knowledge = Knowledge::new().build().unwrap();
        let path = dir.write("notes.md", "\u{feff}Refund policy");
        let id = knowledge.add_file(&path).unwrap().id;
        let doc = knowledge.get(&id).unwrap();
        assert_eq!(doc.content, "Refund policy");
        assert_eq!(doc.filename.as_deref(), Some("notes.md"));
        assert_eq!(doc.source, Some(path.display().to_string()));

        for bad in [dir.0.join("missing"), dir.write("bin", [0xff, 0]), dir.write("empty", "")] {
            let error = knowledge.add_file(&bad).unwrap_err().to_string();
            assert!(error.contains(&bad.display().to_string()), "{error}");
        }
        assert_eq!(knowledge.len(), 1);
    }

    #[tokio::test]
    async fn only_documents_in_scope_are_found() {
        let config = KnowledgeConfig::new().user_id("ann");
        let mut knowledge = Knowledge::new().config(config).build().unwrap();
        knowledge.add("shared word: ann's", None).unwrap();
        let other = Document::new("shared word: bob's").metadata("user_id", "bob");
        knowledge.add_document(other).unwrap();

        let found = knowledge.search("shared", 10).unwrap().results;
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].metadata["user_id"], "ann");
        assert_eq!(knowledge.retrieve("shared", 10).await.unwrap().items.len(), 1);
    }

    /// Maps a text to counts of a few topic words, so that "money" is near
    /// "refund" although they share no letters. Fails while `down` is set.
    #[derive(Default)]
    struct TopicEmbedder {
        down: std::sync::atomic::AtomicBool,
    }

    #[async_trait]
    impl EmbeddingProvider for TopicEmbedder {
        async fn embed_texts(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
            if self.down.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(Error::Embedding("down".into()));
            }
            let topics = [["refund", "money"], ["ship", "parcel"], ["cat", "pet"]];
            let count = |text: &str, topic: &[&str; 2]| {
                topic.iter().map(|w| text.matches(w).count()).sum::<usize>() as f32
            };
            Ok(texts
                .iter()
                .map(|text| topics.iter().map(|t| count(text, t)).collect())
                .collect())
        }
    }

    fn semantic(strategy: RetrievalStrategy) -> (Knowledge, Arc<TopicEmbedder>) {
        let embedder = Arc::new(TopicEmbedder::default());
        let knowledge = Knowledge::new()
            .retrieval_strategy(strategy)
            .embedding_provider(embedder.clone())
            .build()
            .unwrap();
        (knowledge, embedder)
    }

    #[tokio::test]
    async fn retrieval_by_meaning_works_end_to_end() {
        let (mut knowledge, _) = semantic(RetrievalStrategy::Similarity);
        let doc = Document::new("a refund takes five days").source("policy.md");
        let id = knowledge.add_document(doc).unwrap().id;
        knowledge.add("we ship on Mondays", None).unwrap();

        let error = knowledge.retrieve("money", 1).await.unwrap_err();
        assert!(error.to_string().contains("Knowledge::index"), "{error}");
        assert_eq!(knowledge.index().await.unwrap(), 2);
        assert_eq!(knowledge.index().await.unwrap(), 0);

        let result = knowledge.retrieve("is my money back", 1).await.unwrap();
        assert_eq!(result.strategy, RetrievalStrategy::Similarity);
        assert_eq!(result.items.len(), 1);
        let best = &result.items[0];
        assert_eq!(best.text, "a refund takes five days");
        assert_eq!(best.source.as_deref(), Some("policy.md"));
        assert_eq!(best.metadata["document_id"], id);
        assert!(best.score > 0.99);
        assert!(knowledge.retrieve("money", 0).await.unwrap().items.is_empty());
    }

    #[tokio::test]
    async fn deleted_and_updated_documents_leave_the_vector_results() {
        let (mut knowledge, _) = semantic(RetrievalStrategy::Similarity);
        let refund = knowledge.add("refund refund", None).unwrap().id;
        let ship = knowledge.add("refund and ship", None).unwrap().id;
        knowledge.index().await.unwrap();

        // Not indexed again: the deleted record is skipped, not returned, and
        // does not use up the limit.
        assert!(knowledge.delete(&refund));
        let items = knowledge.retrieve("money", 1).await.unwrap().items;
        assert_eq!(items[0].metadata["document_id"], ship);

        knowledge.update(&ship, "cat").unwrap();
        knowledge.index().await.unwrap();
        let items = knowledge.retrieve("pet", 5).await.unwrap().items;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].text, "cat");

        knowledge.clear();
        assert!(knowledge.retrieve("pet", 5).await.unwrap().items.is_empty());
    }

    #[tokio::test]
    async fn a_failed_index_can_be_resumed() {
        let (mut knowledge, embedder) = semantic(RetrievalStrategy::Similarity);
        knowledge.add("refund", None).unwrap();
        embedder.down.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(knowledge.index().await.is_err());
        assert!(knowledge.retrieve("money", 5).await.is_err());
        embedder.down.store(false, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(knowledge.index().await.unwrap(), 1);
        assert_eq!(knowledge.retrieve("money", 5).await.unwrap().items.len(), 1);
    }

    #[tokio::test]
    async fn hybrid_prefers_chunks_that_match_both_ways() {
        let (mut knowledge, _) = semantic(RetrievalStrategy::Hybrid);
        knowledge.add("money", None).unwrap();
        knowledge.add("refund code R42", None).unwrap();
        knowledge.add("code R42 for a parcel", None).unwrap();
        knowledge.index().await.unwrap();

        let result = knowledge.retrieve("refund code R42", 2).await.unwrap();
        assert_eq!(result.strategy, RetrievalStrategy::Hybrid);
        assert_eq!(result.items.len(), 2);
        assert_eq!(result.items[0].text, "refund code R42");
        assert_eq!(result.items[0].score, 1.0);
        assert_eq!(result.items[1].text, "money");
    }

    #[tokio::test]
    async fn keyword_is_the_reported_fallback_without_a_provider() {
        let mut knowledge = Knowledge::new().build().unwrap();
        let id = knowledge.add("a refund takes five days", None).unwrap().id;
        let result = knowledge.retrieve("refund", 5).await.unwrap();
        assert_eq!(result.strategy, RetrievalStrategy::Keyword);
        assert_eq!(result.items[0].metadata["document_id"], id);
        assert!(knowledge.retrieve(" ", 5).await.unwrap().items.is_empty());
        assert!(knowledge.index().await.is_err());

        let store = Box::new(InMemoryVectorStore::new());
        assert!(Knowledge::new().vector_store(store).build().is_err());

        knowledge.config.retrieval_strategy = RetrievalStrategy::MultiQuery;
        let error = knowledge.retrieve("refund", 5).await.unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
    }

    #[tokio::test]
    async fn simple_reranker_promotes_lexical_matches_over_higher_base_scores() {
        let reranker = SimpleReranker::new();
        let items = vec![
            SearchResultItem::new("high-unrelated", "oranges apples bananas", 0.92),
            SearchResultItem::new("partial-match", "rust borrow memory overview", 0.50),
            SearchResultItem::new("exact-match", "rust borrow checker prevents data races", 0.45),
        ];

        let result = reranker.rerank("rust borrow checker", items, 2).await.unwrap();
        assert_eq!(result.items.len(), 2);
        assert_eq!(result.items[0].id, "exact-match");
        assert_eq!(result.items[1].id, "partial-match");

        // Edge cases: limit == 0 and NaN score do not panic.
        let empty = reranker
            .rerank(
                "rust",
                vec![SearchResultItem::new("nan", "rust", f32::NAN)],
                0,
            )
            .await
            .unwrap();
        assert!(empty.items.is_empty());

        let with_nan = reranker
            .rerank(
                "rust",
                vec![
                    SearchResultItem::new("nan", "rust", f32::NAN),
                    SearchResultItem::new("ok", "rust", 0.2),
                ],
                2,
            )
            .await
            .unwrap();
        assert_eq!(with_nan.items[0].id, "ok");
    }

    #[tokio::test]
    async fn simple_reranker_exact_phrase_outranks_scrambled_terms() {
        let reranker = SimpleReranker::new();
        let items = vec![
            SearchResultItem::new("scrambled", "checker borrow rust guide", 0.70),
            SearchResultItem::new("exact", "rust borrow checker guide", 0.70),
        ];

        let result = reranker.rerank("rust borrow checker", items, 2).await.unwrap();
        assert_eq!(result.items.len(), 2);
        assert_eq!(result.items[0].id, "exact");
        assert_eq!(result.items[1].id, "scrambled");
        assert!(result.items[0].score > result.items[1].score);
    }

    #[tokio::test]
    async fn simple_reranker_ignores_substring_non_token_matches() {
        let reranker = SimpleReranker::new();
        let items = vec![
            SearchResultItem::new("substring", "crust baking", 0.80),
            SearchResultItem::new("unrelated", "gardening tips", 0.90),
        ];

        let result = reranker.rerank("rust", items, 2).await.unwrap();
        assert_eq!(result.items.len(), 2);
        assert_eq!(result.items[0].id, "unrelated");
        assert_eq!(result.items[1].id, "substring");
        assert!((result.items[0].score - 0.90).abs() < f32::EPSILON);
        assert!((result.items[1].score - 0.80).abs() < f32::EPSILON);
    }

    #[tokio::test]
    async fn knowledge_retrieve_with_reranking_promotes_lexical_overlap() {
        let embedder = Arc::new(TopicEmbedder::default());
        let config = KnowledgeConfig::new()
            .retrieval_strategy(RetrievalStrategy::Similarity)
            .enable_reranking(true);
        let mut knowledge = Knowledge::new()
            .config(config)
            .embedding_provider(embedder)
            .build()
            .unwrap();

        // All three map to the same "refund/money" topic vector (identical similarity 1.0),
        // so without reranking the first inserted document wins at limit = 1.
        knowledge.add("money transfer overview", None).unwrap();
        knowledge.add("money ledger guide", None).unwrap();
        knowledge.add("refund policy takes five business days", None).unwrap();
        knowledge.index().await.unwrap();

        let result = knowledge.retrieve("refund policy", 1).await.unwrap();
        assert_eq!(result.items.len(), 1);
        assert_eq!(result.items[0].text, "refund policy takes five business days");
        assert!(knowledge.retrieve("refund policy", 0).await.unwrap().items.is_empty());
    }

    #[test]
    fn semantic_chunking_groups_cohesive_sentences_and_splits_topic_shifts() {
        let text = "Rust enforces memory safety without garbage collection. \
                    The borrow checker verifies memory safety rules at compile time. \
                    Fresh basil pairs wonderfully with homemade tomato pasta. \
                    Boil salted water before cooking tomato pasta noodles.";
        let grouped = chunks(ChunkingStrategy::Semantic, 300, 0, text);
        assert_eq!(grouped.len(), 2, "{grouped:?}");
        assert!(grouped[0].contains("Rust enforces"));
        assert!(grouped[0].contains("borrow checker"));
        assert!(grouped[1].contains("Fresh basil"));
        assert!(grouped[1].contains("salted water"));

        // Oversized single sentence is split within chunk_size using windows().
        let oversized = chunks(ChunkingStrategy::Semantic, 10, 2, "0123456789abcdefghij");
        assert!(oversized.len() > 1, "{oversized:?}");
        assert!(oversized.iter().all(|c| c.chars().count() <= 10), "{oversized:?}");
        assert!(chunks(ChunkingStrategy::Semantic, 100, 0, "   ").is_empty());
    }
}
