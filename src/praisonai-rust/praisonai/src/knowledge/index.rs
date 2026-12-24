//! Keeps a vector store in step with the documents of a `Knowledge`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{Chunking, Document, SearchResultItem, VectorRecord, VectorStoreProtocol};
use crate::embedding::EmbeddingProvider;
use crate::error::{Error, Result};

/// Items that can be added, found and removed by ID in constant time. They stay
/// in insertion order, except that the last one takes the place of a removed one.
#[derive(Debug)]
pub(super) struct Keyed<T> {
    items: Vec<T>,
    /// The ID of each item, by position.
    ids: Vec<String>,
    positions: HashMap<String, usize>,
}

impl<T> Default for Keyed<T> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            ids: Vec::new(),
            positions: HashMap::new(),
        }
    }
}

impl<T> Keyed<T> {
    /// Add an item, or replace the one that has this ID and return it.
    pub(super) fn insert(&mut self, id: String, item: T) -> Option<T> {
        if let Some(existing) = self.get_mut(&id) {
            return Some(std::mem::replace(existing, item));
        }
        self.positions.insert(id.clone(), self.items.len());
        self.ids.push(id);
        self.items.push(item);
        None
    }

    pub(super) fn get(&self, id: &str) -> Option<&T> {
        self.items.get(*self.positions.get(id)?)
    }

    pub(super) fn get_mut(&mut self, id: &str) -> Option<&mut T> {
        self.items.get_mut(*self.positions.get(id)?)
    }

    pub(super) fn remove(&mut self, id: &str) -> Option<T> {
        let removed = self.positions.remove(id)?;
        self.ids.swap_remove(removed);
        if let Some(moved) = self.ids.get(removed) {
            self.positions.insert(moved.clone(), removed);
        }
        Some(self.items.swap_remove(removed))
    }

    pub(super) fn clear(&mut self) {
        self.items.clear();
        self.ids.clear();
        self.positions.clear();
    }

    pub(super) fn items(&self) -> &[T] {
        &self.items
    }

    pub(super) fn into_items(self) -> Vec<T> {
        self.items
    }
}

/// Metadata key with the ID of the document that a chunk was cut from.
const DOCUMENT_ID: &str = "document_id";
/// Metadata key with the position of a chunk in its document.
const CHUNK_INDEX: &str = "chunk_index";

/// How many documents are embedded and stored before moving on, so that a
/// failure in a large import does not lose everything done before it.
const DOCUMENTS_PER_STEP: usize = 64;

fn record_id(document_id: &str, chunk: usize) -> String {
    format!("{document_id}#{chunk}")
}

/// A chunk of a document, as a search result.
pub(super) fn chunk_result(doc: &Document, chunk: usize, text: String, score: f32) -> SearchResultItem {
    let mut item = doc.to_result(score);
    item.id = record_id(&doc.id, chunk);
    item.text = text;
    item.metadata.insert(DOCUMENT_ID.into(), doc.id.clone());
    item.metadata.insert(CHUNK_INDEX.into(), chunk.to_string());
    item
}

pub(super) struct VectorIndex {
    embedder: Arc<dyn EmbeddingProvider>,
    store: Box<dyn VectorStoreProtocol>,
    /// Number of chunks stored for each document.
    stored: HashMap<String, usize>,
    /// Documents that are not stored yet.
    pending: HashSet<String>,
    /// Records of deleted or replaced documents, still in the store.
    stale: HashSet<String>,
}

impl std::fmt::Debug for VectorIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorIndex")
            .field("records", &self.store.len())
            .field("pending", &self.pending.len())
            .field("stale", &self.stale.len())
            .finish_non_exhaustive()
    }
}

impl VectorIndex {
    pub(super) fn new(
        embedder: Arc<dyn EmbeddingProvider>,
        store: Box<dyn VectorStoreProtocol>,
    ) -> Self {
        Self {
            embedder,
            store,
            stored: HashMap::new(),
            pending: HashSet::new(),
            stale: HashSet::new(),
        }
    }

    /// Note that a document was added or changed.
    pub(super) fn changed(&mut self, document_id: &str) {
        self.removed(document_id);
        self.pending.insert(document_id.to_string());
    }

    /// Note that a document is gone.
    pub(super) fn removed(&mut self, document_id: &str) {
        self.pending.remove(document_id);
        let chunks = self.stored.remove(document_id).unwrap_or(0);
        self.stale.extend((0..chunks).map(|n| record_id(document_id, n)));
    }

    /// Note that all documents are gone.
    pub(super) fn cleared(&mut self) {
        let documents: Vec<String> = self.stored.keys().cloned().collect();
        for id in documents {
            self.removed(&id);
        }
        self.pending.clear();
    }

    /// Bring the store up to date. After an error, calling it again resumes.
    pub(super) async fn update(
        &mut self,
        documents: &Keyed<Document>,
        chunking: &Chunking,
    ) -> Result<usize> {
        for id in Vec::from_iter(self.stale.iter().cloned()) {
            self.store.delete(&id).await?;
            self.stale.remove(&id);
        }

        let pending: Vec<&Document> = documents
            .items()
            .iter()
            .filter(|doc| self.pending.contains(&doc.id))
            .collect();
        for step in pending.chunks(DOCUMENTS_PER_STEP) {
            let chunks: Vec<Vec<String>> = step.iter().map(|d| chunking.chunk(&d.content)).collect();
            let texts: Vec<&str> = chunks.iter().flatten().map(String::as_str).collect();
            let mut vectors = self.embed(&texts).await?.into_iter();
            for (doc, chunks) in step.iter().zip(chunks) {
                for ((n, text), vector) in chunks.into_iter().enumerate().zip(vectors.by_ref()) {
                    let item = chunk_result(doc, n, text, 0.0);
                    self.store
                        .add(VectorRecord {
                            id: item.id,
                            text: item.text,
                            embedding: vector,
                            metadata: item.metadata,
                        })
                        .await?;
                    self.stored.insert(doc.id.clone(), n + 1);
                }
                self.pending.remove(&doc.id);
            }
        }
        Ok(pending.len())
    }

    /// The `limit` nearest chunks for which `keep` holds, best first.
    pub(super) async fn search(
        &self,
        documents: &Keyed<Document>,
        query: &str,
        limit: usize,
        keep: impl Fn(&SearchResultItem) -> bool,
    ) -> Result<Vec<SearchResultItem>> {
        if !self.pending.is_empty() {
            return Err(Error::config(format!(
                "{} documents are not indexed yet: call Knowledge::index first",
                self.pending.len()
            )));
        }
        if self.store.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let query_vector = self.embed(&[query]).await?.remove(0);

        // The store does not know which hits are dropped here, so ask for more
        // until there are enough or it has no more to give.
        let mut fetch = limit.saturating_add(self.stale.len());
        loop {
            let hits = self.store.search(&query_vector, fetch).await?;
            let exhausted = hits.len() < fetch;
            let mut kept: Vec<_> = hits
                .into_iter()
                .filter(|hit| !self.stale.contains(&hit.id))
                .map(|hit| with_document_details(documents, hit))
                .filter(&keep)
                .collect();
            if kept.len() >= limit || exhausted {
                kept.truncate(limit);
                return Ok(kept);
            }
            fetch = fetch.saturating_mul(4);
        }
    }

    async fn embed(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let vectors = self.embedder.embed_texts(texts).await?;
        if vectors.len() != texts.len() {
            return Err(Error::Embedding(format!(
                "provider returned {} vectors for {} texts",
                vectors.len(),
                texts.len()
            )));
        }
        Ok(vectors)
    }
}

/// Add what the store does not keep: source, filename and times. Records that
/// were in the store before belong to no document here and stay as they are.
fn with_document_details(documents: &Keyed<Document>, hit: SearchResultItem) -> SearchResultItem {
    let origin = hit.id.rsplit_once('#').and_then(|(id, chunk)| {
        let doc = documents.get(id)?;
        Some((doc, chunk.parse().ok()?))
    });
    match origin {
        Some((doc, chunk)) => chunk_result(doc, chunk, hit.text, hit.score),
        None => hit,
    }
}
