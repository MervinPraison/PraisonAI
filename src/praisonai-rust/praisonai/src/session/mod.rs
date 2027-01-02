//! Session persistence module for PraisonAI Rust SDK.
//!
//! Keeps conversations on disk, so that a later run can go on with them. Attach
//! a [`SessionStore`] via [`AgentBuilder::session_store`](crate::AgentBuilder::session_store)
//! for automatic restore and save on every turn, or manage history manually with
//! [`Session`] as below.
//!
//! # Usage
//!
//! ```rust,no_run
//! use praisonai::{Agent, Memory, Session};
//!
//! # async fn demo() -> praisonai::Result<()> {
//! // Starts empty if the session does not exist yet.
//! let mut session = Session::load("my-session-123")?;
//! let mut memory = Memory::default_memory();
//! session.restore_into(&mut memory).await?;
//!
//! let agent = Agent::new().with_memory(memory).build()?;
//! agent.chat("What did I say before?").await?;
//!
//! // Persist what this run added.
//! session.sync_history(&agent.history().await?)?;
//! # Ok(())
//! # }
//! ```
//!
//! Files are shared with the Python SDK (`~/.praisonai/sessions`), so fields
//! this module does not know are kept when a session is written back.

use crate::error::{Error, Result};
use crate::llm::{Message, Role, ToolCall};
use crate::memory::Memory;
use crate::sync;
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Default session directory
fn default_session_dir() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".praisonai")
        .join("sessions")
}

/// Default maximum messages per session
const DEFAULT_MAX_MESSAGES: usize = 100;

/// A single message in a session
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionMessage {
    /// Message role: "user", "assistant", "system", "tool"
    pub role: String,
    /// Message content
    #[serde(default, deserialize_with = "null_as_empty")]
    pub content: String,
    /// Unix timestamp
    pub timestamp: f64,
    /// Optional metadata
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
    /// Tools the assistant asked for in this message
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    /// The call a "tool" message answers
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// The model's reasoning behind this message. See
    /// [`Message::reasoning_content`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

/// Assistant messages that only call tools may be stored with `content: null`.
fn null_as_empty<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<String, D::Error> {
    Ok(Option::deserialize(deserializer)?.unwrap_or_default())
}

impl SessionMessage {
    /// Create a new session message
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();

        Self {
            role: role.into(),
            content: content.into(),
            timestamp: now,
            metadata: HashMap::new(),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    /// Create a user message
    pub fn user(content: impl Into<String>) -> Self {
        Self::new("user", content)
    }

    /// Create an assistant message
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new("assistant", content)
    }

    /// Create a system message
    pub fn system(content: impl Into<String>) -> Self {
        Self::new("system", content)
    }

    /// Add metadata
    pub fn with_metadata(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Convert to LLM Message
    pub fn to_message(&self) -> Message {
        self.into()
    }
}

impl From<&SessionMessage> for Message {
    fn from(stored: &SessionMessage) -> Self {
        Self {
            role: match stored.role.as_str() {
                "assistant" => Role::Assistant,
                "system" => Role::System,
                "tool" => Role::Tool,
                _ => Role::User,
            },
            content: stored.content.clone(),
            tool_call_id: stored.tool_call_id.clone(),
            // Providers reject an empty list.
            tool_calls: stored.tool_calls.clone().filter(|calls| !calls.is_empty()),
            reasoning_content: stored.reasoning_content.clone(),
            images: Vec::new(),
        }
    }
}

impl From<&Message> for SessionMessage {
    fn from(message: &Message) -> Self {
        Self {
            tool_calls: message.tool_calls.clone(),
            tool_call_id: message.tool_call_id.clone(),
            reasoning_content: message.reasoning_content.clone(),
            ..Self::new(message.role.to_string(), message.content.clone())
        }
    }
}

/// Complete session data structure
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionData {
    /// Session ID
    pub session_id: String,
    /// Messages in the session
    #[serde(default)]
    pub messages: Vec<SessionMessage>,
    /// Creation timestamp (ISO 8601)
    pub created_at: String,
    /// Last update timestamp (ISO 8601)
    pub updated_at: String,
    /// Agent name (optional)
    #[serde(default)]
    pub agent_name: Option<String>,
    /// User ID (optional)
    #[serde(default)]
    pub user_id: Option<String>,
    /// Additional metadata
    #[serde(default)]
    pub metadata: HashMap<String, serde_json::Value>,
    /// Fields written by other SDKs, kept so that saving does not drop them
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// Field of the Python SDK that refers to a position in the messages.
const LAST_COMPACTION: &str = "last_compaction";

/// Index where the last `max` messages start, moved so that it never lands
/// between an assistant's tool calls and their results or leaves an orphaned
/// leading assistant reply when a later turn exists.
fn tail_start(messages: &[SessionMessage], max: usize) -> usize {
    let len = messages.len();
    if len <= max {
        return 0;
    }
    if max == 0 {
        return len;
    }
    let start = len - max;
    let is_turn_start = |i: &usize| {
        !matches!(messages[*i].role.as_str(), "tool" | "assistant")
            && !messages[*i + 1..]
                .iter()
                .take_while(|m| m.role != "assistant")
                .any(|m| m.role == "tool")
    };
    let is_exchange_start = |i: &usize| messages[*i].role != "tool";
    // Prefer starting on a turn boundary (user/system) inside the window so
    // earlier assistant replies are not orphaned. Within a single turn longer
    // than `max`, fall back to the nearest tool-exchange boundary.
    (start..len)
        .find(is_turn_start)
        .or_else(|| (start..len).find(is_exchange_start))
        .or_else(|| (0..start).rev().find(is_exchange_start))
        .unwrap_or(start)
}

impl SessionData {
    /// Create new session data
    pub fn new(session_id: impl Into<String>) -> Self {
        let now = chrono::Utc::now().to_rfc3339();
        Self {
            session_id: session_id.into(),
            messages: Vec::new(),
            created_at: now.clone(),
            updated_at: now,
            agent_name: None,
            user_id: None,
            metadata: HashMap::new(),
            extra: serde_json::Map::new(),
        }
    }

    /// Get chat history in LLM-compatible format.
    ///
    /// `max_messages` keeps the newest ones without splitting a tool exchange.
    pub fn get_chat_history(&self, max_messages: Option<usize>) -> Vec<Message> {
        let start = max_messages.map_or(0, |max| tail_start(&self.messages, max));
        self.messages[start..].iter().map(Message::from).collect()
    }

    /// Add a message
    pub fn add_message(&mut self, message: SessionMessage) {
        self.messages.push(message);
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }

    /// Drop all but the newest `max` messages.
    fn keep_newest(&mut self, max: usize) {
        let dropped = tail_start(&self.messages, max);
        self.messages.drain(..dropped);
        // The Python SDK stores the index up to which it has summarized.
        let index = self
            .extra
            .get_mut(LAST_COMPACTION)
            .and_then(|checkpoint| checkpoint.get_mut("message_index"));
        if let Some(index) = index {
            if let Some(old) = index.as_u64() {
                *index = old.saturating_sub(dropped as u64).into();
            }
        }
    }

    /// Clear all messages
    pub fn clear(&mut self) {
        self.messages.clear();
        self.extra.remove(LAST_COMPACTION);
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }
}

/// Session store trait for different storage backends
pub trait SessionStore: Send + Sync {
    /// Load session data
    fn load(&self, session_id: &str) -> Result<SessionData>;

    /// Save session data
    fn save(&self, session: &SessionData) -> Result<()>;

    /// Check if session exists
    fn exists(&self, session_id: &str) -> bool;

    /// Delete a session
    fn delete(&self, session_id: &str) -> Result<()>;

    /// List all sessions
    fn list(&self, limit: usize) -> Result<Vec<SessionInfo>>;

    /// Apply `change` to the stored session, or to a new one, and return the
    /// result.
    ///
    /// The default loads, changes and saves. Stores with concurrent writers
    /// should override it to do so under one lock, so that no update is lost.
    fn update(
        &self,
        session_id: &str,
        change: &mut dyn FnMut(&mut SessionData),
    ) -> Result<SessionData> {
        let mut session = if self.exists(session_id) {
            self.load(session_id)?
        } else {
            SessionData::new(session_id)
        };
        change(&mut session);
        self.save(&session)?;
        Ok(session)
    }
}

/// Brief session info for listing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionInfo {
    pub session_id: String,
    pub agent_name: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub message_count: usize,
}

impl From<&SessionData> for SessionInfo {
    fn from(data: &SessionData) -> Self {
        Self {
            session_id: data.session_id.clone(),
            agent_name: data.agent_name.clone(),
            created_at: data.created_at.clone(),
            updated_at: data.updated_at.clone(),
            message_count: data.messages.len(),
        }
    }
}

/// Newest first, at most `limit`.
fn newest_first(mut sessions: Vec<SessionInfo>, limit: usize) -> Vec<SessionInfo> {
    sessions.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    sessions.truncate(limit);
    sessions
}

/// Write `bytes` to `path` so that a reader, or a crash, sees either the old
/// file or the whole new one. The file is readable by its owner only.
pub(crate) fn write_private_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let dir = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let mut dir_builder = fs::DirBuilder::new();
    dir_builder.recursive(true);
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
        dir_builder.mode(0o700);
        options.mode(0o600);
    }
    dir_builder.create(dir)?;

    let temp = dir.join(format!(".{}.tmp", uuid::Uuid::new_v4()));
    let written = options
        .open(&temp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&temp, path));
    if written.is_err() {
        // Best effort: the write error is the one worth reporting.
        let _ = fs::remove_file(&temp);
    }
    written
}

/// The id with every character that is unsafe in a file name replaced. Many
/// ids can share one, so it is only used as a whole for ids it leaves as is.
fn readable_stem(session_id: &str) -> String {
    session_id
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// Device names that Windows does not allow as a file name. Ordinary names on
/// other systems, where the Python SDK uses them as they are.
fn is_reserved_name(stem: &str) -> bool {
    let upper = stem.to_ascii_uppercase();
    cfg!(windows) && is_device_name(&upper)
}

fn is_device_name(upper: &str) -> bool {
    matches!(upper, "CON" | "PRN" | "AUX" | "NUL")
        || ["COM", "LPT"].iter().any(|prefix| {
            upper
                .strip_prefix(prefix)
                .is_some_and(|n| n.len() == 1 && n.as_bytes()[0].is_ascii_digit())
        })
}

/// File systems allow names of 255 bytes, `.json` included.
const MAX_STEM_BYTES: usize = 255 - 5;
/// What is left of that beside `~` and 16 digits.
const MAX_PREFIX_BYTES: usize = MAX_STEM_BYTES - 1 - 16;

/// A file name that belongs to this id alone: the id itself when it is safe,
/// otherwise a readable prefix plus a digest. Same scheme as the Python SDK.
fn file_stem(session_id: &str) -> String {
    let readable = readable_stem(session_id);
    if readable == session_id && !is_reserved_name(&readable) && readable.len() <= MAX_STEM_BYTES {
        return readable;
    }
    let digest = format!("{:x}", Sha256::digest(session_id.as_bytes()));
    // 64 characters can be too many bytes for a file name.
    let mut prefix = String::new();
    for c in readable.chars().take(64) {
        if prefix.len() + c.len_utf8() > MAX_PREFIX_BYTES {
            break;
        }
        prefix.push(c);
    }
    format!("{prefix}~{}", &digest[..16])
}

/// Serialises read-modify-write cycles between all stores in this process.
/// Ids that can touch the same file, including on file systems that ignore
/// case, share a lock.
fn lock_session(session_id: &str) -> MutexGuard<'static, ()> {
    static LOCKS: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    readable_stem(session_id).to_lowercase().hash(&mut hasher);
    let index = (hasher.finish() % LOCKS.len() as u64) as usize;
    // The lock guards files, which are replaced atomically, so a panic in
    // another thread leaves nothing half done.
    LOCKS[index].lock().unwrap_or_else(PoisonError::into_inner)
}

/// File-based session store (default).
///
/// One JSON file per session, replaced atomically. A file that cannot be read
/// is reported and never overwritten; [`delete`](SessionStore::delete) it to
/// start again. Updates from several threads are serialised. Other processes
/// see whole files, but two processes changing one session at the same moment
/// can still lose an update, or bring back one that the other just deleted.
pub struct FileSessionStore {
    session_dir: PathBuf,
    max_messages: usize,
}

impl FileSessionStore {
    /// Create a new file session store
    pub fn new() -> Self {
        Self::with_dir(default_session_dir())
    }

    /// Create with custom directory. It is created on the first save.
    pub fn with_dir(dir: impl Into<PathBuf>) -> Self {
        Self {
            session_dir: dir.into(),
            max_messages: DEFAULT_MAX_MESSAGES,
        }
    }

    /// Set max messages. Older ones are dropped when the session is saved.
    pub fn max_messages(mut self, max: usize) -> Self {
        self.max_messages = max;
        self
    }

    fn path(&self, stem: &str) -> PathBuf {
        self.session_dir.join(format!("{stem}.json"))
    }

    /// Read one file; `None` if there is none.
    fn read(path: &Path) -> Result<Option<SessionData>> {
        let content = match fs::read_to_string(path) {
            Ok(content) => content,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(Error::from(e)
                    .with_context(format!("cannot read session file {}", path.display())))
            }
        };
        serde_json::from_str(&content).map(Some).map_err(|e| {
            Error::from(e).with_context(format!("session file {} is damaged", path.display()))
        })
    }

    /// Where this session is stored, and its data.
    fn find(&self, session_id: &str) -> Result<Option<(PathBuf, SessionData)>> {
        if session_id.is_empty() {
            return Err(Error::config("session id must not be empty"));
        }
        let path = self.path(&file_stem(session_id));
        if let Some(mut data) = Self::read(&path)? {
            if data.session_id.is_empty() {
                data.session_id = session_id.to_string();
            }
            if data.session_id == session_id {
                return Ok(Some((path, data)));
            }
        }
        // Older versions named the file by the replaced id alone. It may be
        // another session's, so it counts only if it says it is this one.
        let old_stem = readable_stem(session_id);
        let old_path = self.path(&old_stem);
        // On Windows `com1.json` is the serial port, and reading it can block.
        if old_path != path && !is_reserved_name(&old_stem) {
            match Self::read(&old_path) {
                Ok(Some(data)) if data.session_id == session_id => {
                    return Ok(Some((old_path, data)))
                }
                Ok(_) => {}
                Err(e) => tracing::warn!("ignoring old session file: {e}"),
            }
        }
        Ok(None)
    }

    /// Move another session's file out of the way, to that session's own name.
    fn make_room(&self, session_id: &str, path: &Path) -> Result<()> {
        let Some(other) = Self::read(path)? else {
            return Ok(());
        };
        let destination = self.path(&file_stem(&other.session_id));
        if destination.exists() {
            return Err(Error::config(format!(
                "session '{session_id}' cannot be saved: {} belongs to session '{}'",
                path.display(),
                other.session_id
            )));
        }
        Ok(fs::rename(path, destination)?)
    }
}

impl Default for FileSessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionStore for FileSessionStore {
    fn load(&self, session_id: &str) -> Result<SessionData> {
        Ok(self
            .find(session_id)?
            .map_or_else(|| SessionData::new(session_id), |(_, data)| data))
    }

    fn save(&self, session: &SessionData) -> Result<()> {
        self.update(&session.session_id, &mut |stored| {
            stored.clone_from(session)
        })
        .map(drop)
    }

    fn exists(&self, session_id: &str) -> bool {
        // A file that cannot be read is still there.
        !session_id.is_empty() && !matches!(self.find(session_id), Ok(None))
    }

    fn delete(&self, session_id: &str) -> Result<()> {
        if session_id.is_empty() {
            return Err(Error::config("session id must not be empty"));
        }
        let _guard = lock_session(session_id);
        let remove = |path: &Path| {
            fs::remove_file(path).map_err(|e| {
                Error::from(e)
                    .with_context(format!("cannot delete session file {}", path.display()))
            })
        };
        // Deleting is how to get rid of a damaged file.
        if self.find(session_id).is_err() {
            remove(&self.path(&file_stem(session_id)))?;
        }
        // A copy under the old name may be left, and would be read next.
        while let Some((path, _)) = self.find(session_id)? {
            remove(&path)?;
        }
        Ok(())
    }

    fn list(&self, limit: usize) -> Result<Vec<SessionInfo>> {
        let entries = match fs::read_dir(&self.session_dir) {
            Ok(entries) => entries,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(Error::from(e).with_context("cannot read session directory")),
        };
        let mut sessions = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "json") {
                match Self::read(&path) {
                    Ok(Some(data)) => sessions.push(SessionInfo::from(&data)),
                    Ok(None) => {}
                    Err(e) => tracing::warn!("session not listed: {e}"),
                }
            }
        }
        Ok(newest_first(sessions, limit))
    }

    fn update(
        &self,
        session_id: &str,
        change: &mut dyn FnMut(&mut SessionData),
    ) -> Result<SessionData> {
        let _guard = lock_session(session_id);
        let path = self.path(&file_stem(session_id));
        let (found_at, mut session) = match self.find(session_id)? {
            Some((found_at, data)) => (Some(found_at), data),
            None => (None, SessionData::new(session_id)),
        };

        change(&mut session);
        session.session_id = session_id.to_string();
        session.keep_newest(self.max_messages);

        let json = serde_json::to_vec_pretty(&session)?;
        if found_at.as_ref() != Some(&path) {
            self.make_room(session_id, &path)?;
        }
        write_private_atomic(&path, &json).map_err(|e| {
            Error::from(e).with_context(format!("cannot write session file {}", path.display()))
        })?;
        if let Some(old_path) = found_at.filter(|found| *found != path) {
            // Now stored under its own name. A leftover copy is never read
            // again, so failing to remove it is not an error. Another process can
            // have moved it and given its name to the session it belongs to.
            let ours = matches!(Self::read(&old_path), Ok(Some(d)) if d.session_id == session_id);
            if !ours {
                tracing::warn!("{} is no longer this session's", old_path.display());
            } else if let Err(e) = fs::remove_file(&old_path) {
                tracing::warn!("old session file {} remains: {e}", old_path.display());
            }
        }
        Ok(session)
    }
}

/// In-memory session store (for testing)
pub struct InMemorySessionStore {
    sessions: Arc<RwLock<HashMap<String, SessionData>>>,
}

impl InMemorySessionStore {
    pub fn new() -> Self {
        Self {
            sessions: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, HashMap<String, SessionData>> {
        sync::read(&self.sessions)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, HashMap<String, SessionData>> {
        sync::write(&self.sessions)
    }
}

impl Default for InMemorySessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionStore for InMemorySessionStore {
    fn load(&self, session_id: &str) -> Result<SessionData> {
        Ok(self
            .read()
            .get(session_id)
            .cloned()
            .unwrap_or_else(|| SessionData::new(session_id)))
    }

    fn save(&self, session: &SessionData) -> Result<()> {
        self.write()
            .insert(session.session_id.clone(), session.clone());
        Ok(())
    }

    fn exists(&self, session_id: &str) -> bool {
        self.read().contains_key(session_id)
    }

    fn delete(&self, session_id: &str) -> Result<()> {
        self.write().remove(session_id);
        Ok(())
    }

    fn list(&self, limit: usize) -> Result<Vec<SessionInfo>> {
        let infos = self.read().values().map(SessionInfo::from).collect();
        Ok(newest_first(infos, limit))
    }

    fn update(
        &self,
        session_id: &str,
        change: &mut dyn FnMut(&mut SessionData),
    ) -> Result<SessionData> {
        let mut sessions = self.write();
        let session = sessions
            .entry(session_id.to_string())
            .or_insert_with(|| SessionData::new(session_id));
        change(session);
        Ok(session.clone())
    }
}

/// Session manager - main API for session persistence.
///
/// Every change is applied to the stored session, so several handles to one
/// session can add messages without overwriting each other. When a change
/// fails, this handle keeps its previous state.
pub struct Session {
    session_id: String,
    data: SessionData,
    store: Arc<dyn SessionStore>,
    /// The agent history as of the last restore or sync, as JSON.
    synced: Vec<String>,
}

impl Session {
    /// Create a new session with default file store.
    ///
    /// Continues the stored session if there is one. If it cannot be read,
    /// this handle starts empty and every change returns the error, so the
    /// stored file is not lost. Use [`Session::load`] to get the error here.
    pub fn new(session_id: impl Into<String>) -> Self {
        Self::with_store(session_id, Arc::new(FileSessionStore::new()))
    }

    /// Create with custom store. Handles errors like [`Session::new`].
    pub fn with_store(session_id: impl Into<String>, store: Arc<dyn SessionStore>) -> Self {
        let session_id = session_id.into();
        let data = store.load(&session_id).unwrap_or_else(|e| {
            if store.exists(&session_id) {
                tracing::warn!("session '{session_id}' cannot be read and will not be saved: {e}");
            }
            SessionData::new(&session_id)
        });
        Self::from_parts(session_id, data, store)
    }

    /// Load a session from the default file store. It is empty if it was never
    /// saved, and an error if it is stored but cannot be read.
    pub fn load(session_id: impl Into<String>) -> Result<Self> {
        Self::load_from(session_id, Arc::new(FileSessionStore::new()))
    }

    /// [`Session::load`] with a custom store
    pub fn load_from(session_id: impl Into<String>, store: Arc<dyn SessionStore>) -> Result<Self> {
        let session_id = session_id.into();
        let data = store.load(&session_id)?;
        Ok(Self::from_parts(session_id, data, store))
    }

    fn from_parts(session_id: String, data: SessionData, store: Arc<dyn SessionStore>) -> Self {
        Self {
            session_id,
            data,
            store,
            synced: Vec::new(),
        }
    }

    fn update(&mut self, mut change: impl FnMut(&mut SessionData)) -> Result<()> {
        self.data = self.store.update(&self.session_id, &mut change)?;
        Ok(())
    }

    fn append(&mut self, messages: Vec<SessionMessage>) -> Result<()> {
        self.update(|data| messages.iter().cloned().for_each(|m| data.add_message(m)))
    }

    /// Replace the memory's conversation with this session's.
    ///
    /// Tool exchanges that were cut off before all results arrived are left
    /// out, because providers reject them.
    pub async fn restore_into(&mut self, memory: &mut Memory) -> Result<()> {
        if !memory.config().use_short_term {
            return Err(Error::memory(
                "cannot restore a session: short-term memory is disabled",
            ));
        }
        let max = memory.config().max_messages;
        let history = crate::context::complete_tool_turns(self.get_history(Some(max)));
        memory.clear().await?;
        for message in history {
            memory.store(message).await?;
        }
        self.synced = history_keys(&memory.history().await?);
        Ok(())
    }

    /// Save what `history` (usually `agent.history()`) gained since the last
    /// [`restore_into`](Self::restore_into) or `sync_history`. Messages the
    /// memory has since dropped stay in the session.
    ///
    /// Messages have no identity, so this compares their text. If the memory is
    /// so small that a repeated turn leaves it looking exactly as before, that
    /// turn is not noticed: keep room for more than one turn
    /// ([`MemoryConfig::max_messages`](crate::MemoryConfig::max_messages)).
    pub fn sync_history(&mut self, history: &[Message]) -> Result<()> {
        let keys = history_keys(history);
        let new = new_since(&self.synced, &keys, history);
        if !new.is_empty() {
            self.append(new.into_iter().map(SessionMessage::from).collect())?;
        }
        self.synced = keys;
        Ok(())
    }

    /// Get session ID
    pub fn id(&self) -> &str {
        &self.session_id
    }

    /// Add a user message
    pub fn add_user_message(&mut self, content: impl Into<String>) -> Result<()> {
        self.append(vec![SessionMessage::user(content)])
    }

    /// Add an assistant message
    pub fn add_assistant_message(&mut self, content: impl Into<String>) -> Result<()> {
        self.append(vec![SessionMessage::assistant(content)])
    }

    /// Add a message with role
    pub fn add_message(&mut self, role: &str, content: impl Into<String>) -> Result<()> {
        self.append(vec![SessionMessage::new(role, content)])
    }

    /// Add an LLM message, including its tool calls or tool call ID
    pub fn add_llm_message(&mut self, message: &Message) -> Result<()> {
        self.append(vec![message.into()])
    }

    /// Get chat history as LLM messages
    pub fn get_history(&self, max_messages: Option<usize>) -> Vec<Message> {
        self.data.get_chat_history(max_messages)
    }

    /// Get all messages
    pub fn messages(&self) -> &[SessionMessage] {
        &self.data.messages
    }

    /// Get message count
    pub fn message_count(&self) -> usize {
        self.data.messages.len()
    }

    /// Set agent name
    pub fn set_agent_name(&mut self, name: impl Into<String>) -> Result<()> {
        let name = name.into();
        self.update(|data| data.agent_name = Some(name.clone()))
    }

    /// Set user ID
    pub fn set_user_id(&mut self, user_id: impl Into<String>) -> Result<()> {
        let user_id = user_id.into();
        self.update(|data| data.user_id = Some(user_id.clone()))
    }

    /// Clear all messages
    pub fn clear(&mut self) -> Result<()> {
        self.update(SessionData::clear)
    }

    /// Delete the session
    pub fn delete(self) -> Result<()> {
        self.store.delete(&self.session_id)
    }

    /// Check if session exists on disk
    pub fn exists(&self) -> bool {
        self.store.exists(&self.session_id)
    }

    /// Make sure the session is stored. Changes are saved as they are made,
    /// so this only matters for a session that has none yet.
    pub fn save(&self) -> Result<()> {
        if self.store.exists(&self.session_id) {
            // Do not overwrite what other handles have added.
            return self.store.load(&self.session_id).map(drop);
        }
        self.store.save(&self.data)
    }
}

/// Comparable form of each message.
fn history_keys(history: &[Message]) -> Vec<String> {
    history
        .iter()
        .map(|m| serde_json::to_string(m).unwrap_or_default())
        .collect()
}

/// The messages of `history` that came after the `old` snapshot of it.
///
/// Memory drops its oldest messages but keeps system ones, so the rest of
/// `old` lines up with the start of `history` once those are set aside.
fn new_since<'a>(old: &[String], keys: &[String], history: &'a [Message]) -> Vec<&'a Message> {
    let is_system = |key: &String| key.starts_with(r#"{"role":"system""#);
    let old_rest: Vec<_> = old.iter().filter(|k| !is_system(k)).collect();
    let rest: Vec<_> = keys.iter().filter(|k| !is_system(k)).collect();
    let shared = (0..=old_rest.len().min(rest.len()))
        .rev()
        .find(|&n| old_rest[old_rest.len() - n..] == rest[..n])
        .unwrap_or(0);

    let mut seen = 0;
    history
        .iter()
        .zip(keys)
        .filter(|(_, key)| {
            if is_system(key) {
                return !old.contains(key);
            }
            seen += 1;
            seen > shared
        })
        .map(|(message, _)| message)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_session_message_creation() {
        let msg = SessionMessage::user("Hello");
        assert_eq!(msg.role, "user");
        assert_eq!(msg.content, "Hello");
        assert!(msg.timestamp > 0.0);
    }

    #[test]
    fn test_session_data() {
        let mut data = SessionData::new("test-session");
        assert_eq!(data.session_id, "test-session");
        assert!(data.messages.is_empty());

        data.add_message(SessionMessage::user("Hello"));
        data.add_message(SessionMessage::assistant("Hi there!"));

        assert_eq!(data.messages.len(), 2);

        let history = data.get_chat_history(None);
        assert_eq!(history.len(), 2);
    }

    #[test]
    fn test_in_memory_store() {
        let store = InMemorySessionStore::new();

        let mut session = SessionData::new("test");
        session.add_message(SessionMessage::user("Hello"));

        store.save(&session).unwrap();
        assert!(store.exists("test"));

        let loaded = store.load("test").unwrap();
        assert_eq!(loaded.messages.len(), 1);

        store.delete("test").unwrap();
        assert!(!store.exists("test"));
    }

    #[test]
    fn test_session_api() {
        let store = Arc::new(InMemorySessionStore::new());
        let mut session = Session::with_store("test-api", store);

        session.add_user_message("Hello").unwrap();
        session.add_assistant_message("Hi!").unwrap();

        assert_eq!(session.message_count(), 2);

        let history = session.get_history(None);
        assert_eq!(history.len(), 2);

        session.clear().unwrap();
        assert_eq!(session.message_count(), 0);
    }

    #[test]
    fn test_session_history_limit() {
        let mut data = SessionData::new("test");
        for i in 0..10 {
            data.add_message(SessionMessage::user(format!("Message {}", i)));
        }

        let history = data.get_chat_history(Some(5));
        assert_eq!(history.len(), 5);
    }

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            Self(std::env::temp_dir().join(format!("praisonai-session-{}", uuid::Uuid::new_v4())))
        }

        fn store(&self) -> Arc<FileSessionStore> {
            Arc::new(FileSessionStore::with_dir(&self.0))
        }

        fn put(&self, name: &str, content: &str) -> PathBuf {
            fs::create_dir_all(&self.0).unwrap();
            let path = self.0.join(name);
            fs::write(&path, content).unwrap();
            path
        }

        fn names(&self) -> Vec<String> {
            let entries = fs::read_dir(&self.0).unwrap();
            let mut names: Vec<_> = entries
                .map(|e| e.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn file_json(id: &str, content: &str) -> String {
        serde_json::json!({
            "session_id": id, "created_at": "2025", "updated_at": "2025",
            "messages": [{"role": "user", "content": content, "timestamp": 1.0}],
        })
        .to_string()
    }

    fn tool_exchange() -> [Message; 2] {
        let mut call = Message::assistant("");
        call.tool_calls = Some(vec![ToolCall::new("call_1", "add", r#"{"a":1}"#)]);
        [call, Message::tool("call_1", "2")]
    }

    #[test]
    fn tool_messages_survive_a_restart() {
        let dir = TestDir::new();
        let mut session = Session::with_store("s", dir.store());
        for message in tool_exchange() {
            session.add_llm_message(&message).unwrap();
        }

        let history = Session::load_from("s", dir.store())
            .unwrap()
            .get_history(None);
        assert_eq!(history_keys(&history), history_keys(&tool_exchange()));
    }

    #[test]
    fn old_and_python_files_load_and_keep_unknown_fields() {
        let dir = TestDir::new();
        dir.put(
            "s.json",
            r#"{"session_id":"s","created_at":"2025","updated_at":"2025","agent_id":"g1",
                "archived_messages":[{"role":"user","content":"old"}],
                "messages":[{"role":"user","content":"hi","timestamp":1.0,"metadata":{}},
                            {"role":"assistant","content":null,"timestamp":2.0}]}"#,
        );
        let mut session = Session::load_from("s", dir.store()).unwrap();
        assert_eq!(session.messages()[1].content, "");
        session.add_user_message("more").unwrap();

        let saved: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.0.join("s.json")).unwrap()).unwrap();
        assert_eq!(saved["agent_id"], "g1");
        assert_eq!(saved["archived_messages"][0]["content"], "old");
        assert_eq!(saved["messages"].as_array().unwrap().len(), 3);
    }

    /// Python tells messages apart by their timestamps, so a file that passes
    /// through here keeps every digit. Needs serde_json's `float_roundtrip`.
    #[test]
    fn numbers_written_by_python_keep_their_last_digit() {
        let dir = TestDir::new();
        let time = "1778931478.3817239";
        dir.put(
            "s.json",
            &format!(
                r#"{{"session_id":"s","created_at":"2025","updated_at":"2025","other":{time},
                    "messages":[{{"role":"user","content":"hi","timestamp":{time}}}]}}"#
            ),
        );
        let mut session = Session::load_from("s", dir.store()).unwrap();
        session.add_user_message("more").unwrap();

        let saved = fs::read_to_string(dir.0.join("s.json")).unwrap();
        assert_eq!(saved.matches(time).count(), 2, "{saved}");
    }

    #[test]
    fn a_damaged_file_is_never_overwritten() {
        let dir = TestDir::new();
        let path = dir.put("s.json", r#"{"session_id":"s","messages":[{"role":"us"#);
        let before = fs::read(&path).unwrap();

        assert!(Session::load_from("s", dir.store()).is_err());
        let mut session = Session::with_store("s", dir.store());
        assert!(session.add_user_message("hi").is_err());
        assert_eq!(session.message_count(), 0);
        assert!(session.save().is_err());
        assert!(session.clear().is_err());
        assert!(dir.store().save(&SessionData::new("s")).is_err());
        assert_eq!(fs::read(&path).unwrap(), before);

        // Deleting it is the way to start again.
        session.delete().unwrap();
        Session::with_store("s", dir.store())
            .add_user_message("hi")
            .unwrap();
    }

    #[test]
    fn ids_never_leave_the_directory_or_share_a_file() {
        let dir = TestDir::new();
        let long = "x".repeat(5_000);
        let ids = [
            "a/b",
            "a.b",
            "a_b",
            "../../etc/passwd",
            "..",
            "/",
            "C:\\x",
            "NUL",
            "com1",
            "é",
            &long,
        ];
        for id in ids {
            let mut session = Session::with_store(id, dir.store());
            assert!(!session.exists(), "{id}");
            session.add_user_message(id).unwrap();
        }
        for id in ids {
            let session = Session::load_from(id, dir.store()).unwrap();
            assert_eq!(session.message_count(), 1, "{id}");
            assert_eq!(session.messages()[0].content, id);
        }
        assert_eq!(dir.names().len(), ids.len());
        let is_device = |name: &String| name.eq_ignore_ascii_case("nul.json");
        assert_ne!(dir.names().iter().any(is_device), cfg!(windows));
        assert!(Session::with_store("", dir.store())
            .add_user_message("x")
            .is_err());
    }

    #[test]
    fn file_names_match_the_python_sdk() {
        assert_eq!(file_stem("my-session_1"), "my-session_1");
        // hashlib.sha256(b"a/b").hexdigest()[:16]
        assert_eq!(file_stem("a/b"), "a_b~c14cddc033f64b9d");
        // Used as they are for as long as the system allows.
        let longest = "x".repeat(250);
        assert_eq!(file_stem(&longest), longest);
        assert_ne!(file_stem("COM1") == "COM1", cfg!(windows));
        assert!(is_device_name("COM1") && !is_device_name("COM10"));
    }

    #[test]
    fn long_ids_in_any_script_can_be_stored() {
        let dir = TestDir::new();
        // One, two, three and four bytes per character.
        for letter in ["a", "é", "語", "𠀀"] {
            let id = letter.repeat(300);
            Session::with_store(&id, dir.store())
                .add_user_message(letter)
                .unwrap();
            let stored = dir.store().load(&id).unwrap();
            assert_eq!(stored.messages[0].content, letter);
        }
        // 64 characters, as in the Python SDK, wherever that fits.
        assert_eq!(file_stem(&"語".repeat(300)).chars().count(), 64 + 17);
    }

    #[test]
    fn a_deleted_session_does_not_come_back_from_its_old_file() {
        let dir = TestDir::new();
        dir.put("a_b.json", &file_json("a/b", "old"));
        dir.put("a_b~c14cddc033f64b9d.json", &file_json("a/b", "new"));
        dir.store().delete("a/b").unwrap();
        assert!(!dir.store().exists("a/b"));

        // Another session's file is left alone.
        dir.put("a_b.json", &file_json("a_b", "other"));
        dir.store().delete("a/b").unwrap();
        assert!(dir.store().exists("a_b"));
    }

    #[test]
    fn the_python_summary_position_moves_with_the_messages() {
        let dir = TestDir::new();
        let store = FileSessionStore::with_dir(&dir.0).max_messages(2);
        let mut data = SessionData::new("s");
        for text in ["1", "2", "3", "4", "5"] {
            data.add_message(SessionMessage::user(text));
        }
        let checkpoint = serde_json::json!({"summary": "1-4", "message_index": 4});
        data.extra.insert(LAST_COMPACTION.into(), checkpoint);
        store.save(&data).unwrap();
        let stored = store.load("s").unwrap();
        assert_eq!(stored.messages.len(), 2);
        let checkpoint = serde_json::json!({"summary": "1-4", "message_index": 1});
        assert_eq!(stored.extra[LAST_COMPACTION], checkpoint);

        data.clear();
        assert!(!data.extra.contains_key(LAST_COMPACTION));
    }

    #[test]
    fn files_under_the_old_name_go_to_their_owner() {
        let dir = TestDir::new();
        dir.put("a_b.json", &file_json("a/b", "old"));

        // Another id with the same old name does not see it ...
        assert_eq!(dir.store().load("a_b").unwrap().messages.len(), 0);
        // ... and does not destroy it by saving.
        Session::with_store("a_b", dir.store())
            .add_user_message("mine")
            .unwrap();
        assert_eq!(dir.store().load("a/b").unwrap().messages[0].content, "old");
        assert_eq!(dir.store().load("a_b").unwrap().messages[0].content, "mine");

        // The owner itself moves to the new name when it saves.
        dir.put("c_d.json", &file_json("c/d", "old"));
        Session::with_store("c/d", dir.store())
            .add_user_message("new")
            .unwrap();
        assert_eq!(dir.store().load("c/d").unwrap().messages.len(), 2);
        assert!(!dir.0.join("c_d.json").exists());

        // Unless another process gave the old name to its owner meanwhile.
        dir.put("e_f.json", &file_json("e/f", "old"));
        dir.store()
            .update("e/f", &mut |_| {
                dir.put("e_f.json", &file_json("e_f", "theirs"));
            })
            .unwrap();
        let theirs = dir.store().load("e_f").unwrap();
        assert_eq!(theirs.messages[0].content, "theirs");
        assert_eq!(dir.store().load("e/f").unwrap().messages[0].content, "old");
    }

    #[test]
    fn a_failed_write_leaves_the_old_file_and_no_leftovers() {
        let dir = TestDir::new();
        fs::create_dir_all(dir.0.join("s.json")).unwrap();
        assert!(write_private_atomic(&dir.0.join("s.json"), b"new").is_err());
        assert_eq!(dir.names(), ["s.json"]);
    }

    #[cfg(unix)]
    #[test]
    fn files_are_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = TestDir::new();
        Session::with_store("s", dir.store())
            .add_user_message("secret")
            .unwrap();
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&dir.0), 0o700);
        assert_eq!(mode(&dir.0.join("s.json")), 0o600);
    }

    #[test]
    fn concurrent_writers_lose_nothing() {
        let dir = TestDir::new();
        let stores: [Arc<dyn SessionStore>; 2] =
            [dir.store(), Arc::new(InMemorySessionStore::new())];
        for store in stores {
            std::thread::scope(|scope| {
                for writer in 0..8 {
                    // A file store of its own each, as `Session::new` creates.
                    let mut session = Session::with_store("s", store.clone());
                    scope.spawn(move || {
                        for i in 0..10 {
                            session.add_user_message(format!("{writer}-{i}")).unwrap();
                        }
                    });
                }
            });
            assert_eq!(store.load("s").unwrap().messages.len(), 80);
        }
    }

    #[test]
    fn trimming_does_not_split_a_tool_exchange() {
        let mut data = SessionData::new("s");
        data.add_message(SessionMessage::user("add"));
        for message in &tool_exchange() {
            data.add_message(message.into());
        }
        data.add_message(SessionMessage::assistant("2"));

        assert_eq!(data.get_chat_history(Some(2)).len(), 1);
        assert_eq!(data.get_chat_history(Some(3)).len(), 3);
        assert_eq!(data.get_chat_history(Some(0)).len(), 0);

        // The newest exchange is not lost because it is over the limit.
        data.messages.pop();
        let dir = TestDir::new();
        let store = FileSessionStore::with_dir(&dir.0).max_messages(1);
        store.save(&data).unwrap();
        assert_eq!(store.load("s").unwrap().messages.len(), 2);
    }

    #[test]
    fn trimming_with_odd_limit_starts_on_a_user_turn() {
        let mut data = SessionData::new("s");
        for i in 1..=3 {
            data.add_message(SessionMessage::user(format!("q{i}")));
            data.add_message(SessionMessage::assistant(format!("a{i}")));
        }

        let three = data.get_chat_history(Some(3));
        assert_eq!(three.len(), 2);
        assert_eq!(three[0].role, Role::User);
        assert_eq!(three[0].content, "q3");
        assert_eq!(three[1].content, "a3");

        let five = data.get_chat_history(Some(5));
        assert_eq!(five.len(), 4);
        assert_eq!(five[0].role, Role::User);
        assert_eq!(five[0].content, "q2");

        // Saving through FileSessionStore also trims to a user boundary.
        let dir = TestDir::new();
        let store = FileSessionStore::with_dir(&dir.0).max_messages(3);
        store.save(&data).unwrap();
        let loaded = store.load("s").unwrap();
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].role, "user");
        assert_eq!(loaded.messages[0].content, "q3");

        // Tool exchange followed by another turn skips both tool and trailing assistant.
        let mut with_tools = SessionData::new("t");
        with_tools.add_message(SessionMessage::user("q1"));
        for message in &tool_exchange() {
            with_tools.add_message(message.into());
        }
        with_tools.add_message(SessionMessage::assistant("a1"));
        with_tools.add_message(SessionMessage::user("q2"));
        with_tools.add_message(SessionMessage::assistant("a2"));
        let trimmed = with_tools.get_chat_history(Some(4));
        assert_eq!(trimmed.len(), 2);
        assert_eq!(trimmed[0].role, Role::User);
        assert_eq!(trimmed[0].content, "q2");

        // A session containing only assistant messages still keeps the tail.
        let mut assistants_only = SessionData::new("a");
        for i in 1..=3 {
            assistants_only.add_message(SessionMessage::assistant(format!("a{i}")));
        }
        let kept = assistants_only.get_chat_history(Some(2));
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].content, "a2");
    }

    #[tokio::test]
    async fn a_session_continues_in_a_new_agent() {
        use crate::llm::MockLlmProvider;
        let dir = TestDir::new();
        for (run, expected) in [(1, 2), (2, 4)] {
            let mut session = Session::load_from("s", dir.store()).unwrap();
            let mut memory = Memory::default_memory();
            session.restore_into(&mut memory).await.unwrap();
            let llm = Arc::new(MockLlmProvider::new());
            llm.add_response("ok");
            let agent = crate::Agent::new()
                .llm_provider(llm.clone())
                .with_memory(memory)
                .build()
                .unwrap();
            agent.chat(&format!("run {run}")).await.unwrap();

            session
                .sync_history(&agent.history().await.unwrap())
                .unwrap();
            // Nothing new, nothing added.
            session
                .sync_history(&agent.history().await.unwrap())
                .unwrap();
            assert_eq!(session.message_count(), expected);
        }
    }

    #[tokio::test]
    async fn restore_leaves_out_an_interrupted_tool_call() {
        let mut session = Session::with_store("s", Arc::new(InMemorySessionStore::new()));
        session.add_user_message("add").unwrap();
        session.add_llm_message(&tool_exchange()[0]).unwrap();

        let mut memory = Memory::default_memory();
        memory.store(Message::user("from before")).await.unwrap();
        session.restore_into(&mut memory).await.unwrap();
        let history = memory.history().await.unwrap();
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].content, "add");

        let off = crate::MemoryConfig {
            use_short_term: false,
            ..Default::default()
        };
        assert!(session
            .restore_into(&mut Memory::in_memory(off))
            .await
            .is_err());
    }

    #[test]
    fn sync_adds_only_new_messages_after_memory_trimmed() {
        let mut session = Session::with_store("s", Arc::new(InMemorySessionStore::new()));
        let m = |role: &str, text: &str| SessionMessage::new(role, text).to_message();
        session
            .sync_history(&[m("system", "x"), m("user", "1"), m("user", "2")])
            .unwrap();
        session
            .sync_history(&[m("system", "x"), m("user", "2"), m("user", "3")])
            .unwrap();
        let contents: Vec<_> = session
            .messages()
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(contents, ["x", "1", "2", "3"]);
    }

    #[test]
    fn trimming_does_not_orphan_tool_result_after_interleaved_user_message() {
        let mut data = SessionData::new("s");
        data.add_message(SessionMessage::user("q"));
        let mut call_msg = Message::assistant("");
        call_msg.tool_calls = Some(vec![
            crate::ToolCall::new("a", "lookup", "{}"),
            crate::ToolCall::new("b", "lookup", "{}"),
        ]);
        data.add_message(SessionMessage::from(&call_msg));
        data.add_message(SessionMessage::from(&Message::tool("a", "res-a")));
        data.add_message(SessionMessage::user("and"));
        data.add_message(SessionMessage::from(&Message::tool("b", "res-b")));

        // With max = 4 (start = 1), index 3 (`user("and")`) is followed by `tool("b")`
        // before any assistant, so `tail_start` must not jump past `assistant(calls a, b)`.
        let kept = data.get_chat_history(Some(4));
        assert_eq!(kept.len(), 4);
        assert_eq!(kept[0].role, crate::Role::Assistant);
        assert_eq!(kept[3].role, crate::Role::Tool);
    }
}
