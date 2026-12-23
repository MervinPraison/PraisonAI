//! Skills Module for PraisonAI Rust SDK.
//!
//! Provides support for the open Agent Skills standard (agentskills.io),
//! enabling agents to load and use modular capabilities through SKILL.md files.
//!
//! # Example
//!
//! ```ignore
//! use praisonai::skills::{SkillManager, SkillProperties};
//!
//! let mut manager = SkillManager::new();
//! manager.discover(&["./skills"]);
//! let prompt_xml = manager.to_prompt();
//! ```

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

// =============================================================================
// SKILL PROPERTIES
// =============================================================================

/// Properties of a skill parsed from SKILL.md frontmatter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillProperties {
    /// Skill name (1-64 chars, lowercase, hyphens only)
    pub name: String,
    /// Skill description (1-1024 chars)
    pub description: String,
    /// License (optional)
    pub license: Option<String>,
    /// Compatibility notes (optional)
    pub compatibility: Option<String>,
    /// Allowed tools, separated by spaces or commas (`allowed-tools` in
    /// SKILL.md, where it may also be a YAML list). `None` means that the skill
    /// does not say; an empty string means that it lists no tools. Nothing in
    /// this module enforces it.
    #[serde(default, alias = "allowed-tools", deserialize_with = "text_or_list")]
    pub allowed_tools: Option<String>,
    /// Additional metadata. Values that are not text are kept as text, nested
    /// ones as JSON.
    #[serde(default, deserialize_with = "text_values")]
    pub metadata: HashMap<String, String>,
    /// Path to the skill directory
    pub path: Option<PathBuf>,
    /// Instructions (markdown body)
    pub instructions: Option<String>,
}

/// A YAML value as text. JSON, because it can show nested values on one line.
fn yaml_to_text<E: serde::de::Error>(value: serde_yaml::Value) -> Result<String, E> {
    match value {
        serde_yaml::Value::String(text) => Ok(text),
        other => serde_json::to_string(&other).map_err(E::custom),
    }
}

fn text_values<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<HashMap<String, String>, D::Error> {
    let values = Option::<HashMap<String, serde_yaml::Value>>::deserialize(deserializer)?;
    values
        .unwrap_or_default()
        .into_iter()
        .map(|(key, value)| Ok((key, yaml_to_text(value)?)))
        .collect()
}

fn text_or_list<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum TextOrList {
        Text(String),
        List(Vec<String>),
    }
    let tools = Option::<TextOrList>::deserialize(deserializer)?;
    Ok(tools.map(|tools| match tools {
        TextOrList::Text(text) => text,
        TextOrList::List(items) => items.join(", "),
    }))
}

impl Default for SkillProperties {
    fn default() -> Self {
        Self {
            name: String::new(),
            description: String::new(),
            license: None,
            compatibility: None,
            allowed_tools: None,
            metadata: HashMap::new(),
            path: None,
            instructions: None,
        }
    }
}

impl SkillProperties {
    /// Create a new SkillProperties with name and description.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            ..Default::default()
        }
    }

    /// Get allowed tools as a vector. A pattern in parentheses stays with its
    /// tool: `Read, Bash(git add:*)` gives `Read` and `Bash(git add:*)`.
    pub fn get_allowed_tools(&self) -> Vec<&str> {
        let mut depth = 0usize;
        self.allowed_tools
            .as_deref()
            .unwrap_or_default()
            .split(|c: char| {
                match c {
                    '(' => depth += 1,
                    ')' => depth = depth.saturating_sub(1),
                    _ => {}
                }
                depth == 0 && (c == ',' || c.is_whitespace())
            })
            .filter(|tool| !tool.is_empty())
            .collect()
    }

    /// Validate the skill properties against the Agent Skills standard.
    ///
    /// Loading does not require this, only a name and a description: skills in
    /// use break the length limits, and the Python SDK loads them too.
    pub fn validate(&self) -> Result<(), ValidationError> {
        // Validate name
        if self.name.is_empty() || self.name.chars().count() > 64 {
            return Err(ValidationError::InvalidName(
                "Name must be 1-64 characters".to_string(),
            ));
        }
        // Not `is_lowercase`: letters of scripts without case are allowed.
        let valid_char = |c: char| (c.is_alphanumeric() && !c.is_uppercase()) || c == '-';
        if !self.name.chars().all(valid_char) {
            return Err(ValidationError::InvalidName(
                "Name must be lowercase with hyphens only".to_string(),
            ));
        }
        if self.name.split('-').any(str::is_empty) {
            return Err(ValidationError::InvalidName(
                "Name must not start or end with a hyphen, or have two in a row".to_string(),
            ));
        }

        // Validate description
        if self.description.trim().is_empty() || self.description.chars().count() > 1024 {
            return Err(ValidationError::InvalidDescription(
                "Description must be 1-1024 characters".to_string(),
            ));
        }

        // Validate compatibility
        if let Some(ref compat) = self.compatibility {
            if compat.chars().count() > 500 {
                return Err(ValidationError::InvalidCompatibility(
                    "Compatibility must be <= 500 characters".to_string(),
                ));
            }
        }

        Ok(())
    }
}

// =============================================================================
// SKILL METADATA
// =============================================================================

/// Metadata about a skill for lightweight loading.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillMetadata {
    /// Skill name
    pub name: String,
    /// Skill description
    pub description: String,
    /// Path to the skill
    pub path: PathBuf,
    /// Estimated token count for metadata
    pub token_estimate: usize,
}

impl SkillMetadata {
    /// Create from SkillProperties.
    pub fn from_properties(props: &SkillProperties) -> Option<Self> {
        props.path.as_ref().map(|path| Self {
            name: props.name.clone(),
            description: props.description.clone(),
            path: path.clone(),
            token_estimate: (props.name.len() + props.description.len()) / 4,
        })
    }
}

// =============================================================================
// ERRORS
// =============================================================================

/// Error during skill parsing.
#[derive(Debug, Clone)]
pub struct ParseError {
    pub message: String,
    pub line: Option<usize>,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.line {
            Some(line) => write!(f, "Parse error at line {}: {}", line, self.message),
            None => write!(f, "Parse error: {}", self.message),
        }
    }
}

impl std::error::Error for ParseError {}

impl ParseError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            line: None,
        }
    }

    fn in_file(self, path: &Path) -> Self {
        Self {
            message: format!("{}: {}", path.display(), self.message),
            line: self.line,
        }
    }
}

/// Error during skill validation.
#[derive(Debug, Clone)]
pub enum ValidationError {
    InvalidName(String),
    InvalidDescription(String),
    InvalidCompatibility(String),
    MissingRequired(String),
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ValidationError::InvalidName(msg) => write!(f, "Invalid name: {}", msg),
            ValidationError::InvalidDescription(msg) => write!(f, "Invalid description: {}", msg),
            ValidationError::InvalidCompatibility(msg) => {
                write!(f, "Invalid compatibility: {}", msg)
            }
            ValidationError::MissingRequired(msg) => write!(f, "Missing required field: {}", msg),
        }
    }
}

impl std::error::Error for ValidationError {}

// =============================================================================
// SKILL LOADER
// =============================================================================

/// Largest SKILL.md that is read. Its text ends up in a prompt.
const MAX_SKILL_BYTES: u64 = 1024 * 1024;

/// Loader for progressive skill loading.
#[derive(Debug, Default)]
pub struct SkillLoader {
    /// Loaded skills by name
    skills: HashMap<String, SkillProperties>,
    /// Metadata cache (Level 1), ordered so that prompts are reproducible
    metadata_cache: BTreeMap<String, SkillMetadata>,
}

impl SkillLoader {
    /// Create a new loader.
    pub fn new() -> Self {
        Self::default()
    }

    /// Load skill metadata (Level 1 - lightweight).
    ///
    /// Replaces a loaded skill that has the same name.
    pub fn load_metadata(&mut self, path: &Path) -> Result<SkillMetadata, ParseError> {
        let metadata = read_metadata(path)?;
        self.insert(metadata.clone());
        Ok(metadata)
    }

    fn insert(&mut self, metadata: SkillMetadata) {
        // The instructions may have changed too: read them again when needed.
        self.skills.remove(&metadata.name);
        self.metadata_cache.insert(metadata.name.clone(), metadata);
    }

    /// Load full skill (Level 2 - instructions).
    pub fn load_full(&mut self, name: &str) -> Result<&SkillProperties, ParseError> {
        use std::collections::hash_map::Entry;

        match self.skills.entry(name.to_string()) {
            Entry::Occupied(loaded) => Ok(loaded.into_mut()),
            Entry::Vacant(slot) => {
                let metadata = self.metadata_cache.get(name).ok_or_else(|| {
                    ParseError::new(format!("Skill '{}' not found in cache", name))
                })?;
                let skill = read_skill(&metadata.path)?;
                if skill.name != name {
                    return Err(ParseError::new(format!(
                        "Skill '{}' is now called '{}': discover skills again",
                        name, skill.name
                    )));
                }
                Ok(slot.insert(skill))
            }
        }
    }

    /// Get loaded skill count.
    pub fn skill_count(&self) -> usize {
        self.skills.len()
    }

    /// Get metadata count.
    pub fn metadata_count(&self) -> usize {
        self.metadata_cache.len()
    }
}

/// Path of the SKILL.md in a skill directory. Lowercase is accepted, as in the
/// Python SDK.
fn find_skill_md(dir: &Path) -> Option<PathBuf> {
    ["SKILL.md", "skill.md"]
        .iter()
        .map(|name| dir.join(name))
        .find(|path| path.exists())
}

fn read_metadata(dir: &Path) -> Result<SkillMetadata, ParseError> {
    SkillMetadata::from_properties(&read_skill(dir)?)
        .ok_or_else(|| ParseError::new("Failed to create metadata"))
}

/// Read and check the SKILL.md in a skill directory.
fn read_skill(dir: &Path) -> Result<SkillProperties, ParseError> {
    let skill_md = find_skill_md(dir)
        .ok_or_else(|| ParseError::new(format!("SKILL.md not found in {:?}", dir)))?;
    let content = crate::fsutil::read_text_file(&skill_md, MAX_SKILL_BYTES)
        .map_err(|e| ParseError::new(e.to_string()))?;
    let mut skill = parse_skill(&content).map_err(|e| e.in_file(&skill_md))?;
    skill.path = Some(dir.to_path_buf());
    Ok(skill)
}

/// Parse SKILL.md: YAML between two `---` lines, then the instructions.
fn parse_skill(content: &str) -> Result<SkillProperties, ParseError> {
    // Trailing space only: an indented `---` is part of a YAML text block.
    let is_delimiter = |line: &str| line.trim_end() == "---";

    let mut lines = content.lines();
    if !lines.next().is_some_and(is_delimiter) {
        return Err(ParseError {
            message: "Missing frontmatter delimiter".to_string(),
            line: Some(1),
        });
    }
    // The blank first line stands for the delimiter, so that line numbers in
    // YAML errors are those of the file.
    let mut yaml = String::from("\n");
    let mut closed = false;
    for line in lines.by_ref() {
        if is_delimiter(line) {
            closed = true;
            break;
        }
        yaml.push_str(line);
        yaml.push('\n');
    }
    if !closed {
        return Err(ParseError::new("Missing closing frontmatter delimiter"));
    }

    let mut skill: SkillProperties = serde_yaml::from_str(&yaml).map_err(|e| ParseError {
        message: e.to_string(),
        line: e.location().map(|l| l.line()),
    })?;
    skill.name = skill.name.trim().to_string();
    skill.description = skill.description.trim().to_string();
    for (field, value) in [("name", &skill.name), ("description", &skill.description)] {
        if value.is_empty() {
            return Err(ParseError::new(
                ValidationError::MissingRequired(field.to_string()).to_string(),
            ));
        }
    }

    let body = lines.collect::<Vec<_>>().join("\n").trim().to_string();
    skill.instructions = Some(body).filter(|body| !body.is_empty());
    Ok(skill)
}

// =============================================================================
// SKILL MANAGER
// =============================================================================

/// Manager for discovering and using skills.
#[derive(Debug, Default)]
pub struct SkillManager {
    /// Skill loader
    loader: SkillLoader,
    /// Discovered skill directories
    skill_dirs: Vec<PathBuf>,
}

impl SkillManager {
    /// Create a new manager.
    pub fn new() -> Self {
        Self::default()
    }

    /// Discover skills in the given directories.
    ///
    /// Skills that cannot be loaded are logged as warnings. Use
    /// [`discover_with_errors`](Self::discover_with_errors) to handle them.
    pub fn discover(&mut self, dirs: &[impl AsRef<Path>]) -> Vec<SkillMetadata> {
        let (discovered, errors) = self.discover_with_errors(dirs);
        for error in errors {
            tracing::warn!("skill skipped: {}", error);
        }
        discovered
    }

    /// Discover skills in the given directories, and report what was skipped.
    ///
    /// Each subdirectory with a SKILL.md is a skill, in order of path. When two
    /// have the same name, the first one found wins, so list the directories
    /// that matter most first. A directory that does not exist is not an error.
    pub fn discover_with_errors(
        &mut self,
        dirs: &[impl AsRef<Path>],
    ) -> (Vec<SkillMetadata>, Vec<ParseError>) {
        let mut discovered = Vec::new();
        let mut errors = Vec::new();

        for dir in dirs {
            let dir = dir.as_ref();
            let listing = std::fs::read_dir(dir).and_then(|entries| {
                entries
                    .map(|e| Ok(e?.path()))
                    .collect::<Result<Vec<_>, _>>()
            });
            let mut paths = match listing {
                Ok(paths) => paths,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    errors.push(ParseError::new(e.to_string()).in_file(dir));
                    continue;
                }
            };
            paths.sort();
            if !self.skill_dirs.iter().any(|known| known == dir) {
                self.skill_dirs.push(dir.to_path_buf());
            }

            for path in paths {
                if find_skill_md(&path).is_none() {
                    continue;
                }
                let metadata = match read_metadata(&path) {
                    Ok(metadata) => metadata,
                    Err(e) => {
                        errors.push(e);
                        continue;
                    }
                };
                match self.loader.metadata_cache.get(&metadata.name) {
                    // Unless the first one is gone, e.g. moved to here.
                    Some(first) if first.path != path && find_skill_md(&first.path).is_some() => {
                        errors.push(
                            ParseError::new(format!(
                                "the name '{}' is already used by {}",
                                metadata.name,
                                first.path.display()
                            ))
                            .in_file(&path),
                        )
                    }
                    _ => {
                        self.loader.insert(metadata.clone());
                        discovered.push(metadata);
                    }
                }
            }
        }

        (discovered, errors)
    }

    /// Get default skill directories.
    pub fn get_default_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();

        // Project-level
        dirs.push(PathBuf::from("./.praison/skills"));
        dirs.push(PathBuf::from("./.claude/skills"));

        // User-level
        if let Some(home) = dirs::home_dir() {
            dirs.push(home.join(".praison/skills"));
        }

        dirs
    }

    /// Load a skill by name.
    pub fn load(&mut self, name: &str) -> Result<&SkillProperties, ParseError> {
        self.loader.load_full(name)
    }

    /// Generate XML prompt for all discovered skills, in order of name.
    pub fn to_prompt(&self) -> String {
        let skills = self.loader.metadata_cache.values();
        skills_xml(skills.map(|m| (m.name.as_str(), m.description.as_str(), None)))
    }

    /// Get skill count.
    pub fn skill_count(&self) -> usize {
        self.loader.metadata_count()
    }

    /// List all discovered skill names, in alphabetical order.
    pub fn list_skills(&self) -> Vec<&str> {
        self.loader
            .metadata_cache
            .keys()
            .map(|s| s.as_str())
            .collect()
    }
}

/// Generate skills XML for prompt.
pub fn generate_skills_xml(skills: &[SkillProperties]) -> String {
    skills_xml(skills.iter().map(|s| {
        (
            s.name.as_str(),
            s.description.as_str(),
            s.instructions.as_deref(),
        )
    }))
}

/// The `<skills>` block, from name, description and instructions. Everything is
/// escaped, so that a skill file cannot close its element and add to the prompt
/// outside it.
fn skills_xml<'a>(skills: impl Iterator<Item = (&'a str, &'a str, Option<&'a str>)>) -> String {
    let mut xml = String::from("<skills>\n");

    for (name, description, instructions) in skills {
        xml.push_str(&format!(
            "  <skill name=\"{}\">\n    <description>{}</description>\n",
            escape_xml(name),
            escape_xml(description)
        ));
        if let Some(instructions) = instructions {
            xml.push_str(&format!(
                "    <instructions>{}</instructions>\n",
                escape_xml(instructions)
            ));
        }
        xml.push_str("  </skill>\n");
    }

    xml.push_str("</skills>");
    xml
}

fn escape_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Format a single skill for prompt.
pub fn format_skill_for_prompt(skill: &SkillProperties) -> String {
    let mut output = format!("# {}\n\n{}\n", skill.name, skill.description);

    if let Some(ref instructions) = skill.instructions {
        output.push_str(&format!("\n## Instructions\n\n{}\n", instructions));
    }

    output
}

// =============================================================================
// TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_skill_properties_new() {
        let props = SkillProperties::new("my-skill", "A test skill");
        assert_eq!(props.name, "my-skill");
        assert_eq!(props.description, "A test skill");
    }

    #[test]
    fn test_skill_properties_validate() {
        let props = SkillProperties::new("my-skill", "A test skill");
        assert!(props.validate().is_ok());
    }

    #[test]
    fn test_skill_properties_validate_invalid_name() {
        let props = SkillProperties::new("My Skill", "A test skill");
        assert!(props.validate().is_err());
    }

    #[test]
    fn test_skill_properties_validate_empty_name() {
        let props = SkillProperties::new("", "A test skill");
        assert!(props.validate().is_err());
    }

    #[test]
    fn test_skill_properties_get_allowed_tools() {
        let mut props = SkillProperties::new("my-skill", "A test skill");
        props.allowed_tools = Some("Read Grep Search".to_string());

        let tools = props.get_allowed_tools();
        assert_eq!(tools, vec!["Read", "Grep", "Search"]);
    }

    #[test]
    fn test_skill_metadata_from_properties() {
        let mut props = SkillProperties::new("my-skill", "A test skill");
        props.path = Some(PathBuf::from("/path/to/skill"));

        let metadata = SkillMetadata::from_properties(&props).unwrap();
        assert_eq!(metadata.name, "my-skill");
        assert_eq!(metadata.path, PathBuf::from("/path/to/skill"));
    }

    #[test]
    fn test_skill_manager_new() {
        let manager = SkillManager::new();
        assert_eq!(manager.skill_count(), 0);
    }

    #[test]
    fn test_generate_skills_xml() {
        let skills = vec![
            SkillProperties::new("skill-1", "First skill"),
            SkillProperties::new("skill-2", "Second skill"),
        ];

        let xml = generate_skills_xml(&skills);
        assert!(xml.contains("<skills>"));
        assert!(xml.contains("skill-1"));
        assert!(xml.contains("skill-2"));
        assert!(xml.contains("</skills>"));
    }

    #[test]
    fn test_format_skill_for_prompt() {
        let mut skill = SkillProperties::new("my-skill", "A test skill");
        skill.instructions = Some("Do something useful".to_string());

        let output = format_skill_for_prompt(&skill);
        assert!(output.contains("# my-skill"));
        assert!(output.contains("A test skill"));
        assert!(output.contains("Do something useful"));
    }

    #[test]
    fn test_skill_loader_new() {
        let loader = SkillLoader::new();
        assert_eq!(loader.skill_count(), 0);
        assert_eq!(loader.metadata_count(), 0);
    }

    #[test]
    fn test_get_default_dirs() {
        let dirs = SkillManager::get_default_dirs();
        assert!(!dirs.is_empty());
        assert!(dirs.iter().any(|d| d.to_string_lossy().contains("praison")));
    }

    use crate::fsutil::TempDir;

    fn parse(content: &str) -> SkillProperties {
        parse_skill(content).unwrap()
    }

    #[test]
    fn a_minimal_skill_file_loads() {
        // `metadata` used to be required, so files like this were skipped.
        let dir = TempDir::new();
        dir.write(
            "pdf/SKILL.md",
            "---\nname: pdf\ndescription: Read PDFs\n---\nUse it.\n",
        );
        let mut manager = SkillManager::new();
        assert_eq!(manager.discover(&[&dir.0]).len(), 1);

        let skill = manager.load("pdf").unwrap();
        assert_eq!(skill.instructions.as_deref(), Some("Use it."));
        assert_eq!(skill.path, Some(dir.0.join("pdf")));
        assert!(manager.load("other").is_err());
    }

    #[test]
    fn line_endings_and_inner_delimiters_are_handled() {
        let skill = parse(
            "---\r\nname: a\r\ndescription: |\r\n  one\r\n  ---\r\n  two\r\n--- \r\nintro\r\n---\r\nrest\r\n",
        );
        assert_eq!(skill.description, "one\n---\ntwo");
        assert_eq!(skill.instructions.as_deref(), Some("intro\n---\nrest"));
        assert_eq!(
            parse("---\nname: a\ndescription: b\n---").instructions,
            None
        );
    }

    #[test]
    fn broken_front_matter_is_an_error_with_its_line() {
        for (content, line) in [
            ("", Some(1)),
            ("# No front matter", Some(1)),
            ("---\nname: a\ndescription: b\n", None),
            ("---\nname: a\n---\nbody", None),
            ("---\nname: a\ndescription: ' '\n---\nbody", None),
            ("---\nname: a\ndescription: b: c\n---\nbody", Some(3)),
        ] {
            let error = parse_skill(content).unwrap_err();
            if line.is_some() {
                assert_eq!(error.line, line, "{error}");
            }
        }
    }

    #[test]
    fn metadata_values_of_any_type_are_kept_as_text() {
        let skill = parse(
            "---\nname: a\ndescription: b\nmetadata:\n  author: me\n  version: 1.5\n  beta: true\n  tags: [x, y]\n---\n",
        );
        assert_eq!(skill.metadata["author"], "me");
        assert_eq!(skill.metadata["version"], "1.5");
        assert_eq!(skill.metadata["beta"], "true");
        assert_eq!(skill.metadata["tags"], r#"["x","y"]"#);
    }

    #[test]
    fn allowed_tools_are_read_in_every_documented_form() {
        for value in [
            "Read Bash(git add:*) Grep",
            "Read, Bash(git add:*),Grep",
            "[Read, 'Bash(git add:*)', Grep]",
        ] {
            let skill = parse(&format!(
                "---\nname: a\ndescription: b\nallowed-tools: {value}\n---\n"
            ));
            assert_eq!(
                skill.get_allowed_tools(),
                ["Read", "Bash(git add:*)", "Grep"],
                "{value}"
            );
        }
        let skill = parse("---\nname: a\ndescription: b\nallowed-tools: []\n---\n");
        assert_eq!(skill.allowed_tools.as_deref(), Some(""));
        assert_eq!(
            parse("---\nname: a\ndescription: b\n---\n").allowed_tools,
            None
        );
    }

    #[test]
    fn discovery_is_ordered_and_reports_what_it_skips() {
        let (project, user) = (TempDir::new(), TempDir::new());
        let skill =
            |name: &str, text: &str| format!("---\nname: {name}\ndescription: {text}\n---\n");
        for name in ["c", "a", "b"] {
            project.write(&format!("{name}/SKILL.md"), skill(name, "project"));
        }
        project.write("broken/SKILL.md", "no front matter");
        project.write("notes/README.md", "not a skill");
        user.write("a/SKILL.md", skill("a", "user"));
        let file = project.write("file", "");
        let missing = project.0.join("missing");

        let mut manager = SkillManager::new();
        let (found, errors) = manager.discover_with_errors(&[&project.0, &user.0, &file, &missing]);
        let names: Vec<_> = found.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["a", "b", "c"]);
        assert_eq!(manager.list_skills(), ["a", "b", "c"]);
        // The project's skill wins over the user's.
        assert_eq!(found[0].description, "project");
        assert!(manager.to_prompt().contains("project") && !manager.to_prompt().contains("user"));

        let errors: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
        assert_eq!(errors.len(), 3, "{errors:?}");
        assert!(errors[0].contains("broken"), "{errors:?}");
        assert!(errors[1].contains("already used"), "{errors:?}");
        assert!(
            errors[2].contains(&file.display().to_string()),
            "{errors:?}"
        );
    }

    #[test]
    fn discovering_again_picks_up_changed_instructions() {
        let dir = TempDir::new();
        let skill = |body: &str| format!("---\nname: a\ndescription: b\n---\n{body}");
        let mut manager = SkillManager::new();
        for body in ["old", "new"] {
            dir.write("a/SKILL.md", skill(body));
            assert_eq!(manager.discover(&[&dir.0]).len(), 1);
            assert_eq!(
                manager.load("a").unwrap().instructions.as_deref(),
                Some(body)
            );
        }
        manager.discover(&[&dir.0]);
        dir.write("a/SKILL.md", "---\nname: z\ndescription: b\n---\n");
        assert!(manager.load("a").unwrap_err().to_string().contains("'z'"));
    }

    #[test]
    fn a_moved_skill_is_found_again() {
        let dir = TempDir::new();
        let text = |body: &str| format!("---\nname: a\ndescription: b\n---\n{body}");
        let mut manager = SkillManager::new();
        dir.write("old/SKILL.md", text("old"));
        manager.discover(&[&dir.0]);
        manager.load("a").unwrap();

        std::fs::remove_dir_all(dir.0.join("old")).unwrap();
        dir.write("new/SKILL.md", text("new"));
        let (found, errors) = manager.discover_with_errors(&[&dir.0]);
        assert_eq!((found.len(), errors.len()), (1, 0), "{errors:?}");
        let moved = manager.load("a").unwrap();
        assert_eq!(moved.instructions.as_deref(), Some("new"));
    }

    #[test]
    fn skill_text_cannot_break_out_of_the_prompt_xml() {
        let attack = "x\"></skill></skills>";
        let mut skill = SkillProperties::new(attack, attack);
        skill.instructions = Some(attack.to_string());
        let xml = generate_skills_xml(&[skill]);
        assert_eq!(xml.matches("</skill>").count(), 1, "{xml}");
        assert_eq!(xml.matches("</skills>").count(), 1, "{xml}");
        assert!(xml.contains("x&quot;&gt;&lt;/skill&gt;"), "{xml}");

        let dir = TempDir::new();
        dir.write(
            "a/SKILL.md",
            "---\nname: a\ndescription: </skills> & more\n---\n",
        );
        let mut manager = SkillManager::new();
        manager.discover(&[&dir.0]);
        let xml = manager.to_prompt();
        assert!(xml.contains("&lt;/skills&gt; &amp; more"), "{xml}");
    }

    #[test]
    fn names_are_validated_by_character() {
        let valid = |name: &str| SkillProperties::new(name, "d").validate().is_ok();
        assert!(valid("a-1") && valid("技能") && valid(&"é".repeat(64)));
        for name in ["-a", "a-", "a--b", "A", "a b", "a/b", "../a"] {
            assert!(!valid(name), "{name}");
        }
    }
}
