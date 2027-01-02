//! Reading text files that come from outside the crate.

use std::io::{self, Read};
use std::path::Path;

/// Read a UTF-8 text file of at most `max_bytes`, without a leading BOM.
///
/// Anything that is not a regular file is refused before it is opened, because
/// opening a pipe or reading a device can block forever. This guards against
/// mistakes, not against somebody who may write to the directory and swaps the
/// file between the check and the opening. Every error names the path.
pub(crate) fn read_text_file(path: &Path, max_bytes: u64) -> io::Result<String> {
    let fail = |kind, reason: String| io::Error::new(kind, format!("{}: {reason}", path.display()));
    let io_fail = |e: io::Error| fail(e.kind(), e.to_string());

    if !std::fs::metadata(path).map_err(io_fail)?.is_file() {
        return Err(fail(io::ErrorKind::InvalidInput, "not a regular file".into()));
    }
    // Limit the read itself: the size on disk can change after a check.
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(max_bytes.saturating_add(1)).read_to_end(&mut bytes))
        .map_err(io_fail)?;
    if bytes.len() as u64 > max_bytes {
        return Err(fail(
            io::ErrorKind::InvalidData,
            format!("larger than the limit of {max_bytes} bytes"),
        ));
    }
    let text = String::from_utf8(bytes)
        .ok()
        .filter(|text| !text.contains('\0'))
        .ok_or_else(|| fail(io::ErrorKind::InvalidData, "not UTF-8 text".into()))?;
    Ok(match text.strip_prefix('\u{feff}') {
        Some(rest) => rest.to_string(),
        None => text,
    })
}

/// Parse YAML without quoting source lines in error messages (lines may hold
/// secrets such as API keys), using YAML 1.2 strict booleans and preserving
/// leading-zero scalars such as `"007"` as strings.
pub(crate) fn parse_yaml<T: serde::de::DeserializeOwned>(
    input: &str,
) -> std::result::Result<T, serde_saphyr::Error> {
    parse_yaml_with(input, serde_saphyr::DuplicateKeyPolicy::Error)
}

/// Same as [`parse_yaml`], using last-wins duplicate mapping keys to match
/// Python's `yaml.safe_load` when reading shared config files.
pub(crate) fn parse_yaml_last_wins<T: serde::de::DeserializeOwned>(
    input: &str,
) -> std::result::Result<T, serde_saphyr::Error> {
    parse_yaml_with(input, serde_saphyr::DuplicateKeyPolicy::LastWins)
}

fn parse_yaml_with<T: serde::de::DeserializeOwned>(
    input: &str,
    duplicate_keys: serde_saphyr::DuplicateKeyPolicy,
) -> std::result::Result<T, serde_saphyr::Error> {
    let mut options = serde_saphyr::Options::default();
    options.with_snippet = false;
    options.strict_booleans = true;
    options.leading_zero_numbers_as_strings = true;
    options.duplicate_keys = duplicate_keys;
    serde_saphyr::from_str_with_options(input, options)
}

/// Format a YAML parse error for end users without Rust API hints.
pub(crate) fn yaml_error_message(error: &serde_saphyr::Error) -> String {
    error
        .render_with_formatter(&serde_saphyr::UserMessageFormatter)
        .to_string()
}

/// A directory under the system temp dir that is removed when dropped.
#[cfg(test)]
pub(crate) struct TempDir(pub(crate) std::path::PathBuf);

#[cfg(test)]
impl TempDir {
    pub(crate) fn new() -> Self {
        let path = std::env::temp_dir().join(format!("praisonai-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    /// Write a file, creating its parent directories.
    pub(crate) fn write(&self, name: &str, content: impl AsRef<[u8]>) -> std::path::PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();
        path
    }
}

#[cfg(test)]
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unusable_files_are_refused_with_their_path() {
        let dir = TempDir::new();
        let cases = [
            (dir.0.join("missing.txt"), "missing.txt"),
            (dir.0.clone(), "not a regular file"),
            (dir.write("binary", b"ab\0cd"), "not UTF-8"),
            (dir.write("latin1", b"caf\xe9"), "not UTF-8"),
            (dir.write("big", "0123456789x"), "limit of 10 bytes"),
        ];
        for (path, expected) in cases {
            let error = read_text_file(&path, 10).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
            assert!(error.contains(&path.display().to_string()), "{error}");
        }
        let exact = dir.write("exact", "\u{feff}1234567");
        assert_eq!(read_text_file(&exact, 10).unwrap(), "1234567");
    }

    #[test]
    fn parse_yaml_hides_source_snippets_and_rejects_alias_bombs() {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Config {
            #[allow(dead_code)]
            name: String,
        }
        let err = parse_yaml::<Config>("name: ok\napi_key: super-secret-token\n")
            .err()
            .expect("unknown field must fail")
            .to_string();
        assert!(err.contains("api_key"), "{err}");
        assert!(!err.contains("super-secret-token"), "{err}");

        // Billion-laughs style alias expansion must be stopped by budget.
        let bomb = "a: &a [x, x, x, x, x, x, x, x, x, x]\n\
                    b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a, *a]\n\
                    c: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b, *b]\n\
                    d: &d [*c, *c, *c, *c, *c, *c, *c, *c, *c, *c]\n\
                    e: &e [*d, *d, *d, *d, *d, *d, *d, *d, *d, *d]\n\
                    f: &f [*e, *e, *e, *e, *e, *e, *e, *e, *e, *e]\n";
        assert!(parse_yaml::<serde_json::Value>(bomb).is_err());

        let wrapped = crate::Error::yaml("bad yaml");
        assert_eq!(wrapped.to_string(), "YAML error: bad yaml");

        // YAML 1.2 strict booleans: `y`/`no`/`on`/`off` stay strings (no Norway problem).
        let vals: serde_json::Value = parse_yaml("[y, n, yes, no, on, off, true, false]").unwrap();
        assert_eq!(
            vals,
            serde_json::json!(["y", "n", "yes", "no", "on", "off", true, false])
        );

        // Leading-zero scalars stay strings (matches YAML 1.2 / serde_yaml).
        let padded: serde_json::Value = parse_yaml("[007, 0755]").unwrap();
        assert_eq!(padded, serde_json::json!(["007", "0755"]));

        // User-facing formatter omits Rust API recommendations.
        let multi_err = parse_yaml::<serde_json::Value>("---\na: 1\n---\nb: 2\n").unwrap_err();
        let msg = yaml_error_message(&multi_err);
        assert!(!msg.contains("from_str_multiple"), "{msg}");

        // Shared config files match Python yaml.safe_load last-wins duplicate keys.
        let cfg: serde_json::Value = parse_yaml_last_wins("a: 1\na: 2\n").unwrap();
        assert_eq!(cfg, serde_json::json!({"a": 2}));
    }
}
