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
}
