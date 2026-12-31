//! Guardrail ensuring Tauri desktop installers never package engine test suites,
//! e2e scripts, or bytecode caches while still shipping every runtime engine file.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;

fn rfc7396_merge(target: &Value, patch: &Value) -> Value {
    let Some(patch_obj) = patch.as_object() else {
        return patch.clone();
    };
    let mut base = target.as_object().cloned().unwrap_or_default();
    for (k, v) in patch_obj {
        if v.is_null() {
            base.remove(k);
        } else {
            let merged = match base.get(k) {
                Some(existing) => rfc7396_merge(existing, v),
                None => rfc7396_merge(&Value::Null, v),
            };
            base.insert(k.clone(), merged);
        }
    }
    Value::Object(base)
}

fn walk_files(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_dir() {
        let mut entries: Vec<_> = fs::read_dir(path)
            .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()))
            .map(|e| e.unwrap().path())
            .collect();
        entries.sort();
        for entry in entries {
            walk_files(&entry, out);
        }
    } else {
        out.push(path.to_path_buf());
    }
}

fn is_excluded_from_bundle(rel_unix: &str) -> bool {
    let lower = rel_unix.to_ascii_lowercase();
    let segments: Vec<&str> = lower.split('/').collect();
    if segments.iter().take(segments.len().saturating_sub(1)).any(|s| {
        matches!(*s, "test" | "tests" | "__pycache__" | ".pytest_cache" | "media-output")
    }) {
        return true;
    }
    let file = segments.last().copied().unwrap_or("");
    file.starts_with("test_")
        || file.starts_with("e2e_")
        || file.starts_with("verify_")
        || file.ends_with("_test.py")
        || file.ends_with(".pyc")
        || file.contains(".test.")
        || file.contains(".spec.")
        || file == "knowledge.db"
}

fn resolve_resources(manifest_dir: &Path, conf: &Value) -> BTreeSet<String> {
    let map = conf
        .get("bundle")
        .and_then(|b| b.get("resources"))
        .and_then(Value::as_object)
        .expect("bundle.resources must be a JSON object map");

    assert!(
        !map.contains_key("../engine"),
        "bundle.resources must not map the whole '../engine' directory"
    );

    let mut resolved = BTreeSet::new();
    for (src, dest_val) in map {
        let dest = dest_val
            .as_str()
            .unwrap_or_else(|| panic!("resource target for {src} must be a string"));
        assert!(!src.contains('*'), "unexpected wildcard pattern in bundle.resources: {src}");
        let abs = manifest_dir.join(src);
        assert!(abs.exists(), "declared bundle resource does not exist: {}", abs.display());
        if abs.is_dir() {
            let mut files = Vec::new();
            walk_files(&abs, &mut files);
            for file in files {
                let rel = file.strip_prefix(&abs).unwrap();
                let target = Path::new(dest).join(rel);
                resolved.insert(target.to_string_lossy().replace('\\', "/"));
            }
        } else {
            resolved.insert(dest.replace('\\', "/"));
        }
    }
    resolved
}

#[test]
fn desktop_installers_exclude_tests_and_keep_runtime_engine_files() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let engine_dir = manifest_dir.join("../engine");

    let base: Value = serde_json::from_str(include_str!("../tauri.conf.json"))
        .expect("tauri.conf.json must parse");
    let macos: Value = serde_json::from_str(include_str!("../tauri.macos.conf.json"))
        .expect("tauri.macos.conf.json must parse");
    let windows: Value = serde_json::from_str(include_str!("../tauri.windows.conf.json"))
        .expect("tauri.windows.conf.json must parse");

    let mut disk_engine_files = Vec::new();
    walk_files(&engine_dir, &mut disk_engine_files);
    let expected_runtime: BTreeSet<String> = disk_engine_files
        .iter()
        .map(|p| {
            let rel = p.strip_prefix(&engine_dir).unwrap();
            format!("engine/{}", rel.to_string_lossy().replace('\\', "/"))
        })
        .filter(|rel| !is_excluded_from_bundle(rel) && rel != "engine/desktop_version.txt")
        .collect();

    for required in [
        "engine/server.py",
        "engine/cli.py",
        "engine/client.py",
        "engine/floors.json",
    ] {
        assert!(
            expected_runtime.contains(required),
            "expected runtime file missing on disk: {required}"
        );
    }

    for (platform, merged) in [
        ("base/linux", base.clone()),
        ("macos", rfc7396_merge(&base, &macos)),
        ("windows", rfc7396_merge(&base, &windows)),
    ] {
        let resolved = resolve_resources(manifest_dir, &merged);
        let leaked: Vec<&String> = resolved
            .iter()
            .filter(|rel| is_excluded_from_bundle(rel))
            .collect();
        assert!(
            leaked.is_empty(),
            "{platform} bundle.resources leaked test/dev files: {leaked:?}"
        );
        for runtime in &expected_runtime {
            assert!(
                resolved.contains(runtime),
                "{platform} bundle.resources is missing runtime file: {runtime}"
            );
        }
        if platform == "windows" {
            assert!(
                resolved.contains("bin/praisonai-desktop.cmd"),
                "windows merged bundle.resources must include bin/praisonai-desktop.cmd"
            );
        }
    }
}
