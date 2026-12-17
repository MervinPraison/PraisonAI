fn main() {
    println!("cargo:rerun-if-changed=tauri.conf.json");
    let version = read_tauri_version().unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    println!("cargo:rustc-env=PRAISONAI_DESKTOP_VERSION={version}");
    tauri_build::build()
}

fn read_tauri_version() -> Option<String> {
    let text = std::fs::read_to_string("tauri.conf.json").ok()?;
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    value
        .get("version")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}
