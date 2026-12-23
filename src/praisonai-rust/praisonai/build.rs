//! Used in the workspace only: `exclude` in Cargo.toml keeps this file out of
//! the published package, so users of the crate run no build script.
//!
//! README.md and AGENTS.md lie outside this package. The cfg tells `lib.rs` that
//! they are there, so that their examples are tested here, and that the doc
//! tests of an unpacked package compile without them.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-cfg=in_workspace");
}
