//! Procedural macros for PraisonAI
//!
//! This crate provides the `#[tool]` attribute macro for defining tools.
//!
//! # Example
//!
//! ```rust,ignore
//! use praisonai::{tool, Agent};
//!
//! #[tool(description = "Search the web for information")]
//! async fn search_web(query: String) -> String {
//!     format!("Results for: {}", query)
//! }
//!
//! // The macro keeps the function and adds a `SearchWebTool` struct.
//! let agent = Agent::new().tool(SearchWebTool).build()?;
//! ```

mod expand;
mod schema;

use proc_macro::TokenStream;

/// The `#[tool]` attribute macro for defining tools.
///
/// Turns a free function, `async` or not, into a tool that agents can use. The
/// function stays callable; the tool is a unit struct named after the tool:
/// `search_web` gives `SearchWebTool`, and `name = "find"` gives `FindTool`.
///
/// # Attributes
///
/// - `description`: What the tool does, for the model. Defaults to the doc comment.
/// - `name`: Override the tool name (defaults to the function name). 1 to 64
///   ASCII letters, digits, `_` or `-`.
/// - `crate`: Path of the `praisonai` crate, if it is renamed or re-exported.
///
/// # Parameters
///
/// Any type that implements `Deserialize`, plus `&str`, `&[T]` and `&T`.
/// `Option<T>` parameters may be left out by the model, all others are
/// required. A doc comment on a parameter becomes its description. The macro
/// cannot see inside your own types, so describe their fields there.
///
/// # Return values
///
/// Any type that implements `Serialize`, or a `Result` of one. `Err` is
/// reported to the model as a failed call.
///
/// A function that is not `async` runs on the async runtime's thread, so it
/// should not block for long.
///
/// # Example
///
/// ```rust,ignore
/// use praisonai::tool;
///
/// #[tool(description = "Search the web")]
/// async fn search(query: String) -> String {
///     format!("Results for: {}", query)
/// }
///
/// /// Search the internet
/// #[tool(name = "web_search")]
/// async fn my_search_fn(
///     /// What to look for
///     query: &str,
///     max_results: Option<u32>,
/// ) -> Result<Vec<String>, String> {
///     Ok(vec![format!("Result for: {query}, at most {max_results:?}")])
/// }
/// ```
#[proc_macro_attribute]
pub fn tool(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand::expand(attr.into(), item.into())
        .unwrap_or_else(|error| error.into_compile_error())
        .into()
}
