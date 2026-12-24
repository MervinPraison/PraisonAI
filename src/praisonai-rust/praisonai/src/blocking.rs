//! Running async code from the crate's synchronous functions.

use std::future::Future;
use std::sync::OnceLock;

use tokio::runtime::{Builder, Handle, Runtime};

use crate::error::{Error, Result};

/// Wait for `future` on a runtime that is kept for this purpose.
///
/// Inside an async runtime this is an error naming `instead`, the async
/// function to await: waiting there could stop the very tasks it waits for.
pub(crate) fn block_on<T>(instead: &str, future: impl Future<Output = Result<T>>) -> Result<T> {
    if Handle::try_current().is_ok() {
        return Err(Error::unsupported(format!(
            "a blocking call inside an async runtime; await {instead} instead"
        )));
    }
    static RUNTIME: OnceLock<std::io::Result<Runtime>> = OnceLock::new();
    let runtime = RUNTIME.get_or_init(|| {
        Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("praisonai-blocking")
            .enable_all()
            .build()
    });
    match runtime {
        Ok(runtime) => runtime.block_on(future),
        Err(e) => Err(Error::config(format!("could not start an async runtime: {e}"))),
    }
}
