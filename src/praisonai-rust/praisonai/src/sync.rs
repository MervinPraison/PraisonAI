//! Helpers for code that calls back into code it does not control.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Read a lock, ignoring poisoning: one panic must not disable every later
/// user of the data.
pub(crate) fn read<T: ?Sized>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(PoisonError::into_inner)
}

/// Write to a lock, ignoring poisoning. See [`read`].
pub(crate) fn write<T: ?Sized>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(PoisonError::into_inner)
}

/// Call foreign code and turn a panic into an error. (A build with
/// `panic = "abort"` still ends the process.)
pub(crate) fn catch_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|payload| {
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
        format!("it panicked: {}", message.unwrap_or("no message"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_neither_spreads_nor_locks_out_later_users() {
        let lock = RwLock::new(1);
        let error = catch_panic(|| {
            let _guard = lock.write();
            panic!("bug {}", 7);
        });
        assert_eq!(error, Err::<(), _>("it panicked: bug 7".to_string()));
        assert!(lock.is_poisoned());
        *write(&lock) += 1;
        assert_eq!(*read(&lock), 2);
    }
}
