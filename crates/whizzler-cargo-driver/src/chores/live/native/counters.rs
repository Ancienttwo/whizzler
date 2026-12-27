//! Linked once per native image. Every local dependency sees this same table.
use std::fmt;
use std::ops::Deref;
use std::sync::OnceLock;
use std::sync::atomic::AtomicUsize;

static TABLE: OnceLock<Box<[&'static AtomicUsize]>> = OnceLock::new();

// The generated declaration retains the visibility and module of the original
// static. Dereferencing gives Rust's own atomic operations and ordering rules.
pub struct Counter(usize);

impl Counter {
    pub const fn new(index: usize) -> Self {
        Self(index)
    }
}

impl Deref for Counter {
    type Target = AtomicUsize;

    fn deref(&self) -> &AtomicUsize {
        TABLE.get().expect("unbound native counters")[self.0]
    }
}

impl fmt::Debug for Counter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

/// # Safety
/// The array must be readable for len entries during this call. Each valid
/// entry must come from AtomicUsize::as_ptr on an immutable host static and
/// remain exclusively accessible via same-size atomic operations.
pub unsafe fn bind<const COUNT: usize>(ptrs: *const *mut usize, len: usize) -> bool {
    if len != COUNT || ptrs.is_null() || !ptrs.is_aligned() || TABLE.get().is_some() {
        return false;
    }
    let mut table = Vec::new();
    if table.try_reserve_exact(len).is_err() {
        return false;
    }
    // SAFETY: the generated count bounds the host array. No borrow of the
    // array escapes. Only the process-lifetime atomic views are retained.
    for &ptr in unsafe { std::slice::from_raw_parts(ptrs, len) } {
        if ptr.is_null() || !ptr.cast::<AtomicUsize>().is_aligned() {
            return false;
        }
        // SAFETY: the host supplies permanent, aligned atomic storage above.
        table.push(unsafe { AtomicUsize::from_ptr(ptr) });
    }
    TABLE.set(table.into_boxed_slice()).is_ok()
}
