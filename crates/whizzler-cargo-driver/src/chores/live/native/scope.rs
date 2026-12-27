//! Per-call and per-task generation pinning for the native live-reload host.
//!
//! Embedded into the generated temporary host runtime (Rust 2021, `std`-only).
//! The parent runtime module supplies `struct Generation` and an atomic
//! `fn latest() -> std::sync::Arc<Generation>`.

use std::cell::Cell;
use std::future::Future;
use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use super::{Generation, latest};

thread_local! {
    // The stack of guards owns this slot's value and empties it on exit.
    // Suppress a redundant TLS destructor so calls from other TLS destructors
    // can still get a real pin (a silent fallback to latest would mix versions).
    static ACTIVE: ManuallyDrop<Cell<Option<Arc<Generation>>>> =
        const { ManuallyDrop::new(Cell::new(None)) };
}

/// Restores the thread's previously active generation when dropped.
///
/// `!Send` and `!Sync` so a guard is always dropped on the thread whose
/// thread-local slot it entered.
#[must_use = "the pinned generation is released when the guard is dropped"]
pub struct Guard {
    previous: Option<Arc<Generation>>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        // Drop any replaced `Arc<Generation>` only after TLS is restored so
        // its `Drop` implementation cannot observe stale thread-local state.
        drop(ACTIVE.with(|slot| slot.replace(previous)));
    }
}

/// Pins the active outer scope or the latest version for a new call.
pub fn enter() -> Guard {
    pin(current())
}

/// A service may itself have been launched by an older action.
pub fn event() -> Guard {
    pin(latest())
}

pub(super) fn current() -> Arc<Generation> {
    ACTIVE
        .with(|slot| {
            let active = slot.take();
            let current = active.as_ref().map(Arc::clone);
            slot.set(active);
            current
        })
        .unwrap_or_else(latest)
}

pub(super) fn pin(generation: Arc<Generation>) -> Guard {
    Guard {
        previous: ACTIVE.with(|slot| slot.replace(Some(generation))),
        _not_send: PhantomData,
    }
}

pub struct Scoped<F> {
    generation: Arc<Generation>,
    inner: Option<F>,
}

impl<F: Future> Future for Scoped<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let _guard = pin(Arc::clone(&self.generation));
        // SAFETY: inner is private, is never moved out of a pinned Scoped
        // and is dropped in place under the same generation below.
        let inner = unsafe { self.map_unchecked_mut(|this| &mut this.inner) };
        inner.as_pin_mut().expect("scoped future missing").poll(cx)
    }
}

impl<F> Drop for Scoped<F> {
    fn drop(&mut self) {
        let _guard = pin(Arc::clone(&self.generation));
        // Assignment drops the old value in place even when it is !Unpin.
        self.inner = None;
    }
}

/// Captures the current generation once and restores it on the polling thread
/// only during each `poll` and when `f` is dropped.
pub fn scoped<F: Future>(f: F) -> Scoped<F> {
    Scoped {
        generation: current(),
        inner: Some(f),
    }
}

/// Submission is the action boundary for a one-shot worker. Keep the pin
/// through execution, or through capture destruction if submission fails.
pub fn job<F: FnOnce() -> T, T>(work: F) -> impl FnOnce() -> T {
    let mut captured = Scoped {
        generation: current(),
        inner: Some(work),
    };
    move || {
        let _guard = pin(Arc::clone(&captured.generation));
        let work = captured.inner.take().unwrap();
        work()
    }
}

/// An independently created future starts a new action on its first poll.
pub async fn deferred<F: Future>(f: F) -> F::Output {
    scoped(f).await
}
