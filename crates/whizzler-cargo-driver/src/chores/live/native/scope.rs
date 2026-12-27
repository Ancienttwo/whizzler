//! Per-call and per-task generation pinning for the native live-reload host.
//!
//! Embedded into the generated temporary host runtime (Rust 2021, `std`-only).
//! The parent runtime module supplies `struct Generation` and an atomic
//! `fn latest() -> std::sync::Arc<Generation>`.

use std::cell::Cell;
use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use super::{latest, Generation};

thread_local! {
    static ACTIVE: Cell<Option<Arc<Generation>>> = const { Cell::new(None) };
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
        let replaced = ACTIVE
            .try_with(|slot| slot.replace(previous))
            .ok()
            .flatten();
        drop(replaced);
    }
}

/// Pins the current generation (an active outer scope, or `latest()`) on this
/// thread for the duration of a synchronous call.
pub fn enter() -> Guard {
    let previous = ACTIVE
        .try_with(|slot| {
            let outer = slot.take();
            let pinned = outer.as_ref().map_or_else(latest, Arc::clone);
            slot.set(Some(pinned));
            outer
        })
        .ok()
        .flatten();
    Guard {
        previous,
        _not_send: PhantomData,
    }
}

/// Returns the generation pinned on the current thread, or `latest()` when no
/// scope is active.
pub(super) fn current() -> Arc<Generation> {
    ACTIVE
        .try_with(|slot| {
            let active = slot.take();
            let current = active.as_ref().map(Arc::clone);
            slot.set(active);
            current
        })
        .ok()
        .flatten()
        .unwrap_or_else(latest)
}

fn pin(generation: Arc<Generation>) -> Guard {
    let previous = ACTIVE
        .try_with(|slot| slot.replace(Some(generation)))
        .ok()
        .flatten();
    Guard {
        previous,
        _not_send: PhantomData,
    }
}

struct Scoped<F> {
    generation: Arc<Generation>,
    future: Option<Pin<Box<F>>>,
}

impl<F: Future> Future for Scoped<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let _guard = pin(Arc::clone(&this.generation));
        this.future
            .as_mut()
            .expect("scoped future polled after drop")
            .as_mut()
            .poll(cx)
    }
}

impl<F> Drop for Scoped<F> {
    fn drop(&mut self) {
        if let Some(future) = self.future.take() {
            let _guard = pin(Arc::clone(&self.generation));
            drop(future);
        }
    }
}

/// Captures the current generation once and restores it on the polling thread
/// only during each `poll` and when `f` is dropped.
pub fn scoped<F: Future>(f: F) -> impl Future<Output = F::Output> {
    Scoped {
        generation: current(),
        future: Some(Box::pin(f)),
    }
}
