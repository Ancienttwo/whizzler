//! A plain Rust binary without special dependencies or entry points.
use std::{
    future::{Future, poll_fn},
    io::stdin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Context, Poll, Wake, Waker},
};

fn title(name: &str) -> String {
    format!("A-{}", labels::decorate(name))
}

fn list(items: &[String], index: &usize) -> Result<(Vec<String>, Option<char>), String> {
    let item = items.get(*index).ok_or_else(|| String::from("missing"))?;
    Ok((items.to_vec(), item.chars().next()))
}

async fn delayed(name: String) -> String {
    let first = title(&name);
    let mut saved: Option<Waker> = None;
    poll_fn(move |cx| {
        if let Some(waker) = saved.take() {
            // This waker came from the first poll on a different thread.
            waker.wake();
            Poll::Ready(())
        } else {
            saved = Some(cx.waker().clone());
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await;
    format!("{first}/{}", title(&name))
}

struct Note(String);

// The note belongs to the host. This caller has to observe the same
// version after resumption, even when the nested task runs in a library.
async fn read_note(note: Note) -> String {
    let before = title(&note.0);
    let message = delayed(note.0.clone()).await;
    assert_eq!(title(&note.0), before);
    message
}

struct Signal(AtomicUsize);
impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

fn main() {
    assert_eq!(std::env::args().nth(1).as_deref(), Some("notebook"));
    let saved: fn(&str) -> String = labels::decorate;
    let mut state = String::from("hello");
    let mut count = 0;
    let mut callback: Box<dyn FnMut(&str) -> String> = Box::new(move |s| {
        count += 1;
        assert_eq!(labels::CALLS.fetch_add(1, Ordering::Relaxed), count - 1);
        format!("{count}:{}", saved(s))
    });
    let mut active = None;
    for line in stdin().lines() {
        let mut status = String::from("-");
        match line.unwrap().as_str() {
            "pending" => {
                let signal = Arc::new(Signal(AtomicUsize::new(0)));
                let waker = Waker::from(signal.clone());
                let mut future = Box::pin(read_note(Note(state.clone())));
                assert!(
                    future
                        .as_mut()
                        .poll(&mut Context::from_waker(&waker))
                        .is_pending()
                );
                assert_eq!(signal.0.load(Ordering::Relaxed), 1);
                active = Some((future, signal));
            }
            "resume" => {
                let (mut future, signal) = active.take().unwrap();
                status = std::thread::spawn(move || {
                    let mut cx = Context::from_waker(Waker::noop());
                    match future.as_mut().poll(&mut cx) {
                        Poll::Ready(value) => value,
                        Poll::Pending => panic!("unexpected second suspension"),
                    }
                })
                .join()
                .unwrap();
                assert_eq!(signal.0.load(Ordering::Relaxed), 2);
                assert_eq!(Arc::strong_count(&signal), 1);
            }
            "cancel" => {
                let (future, signal) = active.take().unwrap();
                drop(future);
                assert_eq!(Arc::strong_count(&signal), 1);
            }
            "list" => {
                let input = [String::from("é"), String::from("☀")];
                let (items, initial) = list(&input, &0).unwrap();
                status = format!("{}:{}", items.join(","), initial.unwrap());
            }
            "show" => (),
            _ => panic!(),
        }
        println!(
            "frame {} {:p} {} {} {status}",
            std::process::id(),
            state.as_ptr(),
            callback(&state),
            title(&state)
        );
        state.make_ascii_uppercase();
    }
}
