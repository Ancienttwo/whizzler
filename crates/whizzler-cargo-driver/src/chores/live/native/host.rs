//! Private development dependency shared by all instrumented workspace crates.
mod abi;
mod scope;
mod session;

pub use abi::Value;
use abi::{Output, Start, Task, WakeToken};
pub use scope::{enter, scoped};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::future::Future;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::pin::Pin;
use std::sync::{Arc, OnceLock, RwLock};
use std::task::{Context, Poll, Waker};

type Generation = BTreeMap<usize, Start>;
static ACTIVE: OnceLock<RwLock<Arc<Generation>>> = OnceLock::new();
fn slot() -> &'static RwLock<Arc<Generation>> {
    ACTIVE.get_or_init(Default::default)
}
fn latest() -> Arc<Generation> {
    slot().read().unwrap().clone()
}

#[cfg_attr(target_os = "linux", link(name = "dl"))]
extern "C" {
    fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(image: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

fn loader_error() {
    // Inspect this thread's most recent loader failure before another call.
    let error = unsafe { dlerror() };
    if !error.is_null() {
        let detail = unsafe { CStr::from_ptr(error) }.to_string_lossy();
        eprintln!("native library failed to load ({detail})");
    }
}

// The driver only links trusted local code into private, uniquely named images.
// Handles deliberately survive until process exit. Even rejected images may
// have registered destructors. The driver bounds both bytes and generations.
fn load(spec: &str) -> Option<Generation> {
    let (version, groups) = spec.split_once(' ')?;
    let version = version.parse::<usize>().ok()?;
    let mut entries = Generation::new();
    for (index, group) in groups.split_whitespace().enumerate() {
        let file = format!(
            "{}/v{version}_{index}.{}",
            session::DIR,
            std::env::consts::DLL_EXTENSION
        );
        let path = CString::new(file).ok()?;
        // NOW | LOCAL, plus FIRST on Darwin so dependencies cannot satisfy a lookup.
        let flags = if cfg!(target_os = "macos") { 0x106 } else { 2 };
        let image = unsafe { dlopen(path.as_ptr(), flags) };
        if image.is_null() {
            loader_error();
            return None;
        }
        for word in group.split(',') {
            let id = word.parse::<usize>().ok()?;
            let name = CString::new(format!("wz_{}_{id}", session::KEY)).ok()?;
            let ptr = unsafe { dlsym(image, name.as_ptr()) };
            if ptr.is_null() {
                loader_error();
                return None;
            }
            // SAFETY: only generated exports have this private session name.
            // Every one uses the identical Start declaration in abi.rs.
            let start = unsafe { std::mem::transmute::<*mut c_void, Start>(ptr) };
            if entries.insert(id, start).is_some() {
                return None;
            }
        }
    }
    Some(entries)
}

pub fn start() {
    let mut channel =
        UnixStream::connect(format!("{}/control", session::DIR)).expect("native reload socket");
    writeln!(channel, "{} {}", session::KEY, std::process::id()).unwrap();
    std::thread::Builder::new()
        .name("whizzler-native".into())
        .spawn(move || {
            if let Err(e) = listen(channel) {
                eprintln!("native reload disconnected ({e})");
            }
        })
        .expect("native reload listener");
}
fn listen(channel: UnixStream) -> io::Result<()> {
    let mut input = BufReader::new(channel);
    loop {
        let mut message = String::new();
        if input.read_line(&mut message)? == 0 {
            return Ok(());
        }
        let Some(table) = load(&message) else {
            input.get_mut().write_all(b"!")?;
            continue;
        };
        // A second snapshot check after loading keeps a superseded save
        // out of the active slot. A disconnect never commits a candidate.
        input.get_mut().write_all(b"?")?;
        let mut commit = String::new();
        if input.read_line(&mut commit)? == 0 {
            return Ok(());
        }
        if commit == "+\n" {
            *slot().write().unwrap() = Arc::new(table);
        }
        input.get_mut().write_all(b".")?;
    }
}

unsafe extern "C" fn wake(ptr: *const c_void) {
    // A retained guest waker owns this host allocation until release.
    let _ = std::panic::catch_unwind(|| unsafe { &*ptr.cast::<Waker>() }.wake_by_ref())
        .map_err(std::mem::forget);
}
unsafe extern "C" fn release(ptr: *const c_void) {
    let _ =
        std::panic::catch_unwind(|| drop(unsafe { Box::from_raw(ptr.cast_mut().cast::<Waker>()) }))
            .map_err(std::mem::forget);
}
unsafe extern "C" fn receive(target: *mut c_void, data: *const u8, len: usize) {
    // SAFETY: Output is only used synchronously within the corresponding poll.
    unsafe { *target.cast::<Vec<u8>>() = std::slice::from_raw_parts(data, len).to_vec() }
}

pub struct Entry(Start);

pub fn lookup(id: usize) -> Option<Entry> {
    scope::current().get(&id).copied().map(Entry)
}

impl Entry {
    fn begin(self, bytes: Vec<u8>) -> Pending {
        // The generated Start shim copies all input before returning.
        Pending(unsafe { (self.0)(bytes.as_ptr(), bytes.len()) })
    }
    pub fn call<T: Value>(self, bytes: Vec<u8>) -> T {
        let mut task = self.begin(bytes);
        let Poll::Ready(result) = Pin::new(&mut task).poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("synchronous native function suspended")
        };
        decode(result)
    }
    pub async fn run<T: Value>(self, bytes: Vec<u8>) -> T {
        decode(self.begin(bytes).await)
    }
}
fn decode<T: Value>(result: Vec<u8>) -> T {
    let mut bytes = result.as_slice();
    let output = T::get(&mut bytes);
    assert!(bytes.is_empty(), "unexpected native result data");
    output
}

struct Pending(Task);
// SAFETY: guest::start requires a Send future. It owns everything it borrows,
// is pinned in the creating image, and can only be polled through &mut.
unsafe impl Send for Pending {}
impl Future for Pending {
    type Output = Vec<u8>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Vec<u8>> {
        let token = WakeToken {
            data: Box::into_raw(Box::new(cx.waker().clone())).cast(),
            wake,
            release,
        };
        let mut out = Vec::new();
        let target = Output {
            target: std::ptr::from_mut(&mut out).cast(),
            send: receive,
        };
        // SAFETY: this unique task uses the matching poll and free functions.
        match unsafe { (self.0.poll)(self.0.data, token, target) } {
            0 => Poll::Pending,
            1 => Poll::Ready(out),
            _ => panic!("reloaded native function panicked"),
        }
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        unsafe { (self.0.free)(self.0.data) }
    }
}
