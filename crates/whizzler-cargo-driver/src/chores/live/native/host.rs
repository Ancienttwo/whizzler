//! Private development dependency shared by all instrumented workspace crates.
mod abi;
mod loader;
pub mod migration;
mod scope;
mod session;

pub use abi::Value;
use abi::{Output, Start, Task, WakeToken};
pub use scope::{deferred, enter, event, job, scoped};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::future::Future;
use std::io::{self, BufRead, BufReader, Write};
#[cfg(windows)]
use std::net::TcpStream as ControlStream;
#[cfg(unix)]
use std::os::unix::net::UnixStream as ControlStream;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, OnceLock, RwLock};
use std::task::{Context, Poll, Waker};

// Only referenced in an unreachable branch of a generated async block to
// preserve the return-type inference context provided by the original fn.
#[doc(hidden)]
pub fn return_type<T>() -> T {
    unreachable!()
}

type Generation = BTreeMap<usize, Start>;
static ACTIVE: OnceLock<RwLock<Arc<Generation>>> = OnceLock::new();
fn slot() -> &'static RwLock<Arc<Generation>> {
    ACTIVE.get_or_init(Default::default)
}
fn latest() -> Arc<Generation> {
    slot().read().unwrap().clone()
}

// The driver only links trusted local code into private, uniquely named images.
// Prepare the entire table off to the side. Neither symbol lookup nor static
// binding needs the publication lock or can change the previous generation.
fn load(spec: &str, counters: &[*mut usize]) -> Option<Generation> {
    static SEEN: AtomicUsize = AtomicUsize::new(0);
    let (version, groups) = loader::request(spec, session::SLOTS)?;
    if version <= SEEN.fetch_max(version, std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    let mut entries = Generation::new();
    let mut bindings = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let image = loader::Image::open(loader::image_filename(session::DIR, version, index))?;
        if !counters.is_empty() {
            let ptr = image.symbol(format!("wz_{}_bind", session::KEY))?;
            // SAFETY: the session-specific export has the generated Bind ABI.
            bindings.push(unsafe { std::mem::transmute::<*mut c_void, abi::Bind>(ptr) });
        }
        for &id in group {
            let ptr = image.symbol(format!("wz_{}_{id}", session::KEY))?;
            // SAFETY: only generated exports have this private session name.
            // Every one uses the identical Start declaration in abi.rs.
            let start = unsafe { std::mem::transmute::<*mut c_void, Start>(ptr) };
            entries.insert(id, start);
        }
    }
    for bind in bindings {
        // SAFETY: the listener holds the array and each word belongs to a static
        // AtomicUsize in this process. Binding never executes user code.
        if !unsafe { bind(counters.as_ptr(), counters.len()) } {
            eprintln!("native library rejected the counter bindings");
            return None;
        }
    }
    Some(entries)
}

pub fn start() {
    start_with_counters(|_| {});
}

// Keep the concrete type until Rust has inferred T. A parameter of type
// &AtomicUsize would accept a user-defined type via a Deref coercion.
pub struct Statics(Vec<Option<&'static dyn std::any::Any>>);

impl Statics {
    pub fn add<T: 'static>(&mut self, id: usize, value: &'static T) {
        assert!(
            self.0[id].replace(value).is_none(),
            "duplicate native static {id}"
        );
    }
}

pub fn start_with_counters(collect: fn(&mut Statics)) {
    let mut slots = Statics(vec![None; session::STATICS]);
    collect(&mut slots);
    let mut mask = Vec::with_capacity(session::STATICS);
    let counters: Vec<_> = slots
        .0
        .into_iter()
        .filter_map(|slot| {
            let counter = slot
                .expect("missing native static")
                .downcast_ref::<AtomicUsize>();
            mask.push(u8::from(counter.is_some()));
            counter
        })
        .collect();
    let mut hello = format!("{} {}\n", session::KEY, std::process::id()).into_bytes();
    hello.extend_from_slice(&mask);
    let channel = match connect(&hello) {
        Ok(channel) => channel,
        Err(error) => {
            // Only the already released, still-unpatched original may run
            // after a startup timeout. Never bypass a replacement's grant.
            if std::fs::read(Path::new(session::DIR).join("expired"))
                .is_ok_and(|original| original == hello)
            {
                eprintln!("native reload unavailable after startup timeout");
                return;
            }
            eprintln!("native attachment failed ({error})");
            std::process::exit(1);
        }
    };
    std::thread::Builder::new()
        .name("whizzler-native".into())
        .spawn(move || {
            let words: Vec<_> = counters.iter().map(|c| c.as_ptr()).collect();
            if let Err(e) = listen(channel, &words) {
                eprintln!("native reload disconnected ({e})");
            }
        })
        .expect("native reload listener");
}
fn connect(hello: &[u8]) -> io::Result<ControlStream> {
    let endpoint = Path::new(session::DIR).join("control");
    #[cfg(unix)]
    let mut channel = ControlStream::connect(&endpoint)?;
    #[cfg(windows)]
    let mut channel = {
        let raw = std::fs::read_to_string(&endpoint)?;
        let mut lines = raw.lines();
        let addr_str = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing control address"))?;
        let token = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing control token"))?;
        let addr: std::net::SocketAddr = addr_str
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid control address"))?;
        if !addr.ip().is_loopback() || addr.port() == 0 || token.len() != 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid control endpoint",
            ));
        }
        let mut stream = ControlStream::connect(addr)?;
        let _ = stream.set_nodelay(true);
        stream.write_all(format!("{token}\n").as_bytes())?;
        stream.flush()?;
        stream
    };
    channel.write_all(hello)?;
    channel.flush()?;
    // Stay out of main and stdin until the driver has checked the approved
    // inputs and, for a replacement, retired the previous application.
    let mut allow = [0];
    std::io::Read::read_exact(&mut channel, &mut allow)?;
    if allow != [b'+'] {
        return Err(io::Error::other("native launch declined"));
    }
    Ok(channel)
}
fn listen(channel: ControlStream, counters: &[*mut usize]) -> io::Result<()> {
    let mut input = BufReader::new(channel);
    let mut publication = migration::Publication::default();
    loop {
        let mut message = String::new();
        if input.read_line(&mut message)? == 0 {
            return Ok(());
        }
        let Some(staged) = migration::stage(&message, |spec| load(spec, counters)) else {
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
            if let Err(reason) = publication.publish(staged) {
                input.get_mut().write_all(&[reason])?;
                continue;
            }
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

pub struct Entry(Start, Arc<Generation>);

pub fn lookup(id: usize) -> Option<Entry> {
    let table = scope::current();
    Some(Entry(*table.get(&id)?, table))
}

impl Entry {
    fn begin(self, bytes: Vec<u8>) -> Pending {
        // The generated Start shim copies all input before returning.
        Pending(unsafe { (self.0)(bytes.as_ptr(), bytes.len()) }, self.1)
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

struct Pending(Task, Arc<Generation>);
// SAFETY: guest::start requires a Send future. It owns everything it borrows,
// is pinned in the creating image, and can only be polled through &mut.
unsafe impl Send for Pending {}
impl Future for Pending {
    type Output = Vec<u8>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Vec<u8>> {
        let _guard = scope::pin(self.1.clone());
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
        let _guard = scope::pin(self.1.clone());
        unsafe { (self.0.free)(self.0.data) }
    }
}
