//! The only connection is made by this process to its own live driver.
//! WZH1 hello = magic, pid (u32 LE), BLAKE3 of the compiled source.
//! Updates = u32 LE byte count, then verified WZIR. WZM1 uses WebAssembly instead. Zero restores native
//! code. A line reply acknowledges each install or rejection.

use std::io::{self, Read, Write};
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
const MAX_MODULE: usize = 8 * 1024 * 1024;

pub(crate) fn attach<P: Send + Sync + 'static>(
    socket: std::ffi::OsString,
    magic: &'static [u8; 4],
    hash: blake3::Hash,
    install: impl Fn(&Dispatch<P>, &[u8]) -> Result<(), &'static str> + Send + 'static,
) -> Option<Arc<Dispatch<P>>> {
    let mut stream = UnixStream::connect(socket).ok()?;
    let dispatch = Arc::new(Dispatch::<P>::default());
    let state = Arc::clone(&dispatch);
    std::thread::Builder::new()
        .name("whizzler-live".into())
        .spawn(move || {
            let result = serve(&mut stream, magic, hash, |bytes| install(&state, bytes));
            if let Err(error) = result
                && error.kind() != io::ErrorKind::UnexpectedEof
            {
                eprintln!("[whizzler live] disconnected ({error})");
            }
        })
        .ok()?;
    Some(dispatch)
}

pub(crate) fn serve(
    stream: &mut UnixStream,
    magic: &[u8; 4],
    hash: blake3::Hash,
    install: impl Fn(&[u8]) -> Result<(), &'static str>,
) -> io::Result<()> {
    stream.write_all(magic)?;
    stream.write_all(&std::process::id().to_le_bytes())?;
    stream.write_all(hash.as_bytes())?;
    loop {
        let mut len = [0; 4];
        stream.read_exact(&mut len)?;
        let len = u32::from_le_bytes(len) as usize;
        if len > MAX_MODULE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "oversized live module",
            ));
        }
        let mut buf = vec![0; len];
        stream.read_exact(&mut buf)?;
        match install(&buf) {
            Ok(()) => stream.write_all(b"OK\n")?,
            Err(reason) => writeln!(stream, "ERR {reason}")?,
        }
    }
}

pub(crate) struct Generation<P> {
    pub(crate) program: P,
    ran: AtomicBool,
}

pub(crate) struct Versions<P> {
    pub(crate) current: Option<Arc<Generation<P>>>,
    previous: Option<Arc<Generation<P>>>,
}

pub(crate) struct Dispatch<P>(pub(crate) RwLock<Versions<P>>);

impl<P> Default for Dispatch<P> {
    fn default() -> Self {
        Self(RwLock::new(Versions {
            current: None,
            previous: None,
        }))
    }
}

impl<P> Dispatch<P> {
    pub(crate) fn replace(&self, next: Option<P>) {
        let next = next.map(|program| {
            Arc::new(Generation {
                program,
                ran: AtomicBool::new(false),
            })
        });
        let mut versions = self.0.write().unwrap();
        // Several saves can arrive between calls. An untried edit must not
        // displace the last generation that actually returned a value.
        if next.is_none() {
            versions.previous = None;
        } else if versions
            .current
            .as_ref()
            .is_some_and(|v| v.ran.load(Ordering::Relaxed))
        {
            versions.previous = versions.current.take();
        }
        versions.current = next;
    }

    pub(crate) fn run<T>(&self, symbol: &str, evaluate: impl Fn(&P) -> Option<T>) -> Option<T> {
        // A failing old in-flight call cannot roll back a newer save. Keep at
        // most one previous version, and try it once before native fallback.
        for _ in 0..2 {
            let current = self.0.read().unwrap().current.clone()?;
            if let Ok(Some(value)) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                evaluate(&current.program)
            })) {
                current.ran.store(true, Ordering::Relaxed);
                return Some(value);
            }
            let mut versions = self.0.write().unwrap();
            if versions
                .current
                .as_ref()
                .is_some_and(|v| Arc::ptr_eq(v, &current))
            {
                versions.current = versions.previous.take();
                drop(versions);
                eprintln!("[whizzler live] {symbol} failed, rolled back the module");
            }
        }
        None
    }
}
