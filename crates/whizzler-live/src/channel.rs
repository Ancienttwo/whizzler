//! Cross-platform live-reload IPC channel.
//!
//! The only connection is made by the running process to its own live driver:
//! - On Unix (`#[cfg(unix)]`), uses a local Unix domain socket at `WHIZZLER_LIVE_SOCKET`.
//! - On Windows (`#[cfg(windows)]`), binds a loopback TCP listener (`127.0.0.1:0`), writes
//!   `127.0.0.1:<port>\n<64-hex-token>\n` atomically to the endpoint file at
//!   `WHIZZLER_LIVE_SOCKET`, and verifies the `<token>\n` handshake in constant time on
//!   every accepted connection before framing messages.
//!
//! WZH1 hello = magic, pid (u32 LE), BLAKE3 of the compiled source.
//! Updates = u32 LE byte count, then verified WZIR. WZM1 uses WebAssembly instead. Zero restores native
//! code. A line reply acknowledges each install or rejection.

use std::io::{self, Read, Write};
use std::net::Shutdown;
#[cfg(windows)]
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(windows)]
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, RwLock};
use std::time::Duration;

const MAX_MODULE: usize = 8 * 1024 * 1024;
#[cfg(windows)]
const TOKEN_BYTES: usize = 32;
#[cfg(windows)]
const TOKEN_HEX_LEN: usize = TOKEN_BYTES * 2;
#[cfg(windows)]
const MAX_ENDPOINT_FILE_BYTES: u64 = 512;
#[cfg(windows)]
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
#[cfg(windows)]
const AUTH_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(2);

/// Cross-platform server listener for `whizzler-live` sessions.
///
/// On Unix, binds a Unix domain socket at `path`. On Windows, binds an ephemeral
/// loopback TCP socket (`127.0.0.1:0`) and atomically writes `127.0.0.1:<port>\n<64-hex-token>\n`
/// to `path`. Dropping the listener removes the socket/endpoint file at `path`.
pub struct LiveListener {
    #[cfg(unix)]
    inner: UnixListener,
    #[cfg(windows)]
    inner: TcpListener,
    #[cfg(windows)]
    token: String,
    path: PathBuf,
}

impl LiveListener {
    /// Binds a live IPC listener and publishes its endpoint at `path`.
    pub fn bind(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        #[cfg(unix)]
        {
            let inner = UnixListener::bind(&path)?;
            Ok(Self { inner, path })
        }
        #[cfg(windows)]
        {
            let inner = TcpListener::bind("127.0.0.1:0")?;
            let port = inner.local_addr()?.port();
            let token = generate_token_hex()?;
            write_endpoint_atomically(&path, port, &token)?;
            Ok(Self { inner, token, path })
        }
    }

    /// Accepts the next authenticated client stream.
    ///
    /// On Windows, reads and constant-time-verifies `<64-hex-token>\n` under a bounded
    /// read timeout before returning the framed stream, rejecting unauthenticated peers
    /// with `ErrorKind::PermissionDenied`.
    pub fn accept(&self) -> io::Result<LiveStream> {
        #[cfg(unix)]
        {
            let (inner, _) = self.inner.accept()?;
            Ok(LiveStream { inner })
        }
        #[cfg(windows)]
        {
            let (mut inner, _) = self.inner.accept()?;
            let _ = inner.set_nodelay(true);
            inner.set_nonblocking(false)?;
            inner.set_read_timeout(Some(AUTH_HANDSHAKE_TIMEOUT))?;
            let mut buf = [0u8; TOKEN_HEX_LEN + 1];
            if let Err(err) = inner.read_exact(&mut buf) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    format!("live IPC handshake failed: {err}"),
                ));
            }
            let token_ok = constant_time_eq(&buf[..TOKEN_HEX_LEN], self.token.as_bytes());
            if !token_ok || buf[TOKEN_HEX_LEN] != b'\n' {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "live IPC authentication token mismatch",
                ));
            }
            inner.set_read_timeout(None)?;
            Ok(LiveStream { inner })
        }
    }

    /// Moves the underlying listener into or out of nonblocking mode.
    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.inner.set_nonblocking(nonblocking)
    }

    /// Returns the socket or endpoint descriptor path managed by this listener.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the bound loopback socket address on Windows.
    #[cfg(windows)]
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }
}

impl Drop for LiveListener {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Cross-platform bidirectional byte stream for `whizzler-live` IPC.
pub struct LiveStream {
    #[cfg(unix)]
    inner: UnixStream,
    #[cfg(windows)]
    inner: TcpStream,
}

impl LiveStream {
    /// Connects to a live IPC endpoint at `path`.
    ///
    /// On Unix, connects to the Unix domain socket at `path`. On Windows, reads
    /// `127.0.0.1:<port>\n<64-hex-token>\n` from `path`, connects to the loopback TCP
    /// listener, and sends `<token>\n` before returning.
    pub fn connect(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        #[cfg(unix)]
        {
            let inner = UnixStream::connect(path)?;
            Ok(Self { inner })
        }
        #[cfg(windows)]
        {
            let meta = std::fs::symlink_metadata(path)?;
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "live endpoint is not a regular file",
                ));
            }
            let mut raw = Vec::new();
            std::fs::File::open(path)?
                .take(MAX_ENDPOINT_FILE_BYTES + 1)
                .read_to_end(&mut raw)?;
            if raw.len() as u64 > MAX_ENDPOINT_FILE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "live endpoint file is too large",
                ));
            }
            let (addr, token) = parse_endpoint(&raw)?;
            let mut inner = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)?;
            let _ = inner.set_nodelay(true);
            inner.set_write_timeout(Some(AUTH_HANDSHAKE_TIMEOUT))?;
            let mut handshake = Vec::with_capacity(TOKEN_HEX_LEN + 1);
            handshake.extend_from_slice(token.as_bytes());
            handshake.push(b'\n');
            inner.write_all(&handshake)?;
            inner.flush()?;
            inner.set_write_timeout(None)?;
            Ok(Self { inner })
        }
    }

    /// Creates a connected in-process pair of streams for testing.
    pub fn pair() -> io::Result<(Self, Self)> {
        #[cfg(unix)]
        {
            let (a, b) = UnixStream::pair()?;
            Ok((Self { inner: a }, Self { inner: b }))
        }
        #[cfg(windows)]
        {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let addr = listener.local_addr()?;
            let handle = std::thread::spawn(move || TcpStream::connect(addr));
            let (server, _) = listener.accept()?;
            let client = handle
                .join()
                .map_err(|_| io::Error::other("loopback stream pair connect panicked"))??;
            let _ = server.set_nodelay(true);
            let _ = client.set_nodelay(true);
            Ok((Self { inner: server }, Self { inner: client }))
        }
    }

    /// Moves this stream into or out of nonblocking mode.
    pub fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.inner.set_nonblocking(nonblocking)
    }

    /// Sets the read timeout for this stream.
    pub fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_read_timeout(dur)
    }

    /// Sets the write timeout for this stream.
    pub fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_write_timeout(dur)
    }

    /// Creates a new independently owned handle to the underlying socket.
    pub fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            inner: self.inner.try_clone()?,
        })
    }

    /// Shuts down the read, write, or both halves of this stream.
    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        self.inner.shutdown(how)
    }
}

impl Read for LiveStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Read for &LiveStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        (&self.inner).read(buf)
    }
}

impl Write for LiveStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl Write for &LiveStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        (&self.inner).write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&self.inner).flush()
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn generate_token_hex() -> io::Result<String> {
    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    #[link(name = "bcrypt")]
    unsafe extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut core::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }
    let mut raw = [0u8; TOKEN_BYTES];
    // SAFETY: `raw` is valid for 32 writable bytes; a null algorithm handle is valid
    // when `BCRYPT_USE_SYSTEM_PREFERRED_RNG` is set.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            raw.as_mut_ptr(),
            raw.len() as u32,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status != 0 {
        return Err(io::Error::other(format!(
            "BCryptGenRandom failed with NTSTATUS 0x{:08x}",
            status as u32
        )));
    }
    Ok(encode_hex(&raw))
}

#[cfg(windows)]
fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(windows)]
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    std::hint::black_box(diff) == 0
}

#[cfg(windows)]
fn write_endpoint_atomically(path: &Path, port: u16, token: &str) -> io::Result<()> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    if let Ok(meta) = std::fs::symlink_metadata(path)
        && (meta.file_type().is_symlink() || meta.is_dir())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "live endpoint path must not be a symlink or directory",
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let leaf = path.file_name().and_then(|n| n.to_str()).unwrap_or("live");
    let tmp = parent.join(format!(
        ".{leaf}.{}.{}.tmp",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let content = format!("127.0.0.1:{port}\n{token}\n");
    let res = (|| -> io::Result<()> {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(content.as_bytes())?;
        f.flush()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

#[cfg(windows)]
fn parse_endpoint(raw: &[u8]) -> io::Result<(SocketAddr, String)> {
    let text = std::str::from_utf8(raw)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 live endpoint"))?;
    let mut lines = text.lines();
    let addr_str = lines
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing live endpoint address"))?;
    let token = lines
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing live endpoint token"))?;
    if lines.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected trailing data in live endpoint",
        ));
    }
    let addr: SocketAddr = addr_str
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid live endpoint address"))?;
    if !addr.ip().is_loopback() || addr.port() == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "live endpoint must use a nonzero loopback address",
        ));
    }
    if token.len() != TOKEN_HEX_LEN
        || !token
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid live endpoint auth token",
        ));
    }
    Ok((addr, token.to_owned()))
}

pub(crate) fn attach<P: Send + Sync + 'static>(
    socket: std::ffi::OsString,
    magic: &'static [u8; 4],
    hash: blake3::Hash,
    install: impl Fn(&Dispatch<P>, &[u8]) -> Result<(), &'static str> + Send + 'static,
) -> Option<Arc<Dispatch<P>>> {
    let mut stream = LiveStream::connect(Path::new(&socket)).ok()?;
    let dispatch = Arc::new(Dispatch::<P>::default());
    let state = Arc::clone(&dispatch);
    std::thread::Builder::new()
        .name("whizzler-live".into())
        .spawn(move || {
            let result = serve(&mut stream, magic, hash, |bytes| install(&state, bytes));
            if let Err(error) = result
                && !matches!(
                    error.kind(),
                    io::ErrorKind::UnexpectedEof
                        | io::ErrorKind::ConnectionReset
                        | io::ErrorKind::ConnectionAborted
                )
            {
                eprintln!("[whizzler live] disconnected ({error})");
            }
        })
        .ok()?;
    Some(dispatch)
}

pub(crate) fn serve(
    stream: &mut LiveStream,
    magic: &[u8; 4],
    hash: blake3::Hash,
    install: impl Fn(&[u8]) -> Result<(), &'static str>,
) -> io::Result<()> {
    let mut hello = [0u8; 40];
    hello[..4].copy_from_slice(magic);
    hello[4..8].copy_from_slice(&std::process::id().to_le_bytes());
    hello[8..40].copy_from_slice(hash.as_bytes());
    stream.write_all(&hello)?;
    stream.flush()?;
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
            Ok(()) => {
                stream.write_all(b"OK\n")?;
                stream.flush()?;
            }
            Err(reason) => {
                let reply = format!("ERR {reason}\n");
                stream.write_all(reply.as_bytes())?;
                stream.flush()?;
            }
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
