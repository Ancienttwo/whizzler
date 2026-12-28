//! Cross-platform IPC transport for `whizzler live` (`--hot` and `--native` control channels).
//!
//! Wire-compatible with `whizzler-live::channel`:
//! - On Unix (`#[cfg(unix)]`), binds a local Unix domain socket at `path`.
//! - On Windows (`#[cfg(windows)]`), binds an ephemeral loopback TCP listener (`127.0.0.1:0`),
//!   generates a 256-bit OS CSPRNG token (`BCryptGenRandom`), atomically publishes
//!   `127.0.0.1:<port>\n<64-hex-token>\n` at `path`, and verifies `<token>\n` in constant time
//!   on every accepted connection before passing the framed stream to higher layers.

use std::io::{self, Read, Write};
#[cfg(windows)]
use std::net::{SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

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

/// Cross-platform listener for `whizzler live` sessions.
pub(super) struct LiveListener {
    #[cfg(unix)]
    inner: UnixListener,
    #[cfg(windows)]
    inner: TcpListener,
    #[cfg(windows)]
    token: String,
    path: PathBuf,
}

impl LiveListener {
    /// Binds a live IPC listener and publishes its socket or endpoint file at `path`.
    pub(super) fn bind(path: impl AsRef<Path>) -> io::Result<Self> {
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
    pub(super) fn accept(&self) -> io::Result<LiveStream> {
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
            let token_ok = wz_runtime::hash::constant_time_eq(&buf[..TOKEN_HEX_LEN], self.token.as_bytes());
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

    pub(super) fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.inner.set_nonblocking(nonblocking)
    }

    #[allow(dead_code)]
    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    /// Unlinks the endpoint file/socket without dropping the listener handle.
    #[allow(dead_code)]
    pub(super) fn unbind(&self) -> io::Result<()> {
        let meta = std::fs::symlink_metadata(&self.path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileTypeExt;
            if !meta.file_type().is_socket() {
                return Err(io::Error::other("live socket was replaced"));
            }
        }
        #[cfg(windows)]
        {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(io::Error::other("live endpoint file was replaced"));
            }
        }
        std::fs::remove_file(&self.path)
    }

    #[cfg(windows)]
    #[allow(dead_code)]
    pub(super) fn local_addr(&self) -> io::Result<SocketAddr> {
        self.inner.local_addr()
    }
}

impl Drop for LiveListener {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Cross-platform bidirectional byte stream for `whizzler live` IPC.
pub(super) struct LiveStream {
    #[cfg(unix)]
    inner: UnixStream,
    #[cfg(windows)]
    inner: TcpStream,
}

impl LiveStream {
    pub(super) fn connect(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        #[cfg(unix)]
        {
            Ok(Self {
                inner: UnixStream::connect(path)?,
            })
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

    pub(super) fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        self.inner.set_nonblocking(nonblocking)
    }

    pub(super) fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_read_timeout(dur)
    }

    pub(super) fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        self.inner.set_write_timeout(dur)
    }

    #[allow(dead_code)]
    pub(super) fn try_clone(&self) -> io::Result<Self> {
        Ok(Self {
            inner: self.inner.try_clone()?,
        })
    }

    /// Non-destructively checks whether the peer has closed its write half (EOF/reset)
    /// without mutating socket blocking flags or consuming queued bytes.
    #[allow(dead_code)]
    pub(super) fn is_disconnected(&self) -> bool {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let mut byte = 0u8;
            // SAFETY: stream and `byte` are live for this nonblocking peek.
            unsafe {
                libc::recv(
                    self.inner.as_raw_fd(),
                    std::ptr::from_mut(&mut byte).cast(),
                    1,
                    libc::MSG_PEEK | libc::MSG_DONTWAIT,
                ) == 0
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawSocket;

            const POLLRDNORM: i16 = 0x0100;
            const POLLERR: i16 = 0x0001;
            const POLLHUP: i16 = 0x0002;
            const POLLNVAL: i16 = 0x0004;
            const MSG_PEEK: i32 = 0x2;

            #[repr(C)]
            struct WsaPollFd {
                fd: usize,
                events: i16,
                revents: i16,
            }

            #[link(name = "ws2_32")]
            unsafe extern "system" {
                fn WSAPoll(fd_array: *mut WsaPollFd, fds: u32, timeout: i32) -> i32;
                fn recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32;
            }

            let sock = self.inner.as_raw_socket() as usize;
            let mut pfd = WsaPollFd {
                fd: sock,
                events: POLLRDNORM,
                revents: 0,
            };
            // SAFETY: `pfd` points to a valid single-element WSAPOLLFD for a live socket handle;
            // timeout 0 performs an immediate nonblocking poll.
            let rc = unsafe { WSAPoll(&mut pfd, 1, 0) };
            if rc <= 0 {
                return false;
            }
            if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
                return true;
            }
            if (pfd.revents & POLLRDNORM) != 0 {
                let mut byte = 0u8;
                // SAFETY: socket is reported readable; 1-byte MSG_PEEK does not consume data.
                return unsafe { recv(sock, &mut byte, 1, MSG_PEEK) == 0 };
            }
            false
        }
    }
}

impl Read for LiveStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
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

#[cfg(windows)]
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
    // SAFETY: `raw` is valid for 32 writable bytes; null algorithm handle is valid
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
    Ok(wz_runtime::hash::hex_of(&raw))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_ipc_roundtrip_disconnect_and_drop_cleanup() {
        #[cfg(unix)]
        let dir = crate::chores::burrow::scratch_den_in(Path::new("/tmp"), "live-ipc");
        #[cfg(not(unix))]
        let dir = crate::chores::burrow::scratch_den("live-ipc");
        let endpoint = dir.join("app");
        let listener = LiveListener::bind(&endpoint).unwrap();
        assert!(endpoint.exists());

        std::thread::scope(|scope| {
            let server = scope.spawn(|| {
                let mut s = listener.accept().unwrap();
                assert!(!s.is_disconnected());
                let mut buf = [0u8; 4];
                s.read_exact(&mut buf).unwrap();
                assert_eq!(&buf, b"WZH1");
                s.write_all(b"OK\n").unwrap();
                s.flush().unwrap();
                s
            });

            let mut client = LiveStream::connect(&endpoint).unwrap();
            client.write_all(b"WZH1").unwrap();
            client.flush().unwrap();
            let mut reply = [0u8; 3];
            client.read_exact(&mut reply).unwrap();
            assert_eq!(&reply, b"OK\n");

            let server_stream = server.join().unwrap();
            drop(client);
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while !server_stream.is_disconnected() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "is_disconnected did not observe peer close"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        });

        drop(listener);
        assert!(!endpoint.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
