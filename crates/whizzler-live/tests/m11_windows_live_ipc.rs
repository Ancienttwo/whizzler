//! Integration tests for cross-platform `whizzler-live` IPC (authenticated loopback TCP
//! on Windows, Unix domain sockets on Unix) and end-to-end `Session` live reload.
#![cfg(any(unix, windows))]

use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

use whizzler_live::{LiveListener, LiveStream, Session};
use wz_ir::{CallingConv, InterpValue, ModuleBuilder, TargetSpec, TypeId, encode_module};

const STEP: &str = "__wz_live.step.pub.i64.to.i64";

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let name = format!(
            "wz-live-m11-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        );
        // Keep Unix socket paths short on macOS where $TMPDIR can exceed sun_path limits.
        #[cfg(unix)]
        let root = Path::new("/tmp").join(name);
        #[cfg(windows)]
        let root = std::env::temp_dir().join(name);
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn encode_add_module(delta: u128) -> Vec<u8> {
    let mut module = ModuleBuilder::new(TargetSpec::parse("x86_64-pc-windows-msvc").unwrap());
    let id = module.declare_function(STEP, vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
    let mut body = module.build_function(id);
    let block = body.create_block();
    body.switch_to_block(block);
    let rhs = body.const_int(TypeId::I64, delta);
    let sum = body.add(body.param(0), rhs);
    body.ret(&[sum]);
    encode_module(&module.finish())
}

fn send_frame(stream: &mut LiveStream, payload: &[u8]) -> io::Result<()> {
    stream.write_all(&(payload.len() as u32).to_le_bytes())?;
    stream.write_all(payload)?;
    stream.flush()
}

fn read_frame(stream: &mut LiveStream) -> io::Result<Vec<u8>> {
    let mut hdr = [0u8; 4];
    stream.read_exact(&mut hdr)?;
    let len = u32::from_le_bytes(hdr) as usize;
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf)?;
    Ok(buf)
}

#[test]
fn live_ipc_bind_connect_roundtrip_and_drop_cleanup() {
    let dir = TempDir::new("roundtrip");
    let endpoint = dir.path().join("live.sock");
    let listener = LiveListener::bind(&endpoint).unwrap();
    assert_eq!(listener.path(), endpoint.as_path());
    assert!(endpoint.exists(), "endpoint file/socket must exist after bind");

    #[cfg(windows)]
    {
        let raw = fs::read_to_string(&endpoint).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 2, "Windows endpoint must be <addr>\\n<token>\\n");
        let expected_addr = listener.local_addr().unwrap();
        assert_eq!(lines[0], format!("127.0.0.1:{}", expected_addr.port()));
        assert_eq!(lines[1].len(), 64);
        assert!(lines[1].bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    }

    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut conn = listener.accept().unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let req = read_frame(&mut conn).unwrap();
            assert_eq!(req, b"ping-m11");
            send_frame(&mut conn, b"pong-m11").unwrap();
        });

        let mut client = LiveStream::connect(&endpoint).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        send_frame(&mut client, b"ping-m11").unwrap();
        let reply = read_frame(&mut client).unwrap();
        assert_eq!(reply, b"pong-m11");
        server.join().unwrap();
    });

    drop(listener);
    assert!(
        !endpoint.exists(),
        "dropping LiveListener must remove its endpoint file/socket"
    );
}

#[test]
fn live_ipc_nonblocking_accept_yields_would_block_then_stream() {
    let dir = TempDir::new("nonblock");
    let endpoint = dir.path().join("nb.sock");
    let listener = LiveListener::bind(&endpoint).unwrap();
    listener.set_nonblocking(true).unwrap();

    let err = listener.accept().err().expect("expected WouldBlock");
    assert_eq!(err.kind(), io::ErrorKind::WouldBlock);

    std::thread::scope(|scope| {
        let client_handle = scope.spawn(|| {
            let mut client = LiveStream::connect(&endpoint).unwrap();
            client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            send_frame(&mut client, b"hello-nb").unwrap();
            read_frame(&mut client).unwrap()
        });

        let deadline = Instant::now() + Duration::from_secs(5);
        let mut conn = loop {
            match listener.accept() {
                Ok(stream) => break stream,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline, "timed out waiting for client");
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("unexpected accept error: {e}"),
            }
        };
        conn.set_nonblocking(false).unwrap();
        conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let msg = read_frame(&mut conn).unwrap();
        assert_eq!(msg, b"hello-nb");
        send_frame(&mut conn, b"ack-nb").unwrap();

        assert_eq!(client_handle.join().unwrap(), b"ack-nb");
    });
}

#[test]
fn live_ipc_concurrent_connections() {
    const CLIENTS: usize = 8;
    let dir = TempDir::new("concurrent");
    let endpoint = dir.path().join("multi.sock");
    let listener = LiveListener::bind(&endpoint).unwrap();

    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            let mut handlers = Vec::with_capacity(CLIENTS);
            for _ in 0..CLIENTS {
                let mut conn = listener.accept().unwrap();
                handlers.push(scope.spawn(move || {
                    conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                    let payload = read_frame(&mut conn).unwrap();
                    let mut reply = b"echo:".to_vec();
                    reply.extend_from_slice(&payload);
                    send_frame(&mut conn, &reply).unwrap();
                }));
            }
            for h in handlers {
                h.join().unwrap();
            }
        });

        let mut clients = Vec::with_capacity(CLIENTS);
        for i in 0..CLIENTS {
            let ep = endpoint.clone();
            clients.push(scope.spawn(move || {
                let mut stream = LiveStream::connect(&ep).unwrap();
                stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                let msg = format!("worker-{i}");
                send_frame(&mut stream, msg.as_bytes()).unwrap();
                let reply = read_frame(&mut stream).unwrap();
                assert_eq!(reply, format!("echo:{msg}").as_bytes());
            }));
        }

        for c in clients {
            c.join().unwrap();
        }
        server.join().unwrap();
    });
}

#[cfg(windows)]
#[test]
fn live_ipc_windows_rejects_wrong_token_and_bad_handshakes() {
    use std::net::TcpStream;

    let dir = TempDir::new("bad-token");
    let endpoint = dir.path().join("auth.ep");
    let listener = LiveListener::bind(&endpoint).unwrap();
    let raw = fs::read_to_string(&endpoint).unwrap();
    let mut lines = raw.lines();
    let addr: std::net::SocketAddr = lines.next().unwrap().parse().unwrap();
    let valid_token = lines.next().unwrap().to_owned();

    let wrong_first = if valid_token.starts_with('0') { '1' } else { '0' };
    let wrong_token = format!("{wrong_first}{}", &valid_token[1..]);

    // 1. Wrong 64-hex token with newline.
    std::thread::scope(|scope| {
        let bad = scope.spawn(|| {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(format!("{wrong_token}\n").as_bytes()).unwrap();
            s.flush().unwrap();
            let mut drain = [0u8; 8];
            let _ = s.read(&mut drain);
        });
        let err = listener.accept().err().expect("wrong token must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        bad.join().unwrap();
    });

    // 2. Correct token but wrong line terminator ('\r' instead of '\n').
    std::thread::scope(|scope| {
        let bad = scope.spawn(|| {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(format!("{valid_token}\r").as_bytes()).unwrap();
            s.flush().unwrap();
            let mut drain = [0u8; 8];
            let _ = s.read(&mut drain);
        });
        let err = listener.accept().err().expect("bad terminator must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        bad.join().unwrap();
    });

    // 3. Truncated handshake closed early.
    std::thread::scope(|scope| {
        let bad = scope.spawn(|| {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(&valid_token.as_bytes()[..16]).unwrap();
            s.flush().unwrap();
        });
        let err = listener.accept().err().expect("truncated handshake must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        bad.join().unwrap();
    });

    // 4. Subsequent valid client must still connect cleanly.
    std::thread::scope(|scope| {
        let good = scope.spawn(|| {
            let mut client = LiveStream::connect(&endpoint).unwrap();
            send_frame(&mut client, b"still-alive").unwrap();
            read_frame(&mut client).unwrap()
        });
        let mut conn = listener.accept().unwrap();
        assert_eq!(read_frame(&mut conn).unwrap(), b"still-alive");
        send_frame(&mut conn, b"ok").unwrap();
        assert_eq!(good.join().unwrap(), b"ok");
    });
}

#[cfg(windows)]
#[test]
fn live_ipc_windows_rejects_malformed_endpoint_files() {
    let dir = TempDir::new("malformed");
    let valid_token = "a".repeat(64);
    let cases = [
        ("empty", String::new()),
        ("missing-token", "127.0.0.1:45678\n".to_owned()),
        ("non-loopback", format!("8.8.8.8:45678\n{valid_token}\n")),
        ("port-zero", format!("127.0.0.1:0\n{valid_token}\n")),
        ("short-token", "127.0.0.1:45678\nabcd\n".to_owned()),
        ("uppercase-token", format!("127.0.0.1:45678\n{}\n", "A".repeat(64))),
        ("non-hex-token", format!("127.0.0.1:45678\n{}\n", "z".repeat(64))),
        ("trailing-line", format!("127.0.0.1:45678\n{valid_token}\nextra\n")),
        ("oversized", "x".repeat(1024)),
    ];
    for (name, body) in cases {
        let path = dir.path().join(name);
        fs::write(&path, body).unwrap();
        let err = LiveStream::connect(&path)
            .err()
            .unwrap_or_else(|| panic!("case {name} must fail"));
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "case {name}: {err}");
    }

    let subdir = dir.path().join("subdir");
    fs::create_dir(&subdir).unwrap();
    let err = LiveStream::connect(&subdir).err().expect("directory must fail");
    assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
}

struct EnvRestore {
    key: &'static str,
    prev: Option<OsString>,
}

impl EnvRestore {
    fn set(key: &'static str, val: impl AsRef<std::ffi::OsStr>) -> Self {
        let prev = std::env::var_os(key);
        // SAFETY: serialized via `ENV_LOCK` within this test process.
        unsafe {
            std::env::set_var(key, val);
        }
        Self { key, prev }
    }
}

impl Drop for EnvRestore {
    fn drop(&mut self) {
        // SAFETY: serialized via `ENV_LOCK` within this test process.
        unsafe {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[test]
fn session_end_to_end_reload_roundtrip_over_live_ipc() {
    static ENV_LOCK: Mutex<()> = Mutex::new(());
    let _guard = ENV_LOCK.lock().unwrap();

    let dir = TempDir::new("session-e2e");
    let endpoint = dir.path().join("session.sock");
    let listener = LiveListener::bind(&endpoint).unwrap();

    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let _sock_env = EnvRestore::set("WHIZZLER_LIVE_SOCKET", &endpoint);
    let _root_env = EnvRestore::set("WHIZZLER_LIVE_ROOT", manifest_dir);

    let baseline = b"m11-session-baseline";
    let session = Session::new(manifest_dir, "src/hot.rs", baseline, &[STEP]);

    let (ready_tx, ready_rx) = mpsc::channel::<usize>();
    let (step_tx, step_rx) = mpsc::channel::<()>();

    std::thread::scope(|scope| {
        let driver = scope.spawn(move || {
            let mut conn = listener.accept().unwrap();
            conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            conn.set_write_timeout(Some(Duration::from_secs(5))).unwrap();

            // Verify WZH1 hello frame, then wait until main thread finishes its initial fallback call.
            let mut hello = [0u8; 40];
            conn.read_exact(&mut hello).unwrap();
            assert_eq!(&hello[..4], b"WZH1");
            assert_eq!(u32::from_le_bytes(hello[4..8].try_into().unwrap()), std::process::id());
            assert_eq!(&hello[8..], blake3::hash(baseline).as_bytes());
            step_rx.recv().unwrap();

            let mut push = |bytes: &[u8], expected_reply: &str| {
                send_frame(&mut conn, bytes).unwrap();
                let mut reply = vec![0u8; expected_reply.len()];
                conn.read_exact(&mut reply).unwrap();
                assert_eq!(reply, expected_reply.as_bytes());
            };

            // Step 1: install v1 (+5).
            push(&encode_add_module(5), "OK\n");
            ready_tx.send(1).unwrap();
            step_rx.recv().unwrap();

            // Step 2: reject invalid module without disturbing v1.
            push(&[1, 2, 3], "ERR invalid live module\n");
            ready_tx.send(2).unwrap();
            step_rx.recv().unwrap();

            // Step 3: install v2 (+42).
            push(&encode_add_module(42), "OK\n");
            ready_tx.send(3).unwrap();
            step_rx.recv().unwrap();

            // Step 4: reset to native fallback (zero-length payload).
            push(&[], "OK\n");
            ready_tx.send(4).unwrap();
            step_rx.recv().unwrap();
        });

        // First call initiates the connection and falls back natively before driver pushes v1.
        assert_eq!(session.call::<i64>(STEP, &[InterpValue::i64(10)]), None);
        step_tx.send(()).unwrap();

        assert_eq!(ready_rx.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
        assert_eq!(session.call::<i64>(STEP, &[InterpValue::i64(10)]), Some(15));
        step_tx.send(()).unwrap();

        assert_eq!(ready_rx.recv_timeout(Duration::from_secs(5)).unwrap(), 2);
        assert_eq!(session.call::<i64>(STEP, &[InterpValue::i64(10)]), Some(15));
        step_tx.send(()).unwrap();

        assert_eq!(ready_rx.recv_timeout(Duration::from_secs(5)).unwrap(), 3);
        assert_eq!(session.call::<i64>(STEP, &[InterpValue::i64(10)]), Some(52));
        step_tx.send(()).unwrap();

        assert_eq!(ready_rx.recv_timeout(Duration::from_secs(5)).unwrap(), 4);
        assert_eq!(session.call::<i64>(STEP, &[InterpValue::i64(10)]), None);
        step_tx.send(()).unwrap();

        driver.join().unwrap();
    });
}
