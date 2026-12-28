//! A separate, owner-private socket per offer. The ticket names a session,
//! revision and random grant. No caller-selected executable, PID or path
//! crosses this channel, and the application's stdin belongs to the app.
use super::super::{Ctx, RunCode, Scratch, read_byte};
use crate::chores::live::ipc::{LiveListener, LiveStream};
use crate::{session::mint_token_hex, voice::Voice};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, MetadataExt};
use std::{
    fs,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[cfg_attr(not(unix), allow(dead_code))]
const LIFETIME: Duration = Duration::from_secs(5 * 60);

fn directory(session: &str) -> PathBuf {
    #[cfg(unix)]
    {
        Path::new("/tmp").join(format!("wz-approve-{session}"))
    }
    #[cfg(not(unix))]
    {
        std::env::temp_dir().join(format!("wz-approve-{session}"))
    }
}

fn destination(ticket: &str) -> Option<PathBuf> {
    let mut parts = ticket.split('.');
    let session = parts.next()?;
    let revision = parts.next()?;
    let nonce = parts.next()?;
    let token = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    if !token(session)
        || !token(nonce)
        || revision.parse::<usize>().ok()?.to_string() != revision
        || parts.next().is_some()
    {
        return None;
    }
    Some(directory(session))
}

pub(in super::super) fn approve(ctx: &Ctx, ticket: &str) -> RunCode {
    let Some(dir) = destination(ticket) else {
        ctx.voice.error(
            "invalid native restart ticket",
            Some("use the command printed by the running session"),
        );
        return RunCode::USAGE;
    };
    match submit(&dir, ticket) {
        Ok(()) => {
            ctx.voice.status("Restarted", "approved native revision");
            RunCode::OK
        }
        Err(_) => {
            ctx.voice.error(
                "native restart unavailable, expired or already used",
                Some("check the running session for the latest revision"),
            );
            RunCode::FAILED
        }
    }
}

fn submit(dir: &Path, ticket: &str) -> io::Result<()> {
    let meta = fs::symlink_metadata(dir)?;
    #[cfg(unix)]
    {
        // SAFETY: geteuid reads the caller's effective uid and has no preconditions.
        if !meta.is_dir() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            return Err(io::Error::other("untrusted restart directory"));
        }
    }
    #[cfg(not(unix))]
    {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(io::Error::other("untrusted restart directory"));
        }
    }
    let mut stream = LiveStream::connect(dir.join("approve"))?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    writeln!(stream, "{ticket}")?;
    stream.flush()?;
    // An abandoned command must not remain queued as approval while the
    // watcher was busy. Answer only a live challenge for the matching grant.
    if read_byte(&mut stream)? == b'?' {
        stream.write_all(b"+")?;
        stream.flush()?;
        if read_byte(&mut stream)? == b'.' {
            return Ok(());
        }
    }
    Err(io::Error::other("restart declined"))
}

#[cfg_attr(not(unix), allow(dead_code))]
pub(super) struct Ticket {
    listener: LiveListener,
    _dir: Scratch,
    value: String,
    expires: Instant,
}

#[cfg_attr(not(unix), allow(dead_code))]
impl Ticket {
    pub(super) fn issue(session: &str, revision: usize, voice: &Voice) -> io::Result<Self> {
        let dir = directory(session);
        #[cfg(unix)]
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        #[cfg(not(unix))]
        fs::create_dir(&dir)?;
        let dir = Scratch(dir);
        let listener = LiveListener::bind(dir.0.join("approve"))?;
        listener.set_nonblocking(true)?;
        let value = format!("{session}.{revision}.{}", mint_token_hex());
        voice.status(
            "Ready",
            &format!("fresh native revision {revision}. Restarting loses in-memory state"),
        );
        voice.note(&format!(
            "To approve within 5 minutes, run whizzler live --native --restart {value}"
        ));
        Ok(Self {
            listener,
            _dir: dir,
            value,
            expires: Instant::now() + LIFETIME,
        })
    }

    pub(super) fn expired(&self) -> bool {
        Instant::now() >= self.expires
    }

    pub(super) fn request(&self) -> io::Result<Option<LiveStream>> {
        match self.listener.accept() {
            Ok(mut stream) => {
                let valid = self.challenge(&mut stream).unwrap_or(false);
                Ok(valid.then_some(stream))
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::PermissionDenied
                ) =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    fn challenge(&self, stream: &mut LiveStream) -> io::Result<bool> {
        stream.set_nonblocking(false)?;
        stream.set_read_timeout(Some(Duration::from_millis(300)))?;
        stream.set_write_timeout(Some(Duration::from_millis(300)))?;
        let expected = format!("{}\n", self.value);
        let mut buf = vec![0; expected.len()];
        stream.read_exact(&mut buf)?;
        if buf != expected.as_bytes() || self.expired() {
            return Ok(false);
        }
        stream.write_all(b"?")?;
        stream.flush()?;
        Ok(read_byte(stream)? == b'+' && !self.expired())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_expired_ticket_cannot_start_a_handshake_or_survive_cleanup() {
        let session = mint_token_hex();
        let dir = directory(&session);
        let mut ticket = Ticket::issue(&session, 3, &Voice::new(false)).unwrap();
        let mut client = LiveStream::connect(dir.join("approve")).unwrap();
        writeln!(client, "{}", ticket.value).unwrap();
        client.flush().unwrap();
        ticket.expires = Instant::now();
        assert!(ticket.request().unwrap().is_none());
        assert!(read_byte(&mut client).is_err());
        drop(ticket);
        assert!(!dir.exists());
    }

    #[test]
    fn valid_ticket_completes_cross_platform_approval_roundtrip() {
        let session = mint_token_hex();
        let dir = directory(&session);
        let ticket = Ticket::issue(&session, 9, &Voice::new(false)).unwrap();
        let value = ticket.value.clone();
        std::thread::scope(|scope| {
            let client = scope.spawn(|| submit(&dir, &value));
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut approved = loop {
                if let Some(stream) = ticket.request().unwrap() {
                    break stream;
                }
                assert!(Instant::now() < deadline, "timed out waiting for approval");
                std::thread::sleep(Duration::from_millis(10));
            };
            approved.write_all(b".").unwrap();
            approved.flush().unwrap();
            client.join().unwrap().unwrap();
        });
        drop(ticket);
        assert!(!dir.exists());
    }

    #[test]
    fn ticket_destination_uses_only_the_hex_session() {
        let id = "0123456789abcdef";
        let valid = format!("{id}.17.{id}");
        assert_eq!(destination(&valid), Some(directory(id)));
        for invalid in [
            "../session".to_owned(),
            format!("{id}./tmp/path.{id}"),
            format!("{id}.17.{id}/path"),
            format!("{id}.17"),
            format!("{valid}.extra"),
            format!("{id}.+17.{id}"),
        ] {
            assert!(destination(&invalid).is_none());
        }
    }
}
