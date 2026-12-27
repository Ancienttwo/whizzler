//! A separate, owner-private socket per offer. The ticket names a session,
//! revision and random grant. No caller-selected executable, PID or path
//! crosses this channel, and the application's stdin belongs to the app.
use super::super::{Ctx, RunCode, Scratch, read_byte};
use crate::{session::mint_token_hex, voice::Voice};
use std::{
    fs,
    io::{self, Read, Write},
    os::unix::{
        fs::{DirBuilderExt, MetadataExt},
        net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const LIFETIME: Duration = Duration::from_secs(5 * 60);

fn directory(session: &str) -> PathBuf {
    Path::new("/tmp").join(format!("wz-approve-{session}"))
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
    // SAFETY: geteuid reads the caller's effective uid and has no preconditions.
    if !meta.is_dir() || meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
        return Err(io::Error::other("untrusted restart directory"));
    }
    let mut stream = UnixStream::connect(dir.join("approve"))?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    writeln!(stream, "{ticket}")?;
    // An abandoned command must not remain queued as approval while the
    // watcher was busy. Answer only a live challenge for the matching grant.
    if read_byte(&mut stream)? == b'?' {
        stream.write_all(b"+")?;
        if read_byte(&mut stream)? == b'.' {
            return Ok(());
        }
    }
    Err(io::Error::other("restart declined"))
}

pub(super) struct Ticket {
    listener: UnixListener,
    _dir: Scratch,
    value: String,
    expires: Instant,
}

impl Ticket {
    pub(super) fn issue(session: &str, revision: usize, voice: &Voice) -> io::Result<Self> {
        let dir = directory(session);
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let dir = Scratch(dir);
        let listener = UnixListener::bind(dir.0.join("approve"))?;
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

    pub(super) fn request(&self) -> io::Result<Option<UnixStream>> {
        match self.listener.accept() {
            Ok((mut stream, _)) => {
                let valid = self.challenge(&mut stream).unwrap_or(false);
                Ok(valid.then_some(stream))
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn challenge(&self, stream: &mut UnixStream) -> io::Result<bool> {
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
        let mut client = UnixStream::connect(dir.join("approve")).unwrap();
        writeln!(client, "{}", ticket.value).unwrap();
        ticket.expires = Instant::now();
        assert!(ticket.request().unwrap().is_none());
        assert!(read_byte(&mut client).is_err());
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
