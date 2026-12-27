//! `whizzler pgo <record|sample|import|info|clear>` (`TS-1602`).
//!
//! Manages content-addressed `.wzpgo` v1 profiles stored in the depot (`ed1/pgo`).

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

use whizzler_depot::{
    Depot, DepotError, PgoEntry, RootState, claim_root_dir, iec_size, inspect_root, locate_root,
};
use wz_runtime::pgo::{
    WZPGO_MAGIC, WzPgoProfile, merge_profiles, parse_macos_sample_text, parse_perf_script_text,
};

use super::{print_json, text_or_json};
use crate::envplan::names;
use crate::seams::{Ctx, RunCode};
use crate::surface::parse::Matches;
use crate::surface::values::ReportFormat;
use crate::toolfacts::cargo_layout::{LAYOUT_PROBE_SPAN, canonical_clean};
use crate::toolfacts::{cargo_layout, host_triple};
use crate::voice::lines::{self, Said};

/// Canonical workspace key shared between `whizzler pgo` CLI commands and `rustcwrap` auto-apply.
pub fn canonical_workspace_key(root: &Path) -> String {
    canonical_clean(root).to_string_lossy().into_owned()
}

fn resolve_workspace_key(ctx: &Ctx) -> String {
    let top = cargo_layout(&ctx.cwd, ctx.toolchain_arg.as_deref(), LAYOUT_PROBE_SPAN)
        .map(|layout| layout.tree_top)
        .unwrap_or_else(|| ctx.cwd.clone());
    canonical_workspace_key(&top)
}

fn pgo_err(ctx: &Ctx, text: impl Into<String>, hint: Option<&str>) -> RunCode {
    let said = Said {
        text: text.into(),
        hint: hint.map(str::to_owned),
    };
    ctx.voice.failure(&said)
}

fn depot_err(ctx: &Ctx, what: &str, err: DepotError) -> RunCode {
    match err {
        DepotError::NotADepot { root, why } => ctx.voice.failure(&lines::not_a_depot(&root, &why)),
        other => ctx.voice.failure(&lines::depot_failed(what, &other.to_string())),
    }
}

fn ensure_writable_depot(ctx: &Ctx) -> Result<(PathBuf, Depot), RunCode> {
    let choice = locate_root(&ctx.cwd);
    match inspect_root(&choice.path) {
        RootState::Ready => Ok((choice.path.clone(), Depot::at(&choice.path))),
        RootState::Foreign { why } => Err(ctx.voice.failure(&lines::not_a_depot(&choice.path, &why))),
        RootState::Missing | RootState::Empty => {
            claim_root_dir(&choice.path).map_err(|e| depot_err(ctx, "pgo", e))?;
            Ok((choice.path.clone(), Depot::at(&choice.path)))
        }
    }
}

fn make_temp_dir(tag: &str) -> Result<PathBuf, std::io::Error> {
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for attempt in 0..64u64 {
        let nonce = crate::session::epoch_micros().wrapping_add(attempt);
        let dir = base.join(format!("wz-pgo-{tag}-{pid}-{nonce}"));
        #[cfg_attr(not(unix), allow(unused_mut))] let mut builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not create a unique temporary PGO directory",
    ))
}

fn collect_shard_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&cur) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if let Ok(meta) = std::fs::symlink_metadata(&path) {
                if meta.is_dir() {
                    stack.push(path);
                } else if meta.is_file() && meta.len() > 0 {
                    out.push(path);
                }
            }
        }
    }
    out.sort();
    out
}

fn print_stored_summary(verb: &str, entry: &PgoEntry) {
    let short = &entry.digest[..16.min(entry.digest.len())];
    crate::voice::put_line(&format!(
        "{verb} PGO profile ({}, target={}, functions={}, size={}, blake3={short}…)",
        entry.kind.as_str(),
        entry.target,
        entry.functions,
        iec_size(entry.bytes),
    ));
    crate::voice::put_line(&format!("  stored: {}", entry.path.display()));
}

/// Parses an imported profile from raw bytes: `.wzpgo` v1 binary (with strict BLAKE3 check)
/// or raw macOS `sample`/`dtrace` or Linux `perf script` text.
pub fn parse_imported_profile(bytes: &[u8], default_target: &str) -> Result<WzPgoProfile, String> {
    if bytes.starts_with(&WZPGO_MAGIC) {
        return WzPgoProfile::decode_multi(bytes).map_err(|e| format!("invalid .wzpgo v1 profile: {e}"));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| "file is neither a .wzpgo v1 binary nor valid UTF-8 sample/perf text".to_owned())?;
    let macos = parse_macos_sample_text(text, default_target);
    let perf = parse_perf_script_text(text, default_target);
    let looks_macos = text.contains("Call graph:") || text.contains("(in ");
    let chosen = if looks_macos && !macos.is_empty() {
        macos
    } else if !perf.is_empty() && perf.record_count() >= macos.record_count() {
        perf
    } else if !macos.is_empty() {
        macos
    } else {
        return Err("could not parse any functions from input (expected .wzpgo v1, macOS sample/dtrace, or Linux perf script)".to_owned());
    };
    Ok(chosen)
}

// ---- record ----------------------------------------------------------------------------

pub fn pgo_record(ctx: &Ctx, m: &Matches) -> RunCode {
    let Some((prog, cmd_args)) = m.positionals.split_first() else {
        return ctx.voice.usage(&lines::missing_argument("CMD", "pgo record"));
    };
    let (_root, depot) = match ensure_writable_depot(ctx) {
        Ok(pair) => pair,
        Err(code) => return code,
    };
    let shard_dir = match make_temp_dir("record") {
        Ok(dir) => dir,
        Err(e) => return pgo_err(ctx, format!("cannot create temporary PGO shard dir: {e}"), None),
    };
    // Trailing path separator instructs the `.wzpgo` runtime flusher to write per-CGU shards inside `shard_dir`.
    let mut out_env = shard_dir.as_os_str().to_os_string();
    out_env.push(std::path::MAIN_SEPARATOR_STR);

    let status = Command::new(prog)
        .args(cmd_args)
        .current_dir(&ctx.cwd)
        .env(names::PGO, "record")
        .env(names::PGO_OUT, &out_env)
        .env_remove(names::PGO_PROFILE)
        .status();

    let exit_code = match status {
        Ok(st) if st.success() => 0,
        Ok(st) => {
            let _ = std::fs::remove_dir_all(&shard_dir);
            return RunCode(st.code().unwrap_or(1));
        }
        Err(e) => {
            let _ = std::fs::remove_dir_all(&shard_dir);
            return pgo_err(ctx, format!("cannot run `{}`: {e}", Path::new(prog).display()), None);
        }
    };
    let _ = exit_code;

    let files = collect_shard_files(&shard_dir);
    let mut profiles = Vec::new();
    for path in &files {
        match WzPgoProfile::read_file(path) {
            Ok(prof) => profiles.push(prof),
            Err(e) => {
                let _ = std::fs::remove_dir_all(&shard_dir);
                return pgo_err(
                    ctx,
                    format!("recorded shard {} failed validation: {e}", path.display()),
                    None,
                );
            }
        }
    }
    let _ = std::fs::remove_dir_all(&shard_dir);

    if profiles.is_empty() {
        return pgo_err(
            ctx,
            "no .wzpgo profile shards were recorded",
            Some("run an instrumented release binary built with WHIZZLER_PGO=record"),
        );
    }

    let mut merged = match merge_profiles(&profiles) {
        Ok(m) => m,
        Err(e) => return pgo_err(ctx, format!("cannot merge recorded .wzpgo shards: {e}"), None),
    };
    let target = m
        .text("--target")
        .map(str::to_owned)
        .filter(|t| !t.is_empty())
        .or_else(|| (!merged.target_triple.is_empty()).then(|| merged.target_triple.clone()))
        .unwrap_or_else(|| host_triple().to_owned());
    merged.target_triple = target.clone();

    let ws_key = resolve_workspace_key(ctx);
    let entry = match depot.write_pgo(&ws_key, &target, &merged) {
        Ok(entry) => entry,
        Err(e) => return depot_err(ctx, "pgo record", e),
    };
    print_stored_summary("recorded", &entry);
    RunCode::OK
}

// ---- sample ----------------------------------------------------------------------------

pub fn pgo_sample(ctx: &Ctx, m: &Matches) -> RunCode {
    let Some((prog, cmd_args)) = m.positionals.split_first() else {
        return ctx.voice.usage(&lines::missing_argument("CMD", "pgo sample"));
    };
    let duration_secs = m
        .text("--duration")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(10)
        .max(1);
    let target = m.text("--target").unwrap_or(host_triple()).to_owned();
    let (_root, depot) = match ensure_writable_depot(ctx) {
        Ok(pair) => pair,
        Err(code) => return code,
    };
    let work_dir = match make_temp_dir("sample") {
        Ok(dir) => dir,
        Err(e) => return pgo_err(ctx, format!("cannot create temporary PGO sample dir: {e}"), None),
    };

    let sampled = collect_os_sample(&ctx.cwd, prog, cmd_args, &work_dir, duration_secs, &target);
    let _ = std::fs::remove_dir_all(&work_dir);

    let profile = match sampled {
        Ok(prof) => prof,
        Err((msg, hint)) => return pgo_err(ctx, msg, hint),
    };
    if profile.is_empty() {
        return pgo_err(
            ctx,
            "sampler captured 0 function samples",
            Some("run a longer workload or increase --duration"),
        );
    }

    let ws_key = resolve_workspace_key(ctx);
    let entry = match depot.write_pgo(&ws_key, &target, &profile) {
        Ok(entry) => entry,
        Err(e) => return depot_err(ctx, "pgo sample", e),
    };
    print_stored_summary("sampled", &entry);
    RunCode::OK
}

#[cfg(target_os = "macos")]
fn collect_os_sample(
    cwd: &Path,
    prog: &OsStr,
    cmd_args: &[std::ffi::OsString],
    work_dir: &Path,
    duration_secs: u64,
    target: &str,
) -> Result<WzPgoProfile, (String, Option<&'static str>)> {
    let sample_file = work_dir.join("macos-sample.txt");
    let mut child = Command::new(prog)
        .args(cmd_args)
        .current_dir(cwd)
        .spawn()
        .map_err(|e| (format!("cannot run `{}`: {e}", Path::new(prog).display()), None))?;
    let pid = child.id();
    let sampler_bin = if Path::new("/usr/bin/sample").is_file() {
        "/usr/bin/sample"
    } else {
        "sample"
    };
    let sample_out = Command::new(sampler_bin)
        .arg(pid.to_string())
        .arg(duration_secs.to_string())
        .arg("-file")
        .arg(&sample_file)
        .output();
    let child_status = child
        .wait()
        .map_err(|e| (format!("failed waiting on sampled command: {e}"), None))?;
    if !child_status.success() {
        return Err((
            format!(
                "sampled command `{}` exited with status {}",
                Path::new(prog).display(),
                child_status.code().unwrap_or(1)
            ),
            None,
        ));
    }
    match sample_out {
        Ok(_) if sample_file.is_file() => {
            let text = std::fs::read_to_string(&sample_file)
                .map_err(|e| (format!("cannot read sample output: {e}"), None))?;
            Ok(parse_macos_sample_text(&text, target))
        }
        Ok(out) => {
            let detail = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            Err((
                format!("macOS `sample` failed: {detail}"),
                Some("ensure Xcode Command Line Tools are installed and the workload runs long enough to sample"),
            ))
        }
        Err(e) => Err((
            format!("cannot run macOS `sample`: {e}"),
            Some("install Xcode Command Line Tools or use `whizzler pgo record`"),
        )),
    }
}

#[cfg(target_os = "linux")]
fn collect_os_sample(
    cwd: &Path,
    prog: &OsStr,
    cmd_args: &[std::ffi::OsString],
    work_dir: &Path,
    _duration_secs: u64,
    target: &str,
) -> Result<WzPgoProfile, (String, Option<&'static str>)> {
    let perf_data = work_dir.join("perf.data");
    let mut status = Command::new("perf")
        .args(["record", "-e", "cycles:u", "-j", "any,u", "-o"])
        .arg(&perf_data)
        .arg("--")
        .arg(prog)
        .args(cmd_args)
        .current_dir(cwd)
        .status()
        .map_err(|e| (format!("cannot run `perf record`: {e}"), Some("install linux perf or use `whizzler pgo record`")))?;
    if !status.success() && !perf_data.is_file() {
        // Retry without LBR (`-j any,u`) for VMs/containers that expose cycles without branch stacks.
        status = Command::new("perf")
            .args(["record", "-e", "cycles:u", "-o"])
            .arg(&perf_data)
            .arg("--")
            .arg(prog)
            .args(cmd_args)
            .current_dir(cwd)
            .status()
            .map_err(|e| (format!("cannot run `perf record`: {e}"), None))?;
    }
    if !status.success() {
        return Err((format!("`perf record` exited with status {}", status.code().unwrap_or(1)), None));
    }
    let script = Command::new("perf")
        .args(["script", "-i"])
        .arg(&perf_data)
        .args(["-F", "comm,pid,time,period,event,ip,sym,dso,srcline,brstack"])
        .output()
        .map_err(|e| (format!("cannot run `perf script`: {e}"), None))?;
    if !script.status.success() {
        let detail = String::from_utf8_lossy(&script.stderr).trim().to_owned();
        return Err((format!("`perf script` failed: {detail}"), None));
    }
    let text = String::from_utf8_lossy(&script.stdout);
    Ok(parse_perf_script_text(&text, target))
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn collect_os_sample(
    _cwd: &Path,
    _prog: &OsStr,
    _cmd_args: &[std::ffi::OsString],
    _work_dir: &Path,
    _duration_secs: u64,
    _target: &str,
) -> Result<WzPgoProfile, (String, Option<&'static str>)> {
    Err((
        "OS sampling (`whizzler pgo sample`) is currently supported on macOS and Linux".to_owned(),
        Some("use `whizzler pgo record -- <cmd>` or `whizzler pgo import <file>` on this platform"),
    ))
}

// ---- import ----------------------------------------------------------------------------

pub fn pgo_import(ctx: &Ctx, m: &Matches) -> RunCode {
    let Some(raw_path) = m.positionals.first() else {
        return ctx.voice.usage(&lines::missing_argument("FILE", "pgo import"));
    };
    let path = whizzler_depot::absolutise_cli_path(raw_path, &ctx.cwd);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) => return pgo_err(ctx, format!("cannot read {}: {e}", path.display()), None),
    };
    let explicit_target = m.text("--target").filter(|t| !t.is_empty());
    let default_target = explicit_target.unwrap_or(host_triple());
    let mut profile = match parse_imported_profile(&bytes, default_target) {
        Ok(prof) => prof,
        Err(msg) => return pgo_err(ctx, msg, None),
    };
    let effective_target = explicit_target
        .map(str::to_owned)
        .or_else(|| (!profile.target_triple.is_empty()).then(|| profile.target_triple.clone()))
        .unwrap_or_else(|| host_triple().to_owned());
    profile.target_triple = effective_target.clone();

    let (_root, depot) = match ensure_writable_depot(ctx) {
        Ok(pair) => pair,
        Err(code) => return code,
    };
    let ws_key = resolve_workspace_key(ctx);
    let entry = match depot.write_pgo(&ws_key, &effective_target, &profile) {
        Ok(entry) => entry,
        Err(e) => return depot_err(ctx, "pgo import", e),
    };
    print_stored_summary("imported", &entry);
    RunCode::OK
}

// ---- info ------------------------------------------------------------------------------

pub fn pgo_info(ctx: &Ctx, m: &Matches) -> RunCode {
    let format = text_or_json(m);
    let choice = locate_root(&ctx.cwd);
    let entries = match inspect_root(&choice.path) {
        RootState::Missing | RootState::Empty => Vec::new(),
        RootState::Foreign { why } => return ctx.voice.failure(&lines::not_a_depot(&choice.path, &why)),
        RootState::Ready => match Depot::at(&choice.path).list_pgo() {
            Ok(list) => list,
            Err(e) => return depot_err(ctx, "pgo info", e),
        },
    };
    match format {
        ReportFormat::Json => {
            let profiles: Vec<serde_json::Value> = entries
                .iter()
                .map(|e| {
                    serde_json::json!({
                        "digest": e.digest,
                        "mode": e.kind.as_str(),
                        "target": e.target,
                        "workspace": e.workspace_key,
                        "functions": e.functions,
                        "bytes": e.bytes,
                        "created_secs": e.created_secs,
                        "path": e.path.to_string_lossy(),
                    })
                })
                .collect();
            print_json(&serde_json::json!({
                "root": choice.path.to_string_lossy(),
                "profiles": profiles,
            }));
        }
        _ => {
            if entries.is_empty() {
                crate::voice::put_line(&format!("no PGO profiles stored in {}", choice.path.display()));
            } else {
                crate::voice::put_line(&format!("depot      {}", choice.path.display()));
                for e in &entries {
                    let short = &e.digest[..16.min(e.digest.len())];
                    crate::voice::put_line(&format!(
                        "  {:6}  {:26}  {}…  {:>6} fn(s)  {:>9}  {}",
                        e.kind.as_str(),
                        e.target,
                        short,
                        e.functions,
                        iec_size(e.bytes),
                        e.workspace_key,
                    ));
                }
            }
        }
    }
    RunCode::OK
}

// ---- clear -----------------------------------------------------------------------------

pub fn pgo_clear(ctx: &Ctx, m: &Matches) -> RunCode {
    let clear_all = m.has("--all");
    let choice = locate_root(&ctx.cwd);
    match inspect_root(&choice.path) {
        RootState::Missing | RootState::Empty => {
            crate::voice::put_line("removed 0 PGO profile(s)");
            return RunCode::OK;
        }
        RootState::Foreign { why } => return ctx.voice.failure(&lines::not_a_depot(&choice.path, &why)),
        RootState::Ready => {}
    }
    let depot = Depot::at(&choice.path);
    let ws_key = (!clear_all).then(|| resolve_workspace_key(ctx));
    let removed = match depot.clear_pgo(ws_key.as_deref()) {
        Ok(n) => n,
        Err(e) => return depot_err(ctx, "pgo clear", e),
    };
    crate::voice::put_line(&format!("removed {removed} PGO profile(s)"));
    RunCode::OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_runtime::pgo::{WzPgoInstrRecord, WzPgoKind};

    #[test]
    fn import_parser_accepts_wzpgo_macos_sample_and_perf_script_and_rejects_corrupt() {
        let mut prof = WzPgoProfile::new_instr("aarch64-apple-darwin");
        prof.instr_records.push(WzPgoInstrRecord {
            normalized_symbol: "hot_fn".into(),
            cfg_hash: 99,
            entry_count: 250,
            block_counts: vec![(0, 250)],
            edge_counts: vec![],
        });
        let raw = prof.encode();
        let decoded = parse_imported_profile(&raw, "x86_64-unknown-linux-gnu").unwrap();
        assert_eq!(decoded, prof);

        // Corrupt .wzpgo fails closed on BLAKE3 checksum.
        let mut bad = raw.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0x01;
        assert!(parse_imported_profile(&bad, "aarch64-apple-darwin").is_err());

        // macOS sample text parses cleanly.
        let mac_text = "Call graph:\n    120 _hot_loop  (in myapp) + 16  [0x1000]  src/lib.rs:42\n";
        let mac = parse_imported_profile(mac_text.as_bytes(), "aarch64-apple-darwin").unwrap();
        assert_eq!(mac.kind, WzPgoKind::Sample);
        assert_eq!(mac.sample_records.len(), 1);
        assert_eq!(mac.sample_records[0].normalized_symbol, "hot_loop");

        // Linux perf script text parses cleanly.
        let perf_text = "myapp 1234 1.000: 10000 cycles:u:\n    55555100 hot_parse+0x10 (/bin/myapp)\n";
        let perf = parse_imported_profile(perf_text.as_bytes(), "x86_64-unknown-linux-gnu").unwrap();
        assert_eq!(perf.kind, WzPgoKind::Sample);
        assert_eq!(perf.sample_records.len(), 1);
        assert_eq!(perf.sample_records[0].normalized_symbol, "hot_parse");

        // Garbage text fails cleanly.
        assert!(parse_imported_profile(b"hello world nothing here", "aarch64-apple-darwin").is_err());
    }
}
