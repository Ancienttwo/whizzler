//! Speculative single-unit check/Clippy. Cargo owns the baseline and all of
//! its outputs. A trial emits into a disposable directory and never changes
//! Cargo's fingerprints, artifacts, dep-info, or incremental state.
mod extent;
mod queries;
mod verify;

use super::{
    HotCue, HotState, PreflightStop, gather_state_with, list_gears, recipe::SourceStamp,
    validate_hot_state,
};
use crate::pool::berth::inode_stamp;
use crate::rustcwrap::{UnitJob, depinfo, invocation::read_rustc_line};
use crate::seams::{BuildPlan, Ctx};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub(crate) const SHELF: &str = "__WHIZZLER_ANALYSIS_SHELF";
const HASH_FLAG: &str = "-Zsrc-hash-algorithm=sha256";

pub(crate) fn eligible(ctx: &Ctx, plan: &BuildPlan) -> bool {
    !ctx.knobs.hotedit_off
        && plan.depot.is_some()
        && [
            "CARGO_BUILD_TARGET",
            "RUSTFLAGS",
            "CARGO_ENCODED_RUSTFLAGS",
            "CARGO_BUILD_RUSTFLAGS",
            "RUSTC_WORKSPACE_WRAPPER",
            "CLIPPY_CONF_DIR",
            "CARGO_TERM_VERBOSE",
            "RUSTC_LOG",
        ]
        .iter()
        .all(|k| plan.env.present_value(k).is_none())
        && simple_command(&plan.cargo_words)
}

// The layout selector inserts one private --config immediately after the
// subcommand. Never take over commands requesting other output or effects.
fn simple_command(words: &[std::ffi::OsString]) -> bool {
    let [verb, config, layout, args @ ..] = words else {
        return false;
    };
    if !matches!(verb.to_str(), Some("check" | "c" | "clippy"))
        || config != "--config"
        || !layout
            .to_str()
            .is_some_and(|v| v.starts_with("build.build-dir="))
    {
        return false;
    }
    let mut lib = false;
    let mut args = args.iter();
    while let Some(w) = args.next() {
        match w.to_str() {
            Some("--lib") => lib = true,
            Some("--locked" | "--offline" | "--frozen") => {}
            Some("-p" | "--package")
                if args
                    .next()
                    .is_some_and(|s| s.to_str().is_some_and(|x| !x.starts_with('-'))) => {}
            Some("-j" | "--jobs")
                if args
                    .next()
                    .is_some_and(|s| s.to_str().is_some_and(positive)) => {}
            Some(w)
                if w.strip_prefix("-j")
                    .or_else(|| w.strip_prefix("--jobs="))
                    .is_some_and(positive) => {}
            Some("--") if verb == "clippy" => {
                return lib
                    && args.next().is_some_and(|s| s == "--cap-lints=warn")
                    && args.next().is_none();
            }
            _ => return false,
        }
    }
    lib
}

fn positive(s: &str) -> bool {
    s.parse::<usize>().is_ok_and(|n| n > 0)
}

fn metadata_path(job: &UnitJob<'_>) -> Option<PathBuf> {
    let line = job.line;
    let out = line.out_dir.as_ref()?;
    let shelf = Path::new(job.base_env.present_value(SHELF)?);
    if !out.starts_with(shelf)
        || !line.only_rlib()
        || line.test_harness
        || line.out_file.is_some()
        || line.emits != ["dep-info", "metadata"]
        || !line.incremental()
        || job.plugin_unit
        || !job.dress.os_flags.is_empty()
        || line.has_unstable("src-hash-algorithm")
        || !job
            .cwd
            .join(line.input.as_ref()?)
            .starts_with(job.handoff.tree_top.as_ref()?)
    {
        return None;
    }
    Some(out.join(format!("lib{}.rmeta", line.artifact_stem()?)))
}

pub(crate) fn prepare(job: &UnitJob<'_>, flags: &mut Vec<String>) -> Option<PathBuf> {
    let meta = metadata_path(job)?;
    flags.push(HASH_FLAG.into());
    Some(meta)
}

fn tool_bin_name(stem: &str) -> String {
    format!("{stem}{}", std::env::consts::EXE_SUFFIX)
}

fn recipe_env(key: &str) -> bool {
    key.starts_with("CARGO_PKG_")
        || key.starts_with("CARGO_MANIFEST_")
        || matches!(
            key,
            "OUT_DIR"
                | "CARGO_CRATE_NAME"
                | "CARGO_PRIMARY_PACKAGE"
                | "CARGO_BIN_NAME"
                | "CLIPPY_ARGS"
                | "__CLIPPY_INTERNAL_ARGS"
                | "CLIPPY_CONF_DIR"
                | "DYLD_FALLBACK_LIBRARY_PATH"
                | "LD_LIBRARY_PATH"
                | "PATH"
        )
        || (cfg!(windows)
            && (key.eq_ignore_ascii_case("PATH")
                || key.eq_ignore_ascii_case("SystemRoot")))
}

pub(crate) fn record_unit(job: &UnitJob<'_>, flags: &[String], meta: &Path) {
    let env: serde_json::Map<_, _> = job
        .dress
        .env
        .as_pairs()
        .iter()
        .filter_map(|(k, v)| {
            let k = k.to_str()?;
            recipe_env(k).then_some((k.to_owned(), Value::from(v.to_str()?)))
        })
        .collect();
    let Ok((digest, _)) = whizzler_depot::digest_file(meta) else {
        return;
    };
    let record = json!({"meta":digest.as_str(),"cwd":job.cwd,"args":job.line.words,"flags":flags,
        "tools":job.programs,"env":env,"extra":crate::rustcwrap::postunit::depinfo_additions(job)});
    let _ = whizzler_depot::swap_in_owner_note(
        &meta.with_extension("wz-analysis"),
        record.to_string().as_bytes(),
    );
}

pub(crate) struct Analysis {
    dir: PathBuf,
    cue: HotCue,
    // Only this rustc version has a verified metadata layout. Other compilers
    // still need source stamps to catch changes hidden from Cargo's mtime check.
    pub(crate) can_verify: bool,
}

fn trace(ctx: &Ctx, why: &str) {
    if ctx.knobs.hotedit_explain {
        eprintln!("[wz note] analysis: {why}");
    }
}

impl Analysis {
    pub(crate) fn new(plan: &BuildPlan, shape: String) -> Self {
        Self {
            dir: plan.shelf.join(".wz-analysis").join(&shape),
            can_verify: plan.nightly_ok && plan.compiler_banner.contains("8eb778d04"),
            cue: HotCue {
                shape: Some(shape),
                started: SystemTime::now(),
            },
        }
    }

    pub(crate) fn record(&self, ctx: &Ctx, plan: &BuildPlan) {
        if !self.can_verify && super::state::hot_state_file(&self.dir).is_file() {
            return;
        }
        if self.capture(ctx, plan).is_none() {
            trace(ctx, "not recorded");
        }
    }

    fn capture(&self, ctx: &Ctx, plan: &BuildPlan) -> Option<()> {
        let listing = list_gears(ctx, plan).or_else(|| {
            trace(ctx, "no cargo listing");
            None
        })?;
        let mut warnings = Vec::new();
        let mut success = false;
        for line in listing.split(|c| *c == b'\n').filter(|s| !s.is_empty()) {
            let v: Value = serde_json::from_slice(line).ok()?;
            match v["reason"].as_str()? {
                "compiler-message" if v["message"]["level"] == "warning" => {
                    warnings.push((
                        v["target"]["name"].as_str()?.to_owned(),
                        v["message"]["rendered"].as_str()?.to_owned(),
                    ));
                }
                "compiler-artifact" if v["fresh"] == true => {}
                "build-script-executed" => {}
                "build-finished" => success = v["success"] == true,
                _ => return None,
            }
        }
        if !success {
            return None;
        }
        let mut state = gather_state_with(
            ctx,
            plan,
            self.cue.shape.clone()?,
            &listing,
            self.cue.started,
            &[],
            None,
        )
        .or_else(|| {
            trace(ctx, "incomplete input graph");
            None
        })?;
        if state.gears.is_empty() || state.sources.is_empty() || !state.open_packages.is_empty() {
            return None;
        }
        if !self.can_verify {
            whizzler_depot::mint_owner_dirs(&self.dir).ok()?;
            return state.write(&self.dir).ok();
        }
        let mut files = std::collections::BTreeMap::new();
        for file in [
            plan.rustc.clone(),
            plan.cargo.clone(),
            plan.rustc.with_file_name(tool_bin_name("clippy-driver")),
            plan.rustc.with_file_name(tool_bin_name("cargo-clippy")),
        ] {
            files.insert(file.clone(), inode_stamp(&file));
        }
        let tree = Path::new(plan.env.present_value(crate::envplan::names::TREE_TOP)?);
        for unit in whizzler_depot::listed_units(&listing) {
            for file in &unit.filenames {
                if !file.is_file() {
                    return None;
                }
                files.insert(file.clone(), inode_stamp(file));
            }
            if unit.local {
                let dep = unit.dep_info?;
                // gather_state_with excludes generated files under target.
                // An include! from OUT_DIR is still an input.
                for input in whizzler_depot::dep_info_inputs(&dep).ok()? {
                    let path = tree.join(input);
                    if path.starts_with(&plan.yard) {
                        if !path.is_file() {
                            return None;
                        }
                        files
                            .entry(path.clone())
                            .or_insert_with(|| inode_stamp(&path));
                    }
                }
                for file in &unit.filenames {
                    if file.extension().is_some_and(|ext| ext == "rmeta") {
                        let note = file.with_extension("wz-analysis");
                        files.insert(note.clone(), inode_stamp(&note));
                    }
                }
                files.insert(dep.clone(), inode_stamp(&dep));
                if plan.subcommand == "clippy" {
                    for dir in unit.package_dir.ancestors() {
                        for name in [".clippy.toml", "clippy.toml"] {
                            let path = dir.join(name);
                            files
                                .entry(path.clone())
                                .or_insert_with(|| inode_stamp(&path));
                        }
                    }
                }
            }
        }
        let manifest = ctx.cwd.join("Cargo.toml");
        state
            .pinned
            .push((manifest.clone(), SourceStamp::of(&manifest)));
        whizzler_depot::mint_owner_dirs(&self.dir).ok()?;
        let snapshot = json!({"state":state.render(),"warnings":warnings,"files":files});
        whizzler_depot::swap_in_owner_note(
            &self.dir.join("baseline.json"),
            snapshot.to_string().as_bytes(),
        )
        .ok()?;
        trace(ctx, &format!("recorded {} units", state.gears.len()));
        Some(())
    }

    pub(crate) fn hit(&self, ctx: &Ctx, plan: &BuildPlan) -> bool {
        if !self.can_verify {
            // Always let Cargo run. Refresh the stamps after a successful edit
            // without issuing a second listing on unchanged invocations.
            if let Some(state) = HotState::read(&self.dir)
                && (state.first_pinned_change().is_some() || !state.changed_sources_in(&self.dir).is_empty())
            {
                super::invalidate_spoofed_fingerprints_with(&plan.shelf, &self.dir, Some(&state));
                let _ = fs::remove_file(super::state::hot_state_file(&self.dir));
            }
            return false;
        }
        let path = self.dir.join("baseline.json");
        let Some(v) = fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        else {
            return false;
        };
        let Some(state) = v["state"].as_str().and_then(HotState::parse) else {
            return false;
        };
        if self.try_hit(ctx, plan, &state, &v).is_some() {
            return true;
        }
        // Cargo's default mtime check would miss an editor replacing a file
        // and preserving its timestamp. The old stamps are still available here.
        super::invalidate_spoofed_fingerprints_with(&plan.shelf, &self.dir, Some(&state));
        // A compiler error must not leave an old success for the next call.
        let _ = fs::remove_file(path);
        false
    }

    fn try_hit(&self, ctx: &Ctx, plan: &BuildPlan, state: &HotState, v: &Value) -> Option<()> {
        let current = || {
            v["files"].as_object().is_some_and(|m| {
                m.iter()
                    .all(|(file, s)| s.as_str() == Some(&inode_stamp(Path::new(file))))
            })
        };
        let changed = match validate_hot_state(ctx, plan, &self.cue, &self.dir, state) {
            Ok((changed, _)) => changed,
            Err(PreflightStop::Unchanged) => Vec::new(),
            Err(PreflightStop::Holdback(reason)) => {
                super::explain(ctx, &reason);
                return None;
            }
        };
        if !current() {
            trace(ctx, "outputs changed");
            return None;
        }
        let warnings = v["warnings"].as_array()?;
        let label = match changed.as_slice() {
            [] => "unchanged",
            &[at] => {
                let mut affected = state.gears.iter().filter(|g| g.inputs.contains(&at));
                let unit = affected.next()?;
                if affected.next().is_some() || warnings.iter().any(|w| w[0] == unit.name) {
                    return None;
                }
                let [meta] = unit.outputs.as_slice() else {
                    return None;
                };
                let (source, old) = &state.sources[at];
                let now = SourceStamp::of(source)?;
                let old = old.as_ref()?;
                if !self
                    .verify(ctx, plan, meta, source, old, &now)
                    .unwrap_or(false)
                {
                    trace(ctx, "compiler output differs or is not verifiable");
                    return None;
                }
                if !now.matches(source)
                    || !current()
                    || !matches!(validate_hot_state(ctx,plan,&self.cue,&self.dir,state),Ok((again,_)) if again==changed)
                {
                    return None;
                }
                &unit.name
            }
            _ => return None,
        };
        // Cargo lists host and target copies separately in JSON but prints
        // a single copy of each distinct rendered diagnostic.
        let mut seen = std::collections::HashSet::new();
        let rendered = warnings
            .iter()
            .map(|w| w[1].as_str())
            .filter(|message| message.is_none_or(|s| seen.insert(s)))
            .collect::<Option<String>>()?;
        eprint!("{rendered}");
        trace(
            ctx,
            &format!("verified {label}, {} local units", state.gears.len()),
        );
        Some(())
    }

    fn verify(
        &self,
        ctx: &Ctx,
        plan: &BuildPlan,
        meta: &Path,
        source: &Path,
        old: &SourceStamp,
        now: &SourceStamp,
    ) -> Option<bool> {
        let raw = fs::read(meta.with_extension("wz-analysis")).ok()?;
        let job: Value = serde_json::from_slice(&raw).ok()?;
        if job["cwd"] != plan.ctx_cwd.to_str()?
            || job["meta"] != whizzler_depot::digest_file(meta).ok()?.0.as_str()
        {
            return None;
        }
        let tools: Vec<PathBuf> = serde_json::from_value(job["tools"].clone()).ok()?;
        let clippy = plan.rustc.with_file_name(tool_bin_name("clippy-driver"));
        match tools.as_slice() {
            [r] if r == &plan.rustc && plan.subcommand == "check" => {}
            [c, r] if r == &plan.rustc && c == &clippy && plan.subcommand == "clippy" => {}
            _ => return None,
        }
        let mut args: Vec<String> = serde_json::from_value(job["args"].clone()).ok()?;
        let flags: Vec<String> = serde_json::from_value(job["flags"].clone()).ok()?;
        let line = read_rustc_line(args.clone())?;
        if !line.only_rlib()
            || line.emits != ["dep-info", "metadata"]
            || line.out_file.is_some()
            || line.out_dir.as_deref() != meta.parent()
            || !flags.iter().any(|f| f == HASH_FLAG)
        {
            return None;
        }
        let old_dep = fs::read_to_string(line.depinfo_path()?).ok()?;
        let temp = self.dir.join(crate::session::mint_token_hex());
        fs::create_dir(&temp).ok()?;
        let _guard = Scratch(temp.clone());
        let pos = args.iter().position(|a| a == "--out-dir")?;
        *args.get_mut(pos + 1)? = temp.to_str()?.to_owned();
        let inc = self.dir.join("queries").join(meta.file_stem()?);
        for word in &mut args {
            if word.starts_with("incremental=") {
                *word = format!("incremental={}", inc.to_str()?);
            }
        }
        let adjusted = read_rustc_line(args.clone())?;
        if adjusted.knob("incremental") != inc.to_str() {
            return None;
        }
        let mut env = plan.env.clone();
        for (key, val) in job["env"].as_object()? {
            if !recipe_env(key) {
                return None;
            }
            env.set(key, val.as_str()?);
        }
        let a = fs::read(meta).ok()?;
        let control = if old.len != now.len {
            verify::contains_baseline(&a, source, old)?;
            let ctl = extent::prepare(source, old, now)?;
            let path = temp.join("reference.rs");
            fs::write(&path, ctl.text).ok()?;
            Some((ctl.offset, SourceStamp::of(&path)?, path))
        } else {
            None
        };
        // Reuse queries only as a compiler input. All checks below still
        // run, including the byte comparison against the Cargo baseline.
        if control.is_none()
            && !inc.exists()
            && let (Some(root), Some(name)) = (line.knob("incremental"), line.crate_name.as_deref())
            && Path::new(root) == plan.shelf.join("incremental")
            && queries::seed(Path::new(root), name, meta, &temp, &inc).is_some()
        {
            trace(ctx, "seeded private compiler queries");
        }
        let observe =
            |mode: &str, first: &std::ffi::OsStr, second: &str| -> Option<std::process::Output> {
                let bin = crate::pool::launch::seek_whizzlerd(
                    ctx.knobs.pool_exe.as_deref(),
                    &ctx.self_exe,
                    &ctx.home,
                )?;
                let root = plan.rustc.parent()?.parent()?;
                let mut scope = std::process::Command::new(bin);
                env.apply(&mut scope);
                let (lib, lib_dirs): (&str, Vec<PathBuf>) = if cfg!(target_os = "macos") {
                    ("DYLD_LIBRARY_PATH", vec![root.join("lib")])
                } else if cfg!(windows) {
                    ("PATH", vec![root.join("bin"), root.join("lib")])
                } else {
                    ("LD_LIBRARY_PATH", vec![root.join("lib")])
                };
                let paths = lib_dirs
                    .into_iter()
                    .chain(env.get(lib).into_iter().flat_map(std::env::split_paths));
                // The reference compiler must never write into the trial,
                // even when the two are running concurrently.
                let dir = temp.join("scope");
                fs::create_dir_all(&dir).ok()?;
                let scope_inc = dir.join("inc");
                let scope_inc = scope_inc.to_str()?;
                let mut private = args.clone();
                private[pos + 1] = dir.to_str()?.to_owned();
                for word in &mut private {
                    if word.starts_with("incremental=") {
                        *word = format!("incremental={scope_inc}");
                    }
                }
                scope
                    .env(lib, std::env::join_paths(paths).ok()?)
                    .current_dir(&plan.ctx_cwd)
                    .arg(mode)
                    .arg(source.canonicalize().ok()?)
                    .arg(first)
                    .arg(second)
                    .arg(&plan.rustc)
                    .args(private)
                    .args(flags.iter().filter(|s| !s.starts_with("-Zthreads=")))
                    .arg("-Zthreads=1")
                    .arg("--sysroot")
                    .arg(root);
                if plan.subcommand == "clippy" {
                    scope.args(["--cfg", "clippy"]);
                }
                scope.output().ok()
            };
        let scope_check = |offset: usize, literal: &str| -> Option<bool> {
            let output = observe(
                "--analysis-local-const",
                std::ffi::OsStr::new(&offset.to_string()),
                literal,
            )?;
            Some(
                output.status.success()
                    && output.stdout == b"wz-local-const-v1\n"
                    && output.stderr.is_empty(),
            )
        };
        // Save just the location of the last verified literal. It lets us
        // overlap expansion with the next trial, never reuse a proof. A stale
        // hint cannot authorize reuse, since both the offset and bytes must
        // match what the independent metadata comparison found this time.
        let hint = self.dir.join(format!(
            "{}.literal",
            super::recipe::hex_encode_32(old.content_hash?)
        ));
        let predicted = if control.is_none() {
            read_hint(&hint, source)
        } else {
            None
        };
        let mut cmd = std::process::Command::new(&tools[0]);
        env.apply(&mut cmd);
        cmd.args(&tools[1..])
            .args(&args)
            .args(&flags)
            .current_dir(&plan.ctx_cwd);
        let (out, early) = if let Some((offset, _, path)) = &control {
            std::thread::scope(|threads| {
                let trial = threads.spawn(move || cmd.output());
                let reference =
                    observe("--analysis-control", path.as_os_str(), &offset.to_string());
                let out = trial.join().ok()?.ok()?;
                let reference = reference?;
                if !reference.status.success() || reference.stdout != b"wz-analysis-control-v1\n" {
                    trace(ctx, "reference rejected");
                    return None;
                }
                silent(&reference.stderr)?;
                Some((out, None))
            })?
        } else if let Some((offset, ref literal)) = predicted {
            std::thread::scope(|threads| {
                let trial = threads.spawn(move || cmd.output());
                let early = scope_check(offset, literal);
                Some((trial.join().ok()?.ok()?, early))
            })?
        } else {
            (cmd.output().ok()?, None)
        };
        if !out.status.success() || !out.stdout.is_empty() {
            return None;
        }
        silent(&out.stderr)?;
        let fresh = fs::read_to_string(adjusted.depinfo_path()?).ok()?;
        let old_info = depinfo::read_depinfo(&old_dep);
        let extra: Vec<(String, Option<String>)> =
            serde_json::from_value(job["extra"].clone()).ok()?;
        let tree = Path::new(plan.env.present_value(crate::envplan::names::TREE_TOP)?);
        let fresh = depinfo::unremap_workspace(&depinfo::add_env_deps(&fresh, &extra), Some(tree));
        let new_info = depinfo::read_depinfo(&fresh);
        if old_info.inputs != new_info.inputs || old_info.env_deps != new_info.env_deps {
            return None;
        }
        let b = fs::read(temp.join(meta.file_name()?)).ok()?;
        if let Some((_, projected, _)) = control {
            let reference = fs::read(temp.join("scope").join(meta.file_name()?)).ok()?;
            trace(ctx, "comparing compiler reference at new line width");
            return Some(matches!(
                verify::compare(&reference, &b, source, &projected, now),
                Some(verify::Difference::Body)
            ));
        }
        match verify::compare(&a, &b, source, old, now)? {
            verify::Difference::Body => Some(true),
            verify::Difference::LocalCandidate { offset, literal } => {
                if predicted
                    .as_ref()
                    .is_some_and(|(i, n)| *i == offset && *n == literal)
                {
                    return early;
                }
                if scope_check(offset, &literal)? {
                    let _ = whizzler_depot::swap_in_owner_note(
                        &hint,
                        format!("{} {}", offset, literal.len()).as_bytes(),
                    );
                    Some(true)
                } else {
                    None
                }
            }
        }
    }
}

fn silent(stderr: &[u8]) -> Option<()> {
    for message in stderr.split(|b| *b == b'\n').filter(|s| !s.trim_ascii().is_empty()) {
        let msg: Value = serde_json::from_slice(message).ok()?;
        if msg["$message_type"] != "artifact"
            && !msg["unused_extern_names"]
                .as_array()
                .is_some_and(Vec::is_empty)
            && !msg["future_incompat_report"]
                .as_array()
                .is_some_and(Vec::is_empty)
        {
            return None;
        }
    }
    Some(())
}

fn read_hint(hint: &Path, source: &Path) -> Option<(usize, String)> {
    let text = fs::read_to_string(hint).ok()?;
    let (offset, len) = text.split_once(' ')?;
    let offset = offset.parse::<usize>().ok()?;
    let len = len.parse::<usize>().ok()?;
    if !(1..=20).contains(&len) {
        return None;
    }
    let bytes = fs::read(source).ok()?;
    let digits = bytes.get(offset..offset.checked_add(len)?)?;
    digits
        .iter()
        .all(u8::is_ascii_digit)
        .then(|| (offset, String::from_utf8_lossy(digits).into_owned()))
}

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::{eligible, recipe_env, simple_command, tool_bin_name};
    use crate::envplan::child::ConductorEnv;
    use crate::envplan::knobs::Knobs;
    use crate::seams::{BuildPlan, Ctx};
    use crate::voice::Voice;
    use std::path::PathBuf;

    #[test]
    fn only_plain_library_analysis_has_replayable_output() {
        let eligible_cmd =
            |v: &str| simple_command(&v.split_whitespace().map(Into::into).collect::<Vec<_>>());
        let base = "clippy --config build.build-dir=private --locked -p package --lib";
        assert!(eligible_cmd(base));
        assert!(eligible_cmd(&format!("{base} -j 10 -- --cap-lints=warn")));
        for arg in [
            "-v",
            "--fix",
            "--quiet",
            "--timings",
            "--release",
            "--message-format=json",
            "--tests",
            "-- --emit=mir",
            "-j 0",
            "-- -Dwarnings",
        ] {
            assert!(!eligible_cmd(&format!("{base} {arg}")), "{arg}");
        }
        assert!(!eligible_cmd(
            "check --config build.build-dir=private --workspace"
        ));
    }

    #[test]
    fn analysis_is_eligible_cross_platform_and_preserves_loader_env() {
        let make_ctx = |knobs: Knobs| Ctx {
            voice: Voice::for_stderr(),
            knobs,
            home: PathBuf::from("/home"),
            cwd: PathBuf::from("/ws"),
            self_exe: PathBuf::from("/bin/whizzler"),
            toolchain_arg: None,
        };
        let make_plan = || BuildPlan {
            ctx_cwd: PathBuf::from("/ws"),
            cargo: PathBuf::from("cargo"),
            rustc: PathBuf::from("rustc"),
            toolchain: "nightly".into(),
            compiler_banner: String::new(),
            host: "x86_64-pc-windows-msvc".into(),
            targets: vec![],
            profile: "dev".into(),
            yard: PathBuf::from("/ws/target"),
            shelf: PathBuf::from("/ws/target/.whizzler-check/debug"),
            yard_is_scratch: false,
            setup_print: "cfg".into(),
            engine_id: "whizzler-v2:1".into(),
            plugin: Some(PathBuf::from("plugin")),
            nightly_ok: true,
            cargo_words: vec![
                "check".into(),
                "--config".into(),
                "build.build-dir=\"private\"".into(),
                "--lib".into(),
            ],
            subcommand: "check".into(),
            env: ConductorEnv::default(),
            depot: Some(whizzler_depot::Depot::at(PathBuf::from("/depot"))),
        };
        let ok_ctx = make_ctx(Knobs::default());
        let off_ctx = make_ctx(Knobs { hotedit_off: true, ..Knobs::default() });
        let plan = make_plan();
        assert!(eligible(&ok_ctx, &plan), "speculative check/clippy must be eligible on Windows and Unix");
        assert!(!eligible(&off_ctx, &plan));

        let mut no_depot = make_plan();
        no_depot.depot = None;
        assert!(!eligible(&ok_ctx, &no_depot));

        let mut custom_flags = make_plan();
        custom_flags.env.set("RUSTFLAGS", "-Cdebuginfo=0");
        assert!(!eligible(&ok_ctx, &custom_flags));

        assert!(recipe_env("PATH"));
        if cfg!(windows) {
            assert!(recipe_env("Path"));
            assert!(recipe_env("SystemRoot"));
            assert!(recipe_env("SYSTEMROOT"));
            assert_eq!(tool_bin_name("clippy-driver"), "clippy-driver.exe");
            assert_eq!(tool_bin_name("cargo-clippy"), "cargo-clippy.exe");
        } else {
            assert_eq!(tool_bin_name("clippy-driver"), "clippy-driver");
            assert_eq!(tool_bin_name("cargo-clippy"), "cargo-clippy");
        }
    }
}
