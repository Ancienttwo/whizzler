//! The rustdoc wrapper (§2.3): on Tests commands Cargo's `RUSTDOC` is whizzler with the
//! rustdoc marker; doctests get the plugin flag when their target and panic strategy
//! can use whizzler, plus cross-linker flags, and the real rustdoc runs without the
//! wrapper's markers.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::rustcwrap::backend_choice::plugin_compiles_target;
use crate::rustcwrap::compile::{TempRspGuard, WIN_CMDLINE_SPILL_THRESHOLD, spill_args_if_needed};
use crate::rustcwrap::invocation::unfold_response_files;
use crate::seams::{BuildPlan, Ctx, RunCode};
use crate::voice::{Voice, lines};

/// The markers the wrapper strips before rustdoc runs.
const DOC_MARKERS: [&str; 3] = [names::ROLE_RUSTDOC, names::DOC_TOOL, names::DOC_CODEGEN];

/// Points doctests at the wrapper; `true` when they will carry the plugin flag.
pub fn prepare(ctx: &Ctx, plan: &BuildPlan, env: &mut ConductorEnv) -> bool {
    let Some(real) = env.present_value(names::RUSTDOC).map(PathBuf::from) else { return false };
    if real == ctx.self_exe {
        return false;
    }
    env.set(names::DOC_TOOL, real.as_os_str());
    env.set(names::RUSTDOC, ctx.self_exe.as_os_str());
    env.set(names::ROLE_RUSTDOC, "1");
    let bootstrap_off = env.text(names::RUSTC_BOOTSTRAP) == Some("-1");
    let gate_open = env.present_value(names::TC_BOOTSTRAP).is_some();
    match plan.plugin.as_ref().filter(|_| gate_open && !bootstrap_off) {
        Some(plugin) => {
            env.set(names::DOC_CODEGEN, plugin.as_os_str());
            let targets: Vec<&str> = if plan.targets.is_empty() { vec![plan.host.as_str()] } else { plan.targets.iter().map(String::as_str).collect() };
            targets.iter().all(|t| plugin_compiles_target(t))
        }
        None => {
            env.remove(names::DOC_CODEGEN);
            false
        }
    }
}

/// What the doctest flags depend on, read from the wrapper's environment.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DocSetting {
    pub host: String,
    /// The plugin path for `-Zcodegen-backend=`, when the build uses whizzler.
    pub codegen: Option<String>,
    /// `RUSTC_BOOTSTRAP=-1`: no nightly flag at all.
    pub bootstrap_off: bool,
    /// A stable toolchain: nightly flags need `RUSTC_BOOTSTRAP=1`.
    pub stable: bool,
    /// Landing pads are on for MSVC targets.
    pub msvc_unwind: bool,
}

impl DocSetting {
    fn read(env: &ConductorEnv) -> DocSetting {
        let on = |name: &str| wz_runtime::conductor::env_registry::flag_is_on(env.get(name));
        let v2 = env.text(names::GEN_ENGINE).is_some_and(|e| e.starts_with(crate::toolchain::V2_PREFIX));
        DocSetting {
            host: env.text(names::TC_HOST).unwrap_or_default().to_string(),
            codegen: env.text(names::DOC_CODEGEN).filter(|v| !v.is_empty()).map(str::to_string),
            bootstrap_off: env.text(names::RUSTC_BOOTSTRAP) == Some("-1"),
            stable: env.text(names::TC_BOOTSTRAP) != Some("nightly"),
            msvc_unwind: v2 || on(names::GEN_EH) || on(names::GEN_EH_MSVC),
        }
    }
}

/// The dressed rustdoc words, and whether the child needs `RUSTC_BOOTSTRAP=1`.
pub fn dress_doc_words(words: &[String], setting: &DocSetting) -> (Vec<String>, bool) {
    let mut out = Vec::with_capacity(words.len() + 3);
    let mut target: Option<String> = None;
    let mut panic_abort = false;
    let mut i = 0;
    while i < words.len() {
        let w = &words[i];
        let next = words.get(i + 1);
        let (flag_value, width) = match w.as_str() {
            "-Z" | "-C" | "--target" => (next.cloned(), 2),
            _ => (None, 1),
        };
        let z_value = if w == "-Z" { flag_value.clone() } else { w.strip_prefix("-Z").map(str::to_string) };
        if z_value.as_deref().is_some_and(|v| v.starts_with("codegen-backend=")) {
            // Never trust an inherited backend flag: the gate below decides.
            i += if w == "-Z" { 2 } else { 1 };
            continue;
        }
        if w == "--target" {
            target = flag_value.clone();
        } else if let Some(t) = w.strip_prefix("--target=") {
            target = Some(t.to_string());
        }
        let c_value = if w == "-C" { flag_value.clone() } else { w.strip_prefix("-C").map(str::to_string) };
        if let Some(v) = c_value.as_deref().and_then(|v| v.strip_prefix("panic=")) {
            panic_abort = v == "abort";
        }
        let take = if matches!(w.as_str(), "-C" | "--target") { width } else { 1 };
        out.extend(words[i..(i + take).min(words.len())].iter().cloned());
        i += take;
    }
    let doctests = words.iter().any(|w| w == "--test");
    let target = target.unwrap_or_else(|| setting.host.clone());
    let mut extra = Vec::new();
    let mut plugin = false;
    if doctests && !setting.bootstrap_off && let Some(codegen) = &setting.codegen {
        let unwinding = !panic_abort;
        let usable = plugin_compiles_target(&target)
            && !(target.starts_with("wasm32-") && unwinding)
            && !(target.ends_with("-windows-msvc") && unwinding && !setting.msvc_unwind);
        if usable {
            extra.push(format!("-Zcodegen-backend={codegen}"));
            plugin = true;
        }
    }
    let foreign = target != setting.host;
    if doctests && foreign {
        if matches!(target.as_str(), "x86_64-pc-windows-msvc" | "aarch64-pc-windows-msvc")
            && !setting.host.contains("-windows-")
        {
            extra.push("-Clinker=rust-lld".to_string());
        } else if ((target.ends_with("-windows-gnu") || target.ends_with("-windows-gnullvm"))
            && !setting.host.contains("-windows-"))
            || target.contains("-linux-musl")
        {
            extra.extend(["-Clinker=rust-lld".to_string(), "-Clinker-flavor=ld.lld".to_string()]);
        }
    }
    out.extend(extra);
    (out, plugin && setting.stable)
}

/// Prepares outgoing `rustdoc` arguments: unfolds incoming `@file` response files before
/// [`dress_doc_words`] (falling back to untouched raw args on non-UTF-8 or unreadable `@file`),
/// and spills long command lines to temporary `@response-file`s when `spill_threshold` is set.
fn prepare_doc_args(
    real: &Path,
    raw_args: &[OsString],
    setting: &DocSetting,
    spill_threshold: Option<usize>,
) -> (Vec<OsString>, bool, TempRspGuard) {
    let (outgoing, bootstrap) = match unfold_response_files(raw_args) {
        Some(words) => {
            let (dressed, bootstrap) = dress_doc_words(&words, setting);
            (dressed.into_iter().map(OsString::from).collect::<Vec<_>>(), bootstrap)
        }
        // Words that are not UTF-8 (or an unreadable `@file`) pass through untouched (no plugin flag).
        None => (raw_args.to_vec(), false),
    };
    if let Some(threshold) = spill_threshold {
        let refs: Vec<&OsStr> = outgoing.iter().map(OsString::as_os_str).collect();
        let (spilled, guard) = spill_args_if_needed(real, &[], &refs, threshold);
        (spilled, bootstrap, guard)
    } else {
        (outgoing, bootstrap, TempRspGuard::default())
    }
}

/// Runs one rustdoc invocation.
pub fn run(args: Vec<OsString>) -> RunCode {
    let voice = Voice::for_stderr();
    let env = ConductorEnv::inherit();
    let (real, doc_args): (PathBuf, &[OsString]) = match args.first() {
        Some(first) if crate::routing::names_rustdoc(first) => {
            let tool = env
                .present_value(names::DOC_TOOL)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(first));
            (tool, &args[1..])
        }
        _ => {
            let Some(real) = env.present_value(names::DOC_TOOL).map(PathBuf::from) else {
                return voice.failure(&lines::real_tool_missing("rustdoc"));
            };
            (real, &args[..])
        }
    };
    let setting = DocSetting::read(&env);
    let threshold = cfg!(windows).then_some(WIN_CMDLINE_SPILL_THRESHOLD);
    let (final_args, bootstrap, rsp_guard) = prepare_doc_args(&real, doc_args, &setting, threshold);
    let mut cmd = Command::new(&real);
    cmd.args(final_args);
    if bootstrap {
        cmd.env(names::RUSTC_BOOTSTRAP, "1");
    }
    for marker in DOC_MARKERS {
        cmd.env_remove(marker);
    }
    let status = cmd.status();
    drop(rsp_guard);
    match status {
        Ok(status) => RunCode::from_child_exit(status),
        Err(e) => {
            voice.say_error(&lines::spawn_failed(&real, &e.to_string()));
            RunCode::TOOL_MISSING
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().copied().map(String::from).collect()
    }

    /// `dress_doc_words` over plain string slices.
    fn dress(words: &[&str], setting: &DocSetting) -> (Vec<String>, bool) {
        dress_doc_words(&s(words), setting)
    }

    fn nightly() -> DocSetting {
        DocSetting { host: "aarch64-apple-darwin".into(), codegen: Some("/p/plugin.dylib".into()), ..DocSetting::default() }
    }

    #[test]
    fn doctool_adds_the_plugin_only_for_usable_doctests() {
        let (words, bootstrap) = dress(&["--test", "src/lib.rs", "--crate-name", "a"], &nightly());
        assert_eq!(words.last().unwrap(), "-Zcodegen-backend=/p/plugin.dylib");
        assert!(!bootstrap, "a nightly toolchain needs no bootstrap");

        let (words, _) = dress(&["src/lib.rs", "--crate-name", "a"], &nightly());
        assert!(!words.iter().any(|w| w.contains("codegen-backend")), "plain documentation keeps rustdoc's backend");

        let (words, _) = dress(&["--test", "src/lib.rs", "--target", "wasm32-unknown-unknown"], &nightly());
        assert!(!words.iter().any(|w| w.contains("codegen-backend")), "unsupported target");

        let msvc = DocSetting { host: "x86_64-pc-windows-msvc".into(), ..nightly() };
        let (words, _) = dress(&["--test", "src/lib.rs"], &msvc);
        assert!(!words.iter().any(|w| w.contains("codegen-backend")), "unwinding MSVC needs landing pads");
        let (words, _) = dress(&["--test", "src/lib.rs", "-C", "panic=abort"], &msvc);
        assert!(words.iter().any(|w| w.contains("codegen-backend")), "panic=abort is fine");
        let v2_env = ConductorEnv::from_text_pairs(&[
            (names::TC_HOST, "x86_64-pc-windows-msvc"),
            (names::DOC_CODEGEN, "/p/rustc_codegen_whizzler_v2.dll"),
            (names::TC_BOOTSTRAP, "nightly"),
            (names::GEN_ENGINE, "whizzler-v2:deadbeef"),
        ]);
        let v2_setting = DocSetting::read(&v2_env);
        assert!(v2_setting.msvc_unwind, "v2 enables native MSVC SEH unwinding for doctests");
        let (words, _) = dress(&["--test", "src/lib.rs"], &v2_setting);
        assert!(words.iter().any(|w| w == "-Zcodegen-backend=/p/rustc_codegen_whizzler_v2.dll"));

        // Windows GNU and gnullvm doctests use the plugin with unwinding without MSVC SEH gating
        // and never inject `lld-link` or `/OPT:REF`.
        for gnu_host in [
            "x86_64-pc-windows-gnu",
            "x86_64-pc-windows-gnullvm",
            "aarch64-pc-windows-gnullvm",
        ] {
            let gnu = DocSetting { host: gnu_host.into(), ..nightly() };
            let (words, _) = dress(&["--test", "src/lib.rs"], &gnu);
            assert!(words.iter().any(|w| w == "-Zcodegen-backend=/p/plugin.dylib"), "{gnu_host}: {words:?}");
            assert!(!words.iter().any(|w| w.contains("lld-link") || w.contains("OPT:REF")), "{gnu_host}: {words:?}");
        }
    }

    #[test]
    fn doctool_strips_inherited_backend_flags_and_respects_bootstrap_off() {
        let off = DocSetting { bootstrap_off: true, ..nightly() };
        let (words, bootstrap) = dress(&["--test", "-Zcodegen-backend=/x", "-Z", "codegen-backend=/y", "src/lib.rs"], &off);
        assert_eq!(words, s(&["--test", "src/lib.rs"]));
        assert!(!bootstrap);
        let stable = DocSetting { stable: true, ..nightly() };
        let (_, bootstrap) = dress(&["--test", "src/lib.rs"], &stable);
        assert!(bootstrap, "a stable toolchain gets RUSTC_BOOTSTRAP=1 with the plugin flag");
        let (_, bootstrap) = dress(&["src/lib.rs"], &stable);
        assert!(!bootstrap, "no plugin flag, no bootstrap");
    }

    #[test]
    fn doctool_adds_cross_linkers() {
        let mac = DocSetting { codegen: None, ..nightly() };
        // (target words, linker flags appended); native doctests need nothing.
        let cases: [(&[&str], &[&str]); 7] = [
            (&["--target", "x86_64-pc-windows-msvc"], &["-Clinker=rust-lld"]),
            (&["--target", "aarch64-pc-windows-msvc"], &["-Clinker=rust-lld"]),
            (&["--target", "x86_64-pc-windows-gnu"], &["-Clinker=rust-lld", "-Clinker-flavor=ld.lld"]),
            (&["--target", "x86_64-pc-windows-gnullvm"], &["-Clinker=rust-lld", "-Clinker-flavor=ld.lld"]),
            (&["--target", "aarch64-pc-windows-gnullvm"], &["-Clinker=rust-lld", "-Clinker-flavor=ld.lld"]),
            (&["--target=x86_64-unknown-linux-musl"], &["-Clinker=rust-lld", "-Clinker-flavor=ld.lld"]),
            (&["--target", "aarch64-apple-darwin"], &[]),
        ];
        for (target, appended) in cases {
            let asked = [&["--test", "src/lib.rs"], target].concat();
            let (words, _) = dress(&asked, &mac);
            assert_eq!(words, [asked.as_slice(), appended].concat(), "{target:?}");
            assert!(!words.iter().any(|w| w.contains("lld-link") || w.contains("OPT:REF")), "{target:?}: {words:?}");
        }
        // Windows host targeting ARM64 Windows or Windows GNU/gnullvm keeps the native linker (no `lld-link`).
        let win = DocSetting { host: "x86_64-pc-windows-msvc".into(), codegen: None, ..nightly() };
        for target in ["aarch64-pc-windows-msvc", "x86_64-pc-windows-gnu", "aarch64-pc-windows-gnullvm"] {
            let asked = ["--test", "src/lib.rs", "--target", target];
            let (words, _) = dress(&asked, &win);
            assert_eq!(words, s(&asked), "{target}");
        }
    }

    #[test]
    fn doctool_unfolds_response_files_before_dressing_and_spills_long_cmdlines() {
        let dir = crate::chores::burrow::scratch_den("doctool-rsp");
        let rsp1 = dir.join("one.rsp");
        let rsp2 = dir.join("two.rsp");
        std::fs::write(&rsp1, "--test\n-Zcodegen-backend=/stale.dll\n--crate-name\ndemo\n").unwrap();
        std::fs::write(&rsp2, "src/lib.rs\n-C\npanic=abort\n").unwrap();
        let mut at1 = OsString::from("@");
        at1.push(&rsp1);
        let mut at2 = OsString::from("@");
        at2.push(&rsp2);

        let stable_msvc = DocSetting {
            host: "x86_64-pc-windows-msvc".into(),
            codegen: Some("/p/plugin.dll".into()),
            stable: true,
            ..DocSetting::default()
        };
        let real = Path::new("rustdoc.exe");

        // Unfolding multiple `@rsp` files exposes `--test`, `-C panic=abort`, and strips stale `-Zcodegen-backend`.
        let (dressed, bootstrap, guard) = prepare_doc_args(real, &[at1.clone(), at2.clone()], &stable_msvc, None);
        assert!(bootstrap);
        let as_str: Vec<String> = dressed.iter().map(|w| w.to_string_lossy().into_owned()).collect();
        assert_eq!(
            as_str,
            s(&["--test", "--crate-name", "demo", "src/lib.rs", "-C", "panic=abort", "-Zcodegen-backend=/p/plugin.dll"])
        );
        drop(guard);

        // When outgoing args exceed threshold, `prepare_doc_args` spills them into a temporary `@rsp`
        // file that stays alive until the guard drops.
        let (spilled, bootstrap2, guard2) = prepare_doc_args(real, &[at1.clone(), at2], &stable_msvc, Some(20));
        assert!(bootstrap2);
        assert_eq!(spilled.len(), 1, "expected single spilled @rsp: {spilled:?}");
        let spilled_str = spilled[0].to_string_lossy().into_owned();
        let spilled_path = PathBuf::from(spilled_str.strip_prefix('@').expect("starts with @"));
        assert!(spilled_path.is_file(), "temp rsp must exist while guard is alive");
        let body = std::fs::read_to_string(&spilled_path).unwrap();
        assert!(body.contains("--test\n"), "{body}");
        assert!(body.contains("-Zcodegen-backend=/p/plugin.dll\n"), "{body}");
        assert!(!body.contains("/stale.dll"), "{body}");
        drop(guard2);
        assert!(!spilled_path.exists(), "temp rsp must be deleted when guard drops");

        // Unreadable `@rsp` fails closed (raw args untouched, no plugin flag, no bootstrap).
        let bad = vec![at1, OsString::from("@/no/such/doc.rsp")];
        let (fallback, bootstrap3, guard3) = prepare_doc_args(real, &bad, &stable_msvc, None);
        assert!(!bootstrap3);
        assert_eq!(fallback, bad);
        drop(guard3);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
