//! Host-macro notes (spec §3.6 "host-macro records", §3.7 attribution; design file table):
//! `<P>/.wz-hostmacro/<crate>-<hash>.note`, content `<backend ID>\t<reason>\n`.
//!
//! A host-side unit (proc-macro or host library) that crashed the plugin leaves a note, so
//! later builds compile it with LLVM straight away (`note`) instead of failing and retrying
//! the whole build with macros off again. A note written for another plugin is retried with
//! whizzler (`retry`) and removed once that compile succeeds (`clear`). The hash covers the
//! rustc ID and the unit's hashed arguments; `<P>` follows the plugin's profile-directory rule.

use std::path::{Path, PathBuf};

use crate::keys::{Keyer, MACRO_NOTE_TAG};

/// Directory name of the notes under the profile directory.
const NOTE_DIR_LEAF: &str = ".wz-hostmacro";

/// `<P>` for a unit whose outputs go to `out_dir`: the nearest ancestor named `debug` or
/// `release`, otherwise the output directory itself (the rlib's parent).
pub fn profile_home(out_dir: &Path) -> PathBuf {
    out_dir
        .ancestors()
        .find(|dir| dir.file_name().is_some_and(|name| name == "debug" || name == "release"))
        .unwrap_or(out_dir)
        .to_path_buf()
}

/// The note file for this unit.
pub fn macro_note_file(profile_home: &Path, krate: &str, rustc_id: &str, hashed_args: &[String]) -> PathBuf {
    let mut keyer = Keyer::new(MACRO_NOTE_TAG, false);
    keyer.field("rustc", rustc_id);
    for arg in hashed_args {
        keyer.field("arg", arg);
    }
    let (hash, _) = keyer.finish();
    let short = &hash.as_str()[..16];
    profile_home.join(NOTE_DIR_LEAF).join(format!("{krate}-{short}.note"))
}

/// A note's backend ID and reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MacroNote {
    pub engine: String,
    pub reason: String,
}

pub fn read_macro_note(file: &Path) -> Option<MacroNote> {
    let text = std::fs::read_to_string(file).ok()?;
    let (engine, reason) = text.lines().next()?.split_once('\t')?;
    Some(MacroNote { engine: engine.to_string(), reason: reason.to_string() })
}

/// Writes the note (temp sibling + rename). Errors are ignored: a missing note only costs
/// a retry on the next build.
pub fn write_macro_note(file: &Path, engine: &str, reason: &str) {
    let Some(dir) = file.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let reason = reason.replace(['\n', '\r', '\t'], " ");
    let temp = dir.join(format!(".{}.{}", file.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(), std::process::id()));
    if std::fs::write(&temp, format!("{engine}\t{reason}\n")).is_ok() && std::fs::rename(&temp, file).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

pub fn drop_macro_note(file: &Path) -> bool {
    std::fs::remove_file(file).is_ok()
}

/// Number of distinct depot variants observed under the same level-1 primary key before
/// automatically isolating a proc-macro consumer as impure (e.g. timestamp/random/network
/// macro expansion without tracked inputs).
pub const IMPURE_VARIANT_CHURN_THRESHOLD: usize = 3;

/// Isolation record for an automatically detected impure proc-macro unit:
/// `<P>/.wz-hostmacro/<crate>-<hash>.impure`, content `<reason>\t<churn_count>\n`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImpureMacroNote {
    pub reason: String,
    pub churn_count: usize,
}

/// Returns the `.impure` isolation note path for a unit.
pub fn impure_note_file(profile_home: &Path, krate: &str, rustc_id: &str, hashed_args: &[String]) -> PathBuf {
    let mut keyer = Keyer::new(MACRO_NOTE_TAG, false);
    keyer.field("impure", b"1");
    keyer.field("rustc", rustc_id);
    for arg in hashed_args {
        keyer.field("arg", arg);
    }
    let (hash, _) = keyer.finish();
    let short = &hash.as_str()[..16];
    profile_home.join(NOTE_DIR_LEAF).join(format!("{krate}-{short}.impure"))
}

pub fn read_impure_note(file: &Path) -> Option<ImpureMacroNote> {
    let text = std::fs::read_to_string(file).ok()?;
    let (reason, count) = text.lines().next()?.split_once('\t')?;
    Some(ImpureMacroNote {
        reason: reason.to_string(),
        churn_count: count.parse().ok()?,
    })
}

pub fn write_impure_note(file: &Path, reason: &str, churn_count: usize) {
    let Some(dir) = file.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let clean = reason.replace(['\n', '\r', '\t'], " ");
    let temp = dir.join(format!(
        ".{}.{}",
        file.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        std::process::id()
    ));
    if std::fs::write(&temp, format!("{clean}\t{churn_count}\n")).is_ok() && std::fs::rename(&temp, file).is_err() {
        let _ = std::fs::remove_file(&temp);
    }
}

/// Detects provably non-deterministic proc-macro expansion on a freshly compiled unit:
/// only triggers when the unit invokes a proc-macro extern (`.dylib`/`.so`/`.dll`) AND an
/// existing depot entry with the **exact same `(primary, variant)`** key (identical flags,
/// externs, source file bytes, and env-deps) recorded different compiled output hashes.
///
/// Normal source edits produce distinct `variant` keys under the same `primary` key and
/// are NEVER treated as impure.
pub fn detect_impure_macro_behavior(
    depot: &whizzler_depot::Depot,
    primary: &whizzler_depot::HexKey,
    variant: &whizzler_depot::HexKey,
    uses_proc_macro: bool,
    new_output_hashes: &[(String, whizzler_depot::HexKey)],
) -> Option<(String, usize)> {
    if !uses_proc_macro || new_output_hashes.is_empty() {
        return None;
    }
    let mut current: Vec<(String, whizzler_depot::HexKey)> = new_output_hashes.to_vec();
    current.sort_by(|a, b| a.0.cmp(&b.0));
    for found in depot.scan_units(primary) {
        if found.spot.variant == *variant {
            let mut recorded: Vec<(String, whizzler_depot::HexKey)> = found
                .record
                .outputs
                .iter()
                .map(|o| (o.rel_path.clone(), o.key))
                .collect();
            recorded.sort_by(|a, b| a.0.cmp(&b.0));
            if recorded != current {
                return Some(("non-deterministic proc-macro output for identical inputs".to_string(), 1));
            }
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notes_live_under_the_profile_dir_and_round_trip() {
        assert_eq!(profile_home(Path::new("/w/target/debug/deps")), PathBuf::from("/w/target/debug"));
        assert_eq!(profile_home(Path::new("/w/target/x86_64-apple-darwin/release/deps")), PathBuf::from("/w/target/x86_64-apple-darwin/release"));
        assert_eq!(profile_home(Path::new("/w/target/custom/deps")), PathBuf::from("/w/target/custom/deps"));

        let base = std::env::temp_dir().join(format!("wz-macronote-{}", std::process::id()));
        let args = vec!["--crate-name".to_string(), "m".to_string()];
        let file = macro_note_file(&base, "m", "r1", &args);
        assert!(file.starts_with(base.join(".wz-hostmacro")));
        assert!(file.file_name().unwrap().to_string_lossy().starts_with("m-"));
        assert_ne!(file, macro_note_file(&base, "m", "r2", &args), "another rustc, another note");
        assert_eq!(read_macro_note(&file), None);
        write_macro_note(&file, "whizzler:aa", "panicked\tbadly");
        assert_eq!(read_macro_note(&file), Some(MacroNote { engine: "whizzler:aa".into(), reason: "panicked badly".into() }));
        assert!(drop_macro_note(&file));
        assert_eq!(read_macro_note(&file), None);

        // Impure macro isolation notes round-trip cleanly.
        let impure = impure_note_file(&base, "consumer", "r1", &args);
        assert_eq!(read_impure_note(&impure), None);
        write_impure_note(&impure, "non-deterministic\tmacro", 3);
        assert_eq!(
            read_impure_note(&impure),
            Some(ImpureMacroNote {
                reason: "non-deterministic macro".into(),
                churn_count: 3,
            })
        );
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_impure_macro_allows_normal_source_edits_and_flags_same_input_nondeterminism() {
        let dir = crate::chores::burrow::scratch_den("impure-macro");
        let root = dir.join("depot");
        std::fs::create_dir_all(&root).unwrap();
        whizzler_depot::claim_root_dir(&root).unwrap();
        let depot = whizzler_depot::Depot::at(&root);
        let pk = whizzler_depot::hash_of_bytes(b"primary-consumer");
        let out_a = depot.put_bytes(b"output-a").unwrap();
        let out_b = depot.put_bytes(b"output-b").unwrap();

        let mk_rec = |key| whizzler_depot::UnitRecord {
            label: "consumer".into(),
            created_secs: 0,
            compile_ms: 1,
            inputs: vec![],
            env: vec![],
            outputs: vec![whizzler_depot::UnitOutput {
                rel_path: "libconsumer.rlib".into(),
                key,
                size: 8,
                executable: false,
            }],
            depinfo: None,
            stderr: whizzler_depot::Payload::Empty,
            stdout: whizzler_depot::Payload::Empty,
        };

        // 5 consecutive normal source edits produce 5 distinct `variant` keys under the
        // same `primary` key: NONE of them may blacklist a pure proc-macro consumer!
        for edit_idx in 1..=5u32 {
            let v = whizzler_depot::hash_of_bytes(format!("normal-edit-{edit_idx}").as_bytes());
            let out = depot.put_bytes(format!("output-{edit_idx}").as_bytes()).unwrap();
            assert_eq!(
                detect_impure_macro_behavior(&depot, &pk, &v, true, &[("libconsumer.rlib".to_string(), out)]),
                None,
                "normal source edit #{edit_idx} must never trigger impure isolation"
            );
            depot.write_unit(&pk, &v, &mk_rec(out)).unwrap();
        }

        // Identical `(primary, variant)` with identical output hash stays cacheable.
        let v_same = whizzler_depot::hash_of_bytes(b"same-inputs");
        depot.write_unit(&pk, &v_same, &mk_rec(out_a)).unwrap();
        assert_eq!(
            detect_impure_macro_behavior(&depot, &pk, &v_same, true, &[("libconsumer.rlib".to_string(), out_a)]),
            None
        );

        // Identical `(primary, variant)` producing different output bytes -> non-deterministic proc-macro!
        let nondet = detect_impure_macro_behavior(
            &depot,
            &pk,
            &v_same,
            true,
            &[("libconsumer.rlib".to_string(), out_b)],
        );
        assert!(nondet.is_some(), "must detect non-deterministic proc-macro output for identical inputs");
        assert!(detect_impure_macro_behavior(&depot, &pk, &v_same, false, &[("libconsumer.rlib".to_string(), out_b)]).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
