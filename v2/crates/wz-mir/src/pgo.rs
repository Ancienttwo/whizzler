//! Session-level PGO configuration, proc-macro / build-script hard exclusion,
//! `.wzpgo` validation/digesting, and `WFC6`/incremental cache key helpers (`TS-1602`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustc_session::Session;
use rustc_session::config::SwitchWithOptPath;
use wz_runtime::pgo::{WzPgoMode, WzPgoProfile};
use wz_target::OptLevel;

use crate::rustc_compat::CrateType;

/// Toolchain-independent PGO pipeline mode forwarded across `libwhizzler_core` C ABI.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CorePgoMode {
    #[default]
    Off = 0,
    Record = 1,
    Use = 2,
}

/// Fully resolved, crate-checked PGO configuration for a compilation session.
#[derive(Clone, Debug, Default)]
pub struct ResolvedPgoConfig {
    /// Effective optimizer PGO mode (`Off | Record | Use`).
    pub mode: CorePgoMode,
    /// Loaded `.wzpgo` v1 profile when `mode == CorePgoMode::Use`.
    pub profile: Option<Arc<WzPgoProfile>>,
    /// Path to the active `.wzpgo` v1 profile forwarded to `libwhizzler_core`.
    pub profile_path: Option<PathBuf>,
    /// Deterministic 32-byte BLAKE3 digest of the active `.wzpgo` profile.
    pub profile_digest: Option<[u8; 32]>,
}

impl ResolvedPgoConfig {
    /// Returns the completely disabled PGO configuration (zero overhead, neutral cache key).
    #[inline]
    pub const fn off() -> Self {
        Self {
            mode: CorePgoMode::Off,
            profile: None,
            profile_path: None,
            profile_digest: None,
        }
    }

    /// Compact 1-byte mode tag for `SessionCodegenSettings` / `WFC6` object cache key folding.
    #[inline]
    pub const fn cache_key_mode_tag(&self) -> u8 {
        self.mode as u8
    }
}

/// Hard Exclusion Invariant (`TS-1602`):
/// Proc-macros (`CrateType::ProcMacro`) and Cargo build scripts (`build_script_*`) MUST NEVER
/// be instrumented or profile-guided, even when `-C profile-*` or `WHIZZLER_PGO` is set, so
/// host build tools keep 100% cache hits and zero instrumentation overhead.
#[inline]
pub fn is_pgo_excluded_crate(is_proc_macro: bool, crate_name: &str) -> bool {
    is_proc_macro || crate_name.starts_with("build_script_")
}

/// Resolves effective PGO settings from crate metadata, opt level, `WHIZZLER_PGO*` env vars,
/// and rustc `-C profile-generate` / `-C profile-use` flags.
pub fn resolve_pgo_config(
    is_proc_macro: bool,
    crate_name: &str,
    opt_level: OptLevel,
    env_mode: WzPgoMode,
    env_profile: Option<&Path>,
    rustc_profile_gen: bool,
    rustc_profile_use: Option<&Path>,
) -> Result<ResolvedPgoConfig, String> {
    if is_pgo_excluded_crate(is_proc_macro, crate_name) {
        return Ok(ResolvedPgoConfig::off());
    }
    if !opt_level.is_optimized() {
        return Ok(ResolvedPgoConfig::off());
    }
    if env_mode == WzPgoMode::Record || (env_mode == WzPgoMode::Off && rustc_profile_gen) {
        return Ok(ResolvedPgoConfig {
            mode: CorePgoMode::Record,
            profile: None,
            profile_path: None,
            profile_digest: None,
        });
    }

    let explicit_use = env_mode == WzPgoMode::Use || rustc_profile_use.is_some();
    let wants_use = explicit_use || env_mode == WzPgoMode::Auto;
    if wants_use {
        let profile_path = env_profile.or(rustc_profile_use);
        match profile_path {
            Some(path) => {
                if !path.exists() && !explicit_use {
                    return Ok(ResolvedPgoConfig::off());
                }
                let raw = std::fs::read(path)
                    .map_err(|e| format!("failed to read PGO profile `{}`: {e}", path.display()))?;
                let profile = WzPgoProfile::decode_multi(&raw)
                    .map_err(|e| format!("invalid .wzpgo profile `{}`: {e}", path.display()))?;
                let digest = *blake3::hash(&profile.encode()).as_bytes();
                return Ok(ResolvedPgoConfig {
                    mode: CorePgoMode::Use,
                    profile: Some(Arc::new(profile)),
                    profile_path: Some(path.to_path_buf()),
                    profile_digest: Some(digest),
                });
            }
            None => {
                if explicit_use {
                    return Err(
                        "WHIZZLER_PGO=use requires WHIZZLER_PGO_PROFILE or -C profile-use=<path>"
                            .to_owned(),
                    );
                }
                return Ok(ResolvedPgoConfig::off());
            }
        }
    }

    Ok(ResolvedPgoConfig::off())
}

/// Resolves PGO configuration directly from a rustc [`Session`] and [`crate::driver::WzBackendEnv`].
pub fn resolve_pgo_from_session(
    sess: &Session,
    opt_level: OptLevel,
    env_mode: WzPgoMode,
    env_profile: Option<&PathBuf>,
) -> Result<ResolvedPgoConfig, String> {
    let is_proc_macro = sess.opts.crate_types.contains(&CrateType::ProcMacro);
    let crate_name = sess.opts.crate_name.as_deref().unwrap_or("");
    let rustc_profile_gen = !matches!(sess.opts.cg.profile_generate, SwitchWithOptPath::Disabled);
    let rustc_profile_use = sess.opts.cg.profile_use.as_deref();

    resolve_pgo_config(
        is_proc_macro,
        crate_name,
        opt_level,
        env_mode,
        env_profile.map(PathBuf::as_path),
        rustc_profile_gen,
        rustc_profile_use,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_runtime::pgo::WzPgoInstrRecord;

    #[test]
    fn hard_excludes_proc_macro_and_build_script_even_with_pgo_flags() {
        let dir = std::env::temp_dir().join(format!("wz-mir-pgo-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let prof_path = dir.join("test.wzpgo");
        let mut prof = WzPgoProfile::new_instr("aarch64-apple-darwin");
        prof.instr_records.push(WzPgoInstrRecord {
            normalized_symbol: "hot_fn".into(),
            cfg_hash: 42,
            entry_count: 1000,
            block_counts: vec![(0, 1000)],
            edge_counts: vec![],
        });
        prof.write_file(&prof_path).unwrap();

        for mode in [WzPgoMode::Record, WzPgoMode::Use, WzPgoMode::Auto] {
            let res = resolve_pgo_config(
                true,
                "my_derive_macro",
                OptLevel::Aggressive,
                mode,
                Some(&prof_path),
                true,
                Some(&prof_path),
            )
            .unwrap();
            assert_eq!(res.mode, CorePgoMode::Off);
            assert!(res.profile.is_none());
            assert!(res.profile_digest.is_none());
        }

        for mode in [WzPgoMode::Record, WzPgoMode::Use, WzPgoMode::Auto] {
            let res = resolve_pgo_config(
                false,
                "build_script_build",
                OptLevel::Default,
                mode,
                Some(&prof_path),
                true,
                Some(&prof_path),
            )
            .unwrap();
            assert_eq!(res.mode, CorePgoMode::Off);
            assert!(res.profile.is_none());
            assert!(res.profile_digest.is_none());
        }

        let o0 = resolve_pgo_config(
            false,
            "my_app",
            OptLevel::None,
            WzPgoMode::Use,
            Some(&prof_path),
            true,
            Some(&prof_path),
        )
        .unwrap();
        assert_eq!(o0.mode, CorePgoMode::Off);

        let rel_use = resolve_pgo_config(
            false,
            "my_app",
            OptLevel::Aggressive,
            WzPgoMode::Use,
            Some(&prof_path),
            false,
            None,
        )
        .unwrap();
        assert_eq!(rel_use.mode, CorePgoMode::Use);
        assert!(rel_use.profile.is_some());
        assert!(rel_use.profile_digest.is_some());

        let rel_rec = resolve_pgo_config(
            false,
            "my_app",
            OptLevel::Default,
            WzPgoMode::Off,
            None,
            true,
            None,
        )
        .unwrap();
        assert_eq!(rel_rec.mode, CorePgoMode::Record);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn incremental_mode_tag_folds_pgo_mode_and_profile_bytes() {
        use crate::driver::{WzBackendEnv, incremental_mode_tag};

        let dir = std::env::temp_dir().join(format!("wz-mir-pgo-incr-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let prof_a = dir.join("a.wzpgo");
        let prof_b = dir.join("b.wzpgo");
        std::fs::write(&prof_a, b"wzpgo-profile-bytes-A").unwrap();
        std::fs::write(&prof_b, b"wzpgo-profile-bytes-B").unwrap();

        let env_off = WzBackendEnv::default();
        let mut env_rec = WzBackendEnv::default();
        env_rec.pgo_mode = WzPgoMode::Record;
        let mut env_use_a = WzBackendEnv::default();
        env_use_a.pgo_mode = WzPgoMode::Use;
        env_use_a.pgo_profile = Some(prof_a.clone());
        let mut env_use_b = WzBackendEnv::default();
        env_use_b.pgo_mode = WzPgoMode::Use;
        env_use_b.pgo_profile = Some(prof_b.clone());

        let t_off = incremental_mode_tag(&env_off).expect("tag off");
        let t_rec = incremental_mode_tag(&env_rec).expect("tag record");
        let t_use_a = incremental_mode_tag(&env_use_a).expect("tag use A");
        let t_use_b = incremental_mode_tag(&env_use_b).expect("tag use B");

        assert_ne!(t_off, t_rec, "off vs record must differ");
        assert_ne!(t_off, t_use_a, "off vs use must differ");
        assert_ne!(t_rec, t_use_a, "record vs use must differ");
        assert_ne!(t_use_a, t_use_b, "distinct .wzpgo content must differ");

        // Mutating the same file path in-place must also change the tag!
        std::fs::write(&prof_a, b"wzpgo-profile-bytes-A-mutated").unwrap();
        let t_use_a2 = incremental_mode_tag(&env_use_a).expect("tag use A mutated");
        assert_ne!(t_use_a, t_use_a2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn object_cache_key_folds_pgo_digest_and_stays_invariant_for_proc_macros_and_build_scripts() {
        use crate::cx::WzModule;
        use crate::driver::{
            EmitOptions, SessionCodegenSettings, WzBackendEnv, WzIrObjectEmitter,
            object_cache_key,
        };
        use wz_ir::Module as IrModule;
        use wz_target::TargetSpec;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let build_id = [0xABu8; 32];
        let emitter = WzIrObjectEmitter;
        let opts = EmitOptions::default();
        let module = WzModule::from_ir("cgu0".to_owned(), IrModule::new(target));

        let base_settings = SessionCodegenSettings {
            rustc_version: "1.102.0-nightly",
            target_triple: target.to_string(),
            target_cpu: "apple-m1".to_owned(),
            target_features: String::new(),
            reloc_model: "pic".to_owned(),
            code_model: "None".to_owned(),
            debuginfo: "None".to_owned(),
            panic_strategy: "Unwind".to_owned(),
            pgo_mode_tag: 0,
            pgo_profile_digest: None,
        };
        let k_off = object_cache_key(&build_id, &base_settings, &target, &emitter, &opts, &module);

        let mut s_rec = base_settings.clone();
        s_rec.pgo_mode_tag = 1;
        let k_rec = object_cache_key(&build_id, &s_rec, &target, &emitter, &opts, &module);
        assert_ne!(k_off, k_rec);

        let mut s_use_a = base_settings.clone();
        s_use_a.pgo_mode_tag = 2;
        s_use_a.pgo_profile_digest = Some([0x11u8; 32]);
        let k_use_a = object_cache_key(&build_id, &s_use_a, &target, &emitter, &opts, &module);

        let mut s_use_b = base_settings.clone();
        s_use_b.pgo_mode_tag = 2;
        s_use_b.pgo_profile_digest = Some([0x22u8; 32]);
        let k_use_b = object_cache_key(&build_id, &s_use_b, &target, &emitter, &opts, &module);

        assert_ne!(k_off, k_use_a);
        assert_ne!(k_rec, k_use_a);
        assert_ne!(k_use_a, k_use_b);

        let pm = resolve_pgo_config(
            true,
            "proc_macro_crate",
            OptLevel::Aggressive,
            WzPgoMode::Record,
            None,
            true,
            None,
        )
        .unwrap();
        let mut s_pm = base_settings.clone();
        s_pm.pgo_mode_tag = pm.cache_key_mode_tag();
        s_pm.pgo_profile_digest = pm.profile_digest;
        assert_eq!(
            object_cache_key(&build_id, &s_pm, &target, &emitter, &opts, &module),
            k_off
        );

        let bs = resolve_pgo_config(
            false,
            "build_script_main",
            OptLevel::Default,
            WzPgoMode::Record,
            None,
            true,
            None,
        )
        .unwrap();
        let mut s_bs = base_settings.clone();
        s_bs.pgo_mode_tag = bs.cache_key_mode_tag();
        s_bs.pgo_profile_digest = bs.profile_digest;
        assert_eq!(
            object_cache_key(&build_id, &s_bs, &target, &emitter, &opts, &module),
            k_off
        );

        let env_ok = WzBackendEnv::parse(|k| match k {
            "WHIZZLER_PGO" => Some("use".to_owned()),
            "WHIZZLER_PGO_PROFILE" => Some("/tmp/foo.wzpgo".to_owned()),
            "WHIZZLER_PGO_OUT" => Some("/tmp/out/".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!(env_ok.pgo_mode, WzPgoMode::Use);
        assert_eq!(env_ok.pgo_profile, Some(PathBuf::from("/tmp/foo.wzpgo")));
        assert_eq!(env_ok.pgo_out, Some(PathBuf::from("/tmp/out/")));

        assert!(
            WzBackendEnv::parse(|k| (k == "WHIZZLER_PGO").then(|| "bogus".to_owned())).is_err()
        );
    }
}
