//! Record the host compiler's actual configurations, including per-package
//! profiles, feature unification, build-script cfgs and local Cargo overrides.
//! Allow only the exact registry rlibs produced by our private Cargo build.
//! In particular, never feed the original workspace rlibs to the guest.
mod inputs;

use crate::rustcwrap::invocation::read_rustc_line;
pub(super) use inputs::Inputs;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    fs,
    io::{self, Read, Write},
    os::unix::{
        ffi::OsStrExt,
        fs::{OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
};

// Cargo invokes this wrapper in the private build only. Keep arguments NUL
// separated so quoting, spaces and empty strings survive. Each process has
// its own file, even when multiple targets build concurrently. Never
// overwrite an earlier capture after PID reuse.
pub(super) fn recorder(root: &Path) -> io::Result<PathBuf> {
    let script = root.join("capture");
    fs::create_dir(root.join("recipes"))?;
    let mut file = fs::File::create_new(&script)?;
    file.write_all(
        br#"#!/bin/sh
set -C
__wz_capture() {
    local __wz_recipe_path __wz_recipe_index
    __wz_recipe_path="${0%/*}/recipes/$$"
    __wz_recipe_index=0
    while :; do
        if test ! -L "$__wz_recipe_path" && test ! -e "$__wz_recipe_path"; then
            # A failed write must stop the build. Retry only a name collision.
            if {
                printf '%s\000' "$CARGO_MANIFEST_DIR/Cargo.toml" "$CARGO_CRATE_NAME" "$PWD" "$@" || return 1
            } > "$__wz_recipe_path"; then
                return 0
            fi
            test -L "$__wz_recipe_path" || test -e "$__wz_recipe_path" || return 1
        fi
        __wz_recipe_index=$((__wz_recipe_index + 1))
        __wz_recipe_path="${0%/*}/recipes/$$.$__wz_recipe_index"
    done
}
if test -n "$CARGO_MANIFEST_DIR" && test -n "$CARGO_CRATE_NAME"; then
    __wz_capture "$@" || exit 1
fi
exec "$@"
"#,
    )?;
    file.set_permissions(fs::Permissions::from_mode(0o700))?;
    Ok(script)
}

fn read_capture(path: &Path) -> io::Result<Vec<u8>> {
    // A skipped collision must never redirect a read or block on a pipe.
    let mut record = fs::File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !record.metadata()?.is_file() {
        return Err(io::Error::other("invalid native compiler capture"));
    }
    let mut bytes = Vec::new();
    record.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn flags(args: &[&str], host: &str) -> io::Result<Vec<String>> {
    let mut out = Vec::new();
    let mut args = args.iter().copied();
    while let Some(arg) = args.next() {
        let next = |args: &mut std::iter::Copied<std::slice::Iter<'_, &str>>| {
            args.next()
                .map(str::to_owned)
                .ok_or_else(|| io::Error::other("missing compiler argument"))
        };
        if arg == "--cfg" {
            out.extend(["--cfg".to_owned(), next(&mut args)?]);
        } else if arg.starts_with("--cfg=") {
            out.push(arg.to_owned());
        } else if arg == "--target" || arg.starts_with("--target=") {
            let triple = if arg == "--target" {
                next(&mut args)?
            } else {
                arg[9..].to_owned()
            };
            if triple != host {
                return Err(io::Error::other(
                    "native reload does not support cross compilation",
                ));
            }
        } else if arg.starts_with("-C") || arg == "--codegen" || arg.starts_with("--codegen=") {
            let value = if matches!(arg, "-C" | "--codegen") {
                next(&mut args)?
            } else {
                arg.strip_prefix("-C")
                    .or_else(|| arg.strip_prefix("--codegen="))
                    .unwrap()
                    .trim_start_matches('=')
                    .to_owned()
            };
            let opt = value.split('=').next().unwrap().replace('_', "-");
            if opt == "panic" && value != "panic=unwind" {
                return Err(io::Error::other(
                    "native reload needs panic=unwind to contain failures",
                ));
            }
            if matches!(
                opt.as_str(),
                "opt-level"
                    | "codegen-units"
                    | "debug-assertions"
                    | "overflow-checks"
                    | "target-feature"
                    | "target-cpu"
                    | "force-frame-pointers"
                    | "soft-float"
            ) {
                out.push(format!("-C{value}"));
            }
        }
    }
    Ok(out)
}

// Join Cargo's artifact inventory to rustc's --extern arguments. The latter
// give us the alias used inside this particular crate, even with multiple
// package versions or feature sets. Never scan a target directory by name.
fn registry_artifacts(root: &Path, messages: &[u8]) -> BTreeSet<PathBuf> {
    let target = root.join("host.target");
    let mut libs = BTreeSet::new();
    for line in messages.split(|b| *b == b'\n') {
        let Ok(message) = serde_json::from_slice::<Value>(line) else {
            continue;
        };
        if message["reason"] != "compiler-artifact"
            || !message["package_id"]
                .as_str()
                .is_some_and(|id| id.starts_with("registry+"))
        {
            continue;
        }
        for file in message["filenames"].as_array().into_iter().flatten() {
            let Some(path) = file.as_str().map(Path::new) else {
                continue;
            };
            if path.starts_with(&target) && path.extension() == Some(OsStr::new("rlib")) {
                libs.insert(path.to_owned());
            }
        }
    }
    libs
}

fn registry_flags(args: &[&str], libs: &BTreeSet<PathBuf>, out: &mut Vec<String>) {
    for (i, arg) in args.iter().enumerate() {
        let ext = if *arg == "--extern" {
            args.get(i + 1).copied()
        } else {
            arg.strip_prefix("--extern=")
        };
        // Pipelined library builds often use metadata. The corresponding
        // linkable artifact must have been reported by this same Cargo run.
        if let Some((name, path)) = ext.and_then(|e| e.split_once('='))
            && !name.contains(':')
            && matches!(
                Path::new(path).extension().and_then(OsStr::to_str),
                Some("rmeta" | "rlib")
            )
            && let Some(lib) = libs.get(&Path::new(path).with_extension("rlib"))
        {
            out.extend(["--extern".into(), format!("{name}={}", lib.display())]);
        }
    }
    if !libs.is_empty() {
        out.push("-Ldependency=../registry".into());
    }
}

struct Record {
    flags: Vec<String>,
    artifact: Option<PathBuf>,
    externs: Vec<(String, PathBuf)>,
}

pub(super) struct Recipes {
    records: BTreeMap<(PathBuf, String, bool), Vec<Record>>,
    libraries: BTreeMap<PathBuf, PathBuf>,
    selected: BTreeMap<PathBuf, PathBuf>,
    pub(super) inputs: Inputs,
}

impl Recipes {
    pub(super) fn read(root: &Path, host: &str, messages: &[u8]) -> io::Result<Self> {
        let private = root.join("host");
        let mut inputs = Inputs::new(root, messages)?;
        let libs = registry_artifacts(root, messages);
        // Make transitive crates visible without putting a host target
        // directory (including its private workspace state) on the search path.
        if !libs.is_empty() {
            let dir = root.join("registry");
            fs::create_dir(&dir)?;
            for lib in &libs {
                let path = dir.join(lib.file_name().unwrap());
                fs::hard_link(lib, &path)?;
                inputs.freeze(path)?;
                inputs.freeze(lib.clone())?;
            }
        }
        let mut records = BTreeMap::<_, Vec<Record>>::new();
        let mut libraries = BTreeMap::new();
        for entry in fs::read_dir(root.join("recipes"))? {
            let bytes = read_capture(&entry?.path())?;
            let bytes = bytes
                .strip_suffix(&[0])
                .ok_or_else(|| io::Error::other("incomplete compiler invocation"))?;
            let mut fields = bytes.split(|&b| b == 0);
            let path = Path::new(OsStr::from_bytes(fields.next().unwrap_or_default()));
            let Ok(manifest) = path.strip_prefix(&private) else {
                continue;
            };
            let name =
                std::str::from_utf8(fields.next().unwrap_or_default()).map_err(io::Error::other)?;
            let cwd = Path::new(OsStr::from_bytes(fields.next().unwrap_or_default()));
            let args = fields
                .skip(1)
                .map(std::str::from_utf8)
                .collect::<Result<Vec<_>, _>>()
                .map_err(io::Error::other)?;
            let line = read_rustc_line(args.iter().copied().map(str::to_owned).collect())
                .ok_or_else(|| {
                    io::Error::other(format!("unrecognized Cargo invocation for {name}"))
                })?;
            inputs.record(&private, cwd, &line)?;
            if !line.yields_exe() && line.rlib_target().is_none() {
                continue;
            }
            let key = (manifest.to_owned(), name.to_owned(), line.yields_exe());
            let mut cfg = flags(&args, host)?;
            registry_flags(&args, &libs, &mut cfg);
            let artifact = line.rlib_target();
            if let Some(lib) = &artifact {
                libraries.insert(lib.clone(), manifest.to_owned());
            }
            let externs = line
                .externs
                .into_iter()
                .filter_map(|(alias, path)| {
                    let path = path?;
                    matches!(path.extension()?.to_str()?, "rlib" | "rmeta")
                        .then(|| (alias, path.with_extension("rlib")))
                })
                .collect();
            records.entry(key).or_default().push(Record {
                flags: cfg,
                artifact,
                externs,
            });
        }
        Ok(Self {
            records,
            libraries,
            selected: BTreeMap::new(),
            inputs,
        })
    }

    // The app precedes its dependencies in the selected graph. Walk the
    // actual links from its invocation: a build script can compile another
    // variant of the same library with a different set of features.
    pub(super) fn take(
        &mut self,
        manifest: &Path,
        name: &str,
        bin: bool,
        expected: BTreeMap<String, PathBuf>,
    ) -> io::Result<Vec<String>> {
        let artifact = if bin {
            None
        } else {
            self.selected.get(manifest)
        };
        let mut matching = self
            .records
            .remove(&(manifest.to_owned(), name.to_owned(), bin))
            .into_iter()
            .flatten()
            .filter(|r| r.artifact.as_ref() == artifact);
        let record = matching
            .next()
            .ok_or_else(|| io::Error::other(format!("no native compile settings for {name}")))?;
        if matching.next().is_some() {
            return Err(io::Error::other(format!(
                "ambiguous compiler settings for {name}"
            )));
        }
        let mut actual = BTreeMap::new();
        for (alias, artifact) in record.externs {
            if let Some(dep) = self.libraries.get(&artifact) {
                if let Some(previous) = self.selected.insert(dep.clone(), artifact.clone())
                    && previous != artifact
                {
                    return Err(io::Error::other(format!(
                        "conflicting Cargo dependency {alias}"
                    )));
                }
                actual.insert(alias, dep.clone());
            }
        }
        if actual != expected {
            return Err(io::Error::other(format!(
                "Cargo selected different dependencies for {name}"
            )));
        }
        Ok(record.flags)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Scratch;
    use super::*;
    use std::process::{Command, Stdio};

    fn scratch() -> Scratch {
        let dir =
            std::env::temp_dir().join(format!("wz recipe {}", crate::session::mint_token_hex()));
        fs::create_dir(&dir).unwrap();
        Scratch(dir.canonicalize().unwrap())
    }

    #[test]
    fn parallel_recorders_preserve_reused_pid_files_arguments_and_exit_codes() {
        let root = scratch();
        recorder(&root.0).unwrap();
        let recipes = root.0.join("recipes");
        let manifest = root.0.join("host app");
        let manifest_file = manifest.join("Cargo.toml");
        // exec keeps the shell PID. Seed the names a prior build process
        // with that PID would have used, including a dangling link.
        let seed = r#"
            printf old > "recipes/$$" || exit 81
            ln -s "$PWD/missing" "recipes/$$.1" || exit 82
            exec "$PWD/capture" /bin/sh -c "$1" "$2" 'two words' '' '"quoted"'
        "#;
        let compiler = r#"
            test "$__wz_recipe_path" = original || exit 83
            test "$__wz_recipe_index" = inherited || exit 84
            printf '%s' "$0"
            exit 37
        "#;
        let mut children = Vec::new();
        for index in 0..8 {
            let id = format!("job-{index}");
            let child = Command::new("/bin/sh")
                .current_dir(&root.0)
                .args(["-c", seed, "seed", compiler, &id])
                .env("CARGO_MANIFEST_DIR", &manifest)
                .env("CARGO_CRATE_NAME", "same_crate")
                .env("__wz_recipe_path", "original")
                .env("__wz_recipe_index", "inherited")
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            children.push((id, child));
        }
        for (id, child) in children {
            let pid = child.id();
            let output = child.wait_with_output().unwrap();
            assert_eq!(output.status.code(), Some(37), "{output:?}");
            assert_eq!(output.stdout, id.as_bytes());
            assert!(output.stderr.is_empty(), "{output:?}");
            assert_eq!(fs::read(recipes.join(pid.to_string())).unwrap(), b"old");
            assert!(recipes.join(format!("{pid}.1")).is_symlink());
            let expected = [
                manifest_file.to_str().unwrap(),
                "same_crate",
                root.0.to_str().unwrap(),
                "/bin/sh",
                "-c",
                compiler,
                &id,
                "two words",
                "",
                r#""quoted""#,
                "",
            ]
            .join("\0");
            assert_eq!(
                fs::read(recipes.join(format!("{pid}.2"))).unwrap(),
                expected.as_bytes()
            );
        }
        assert!(!root.0.join("missing").exists());
        assert_eq!(fs::read_dir(recipes).unwrap().count(), 24);
    }

    #[test]
    fn recorder_never_replaces_or_follows_an_existing_link() {
        let root = scratch();
        let target = root.0.join("original");
        let link = root.0.join("capture");
        fs::write(&target, b"preserve").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert!(recorder(&root.0).is_err());
        assert!(read_capture(&link).is_err());
        assert!(read_capture(&root.0).is_err());
        assert_eq!(read_capture(&target).unwrap(), b"preserve");
    }

    #[test]
    fn recording_failure_stops_compilation_but_probes_still_pass_through() {
        let root = scratch();
        let script = recorder(&root.0).unwrap();
        fs::remove_dir(root.0.join("recipes")).unwrap();
        let mut cmd = Command::new(script);
        cmd.current_dir(&root.0)
            .env("CARGO_MANIFEST_DIR", &root.0)
            .env("CARGO_CRATE_NAME", "demo")
            .args(["/bin/sh", "-c", "printf executed; exit 37"]);
        let failed = cmd.output().unwrap();
        assert_eq!(failed.status.code(), Some(1));
        assert!(failed.stdout.is_empty());
        let probe = cmd.env_remove("CARGO_CRATE_NAME").output().unwrap();
        assert_eq!(probe.status.code(), Some(37));
        assert_eq!(probe.stdout, b"executed");
    }

    #[test]
    fn only_matching_private_registry_artifacts_can_satisfy_an_alias() {
        let messages = br#"{"reason":"compiler-artifact","package_id":"registry+db#digits@1","filenames":["/app/host.target/build/digits/abc/out/libdigits-abc.rlib","/app/host.target/build/digits/abc/out/libdigits-abc.rmeta"]}
{"reason":"compiler-artifact","package_id":"path+file:///app#rules","filenames":["/app/host.target/deps/librules.rlib"]}
{"reason":"compiler-artifact","package_id":"registry+db#p@2","filenames":["/outside/libp.rlib","/app/host.target/deps/libp.so"]}"#;
        let libs = registry_artifacts(Path::new("/app"), messages);
        assert_eq!(libs.len(), 1);
        let args = [
            "--extern",
            "renamed=/app/host.target/build/digits/abc/out/libdigits-abc.rmeta",
            "--extern=rules=/app/host.target/deps/librules.rlib",
            "--extern=old=/app/host.target/build/digits/old/out/libdigits-old.rlib",
            "--extern=p=/outside/libp.rlib",
        ];
        let mut out = vec![];
        registry_flags(&args, &libs, &mut out);
        assert_eq!(
            out,
            [
                "--extern",
                "renamed=/app/host.target/build/digits/abc/out/libdigits-abc.rlib",
                "-Ldependency=../registry",
            ]
        );
    }

    #[test]
    fn select_configuration_without_host_linkage() {
        let args = [
            "--cfg",
            r#"feature="edit me""#,
            "--cfg=other",
            "-C",
            "metadata=old",
            "-Coverflow-checks=off",
            "--codegen=debug-assertions=no",
            "--extern",
            "demo=host",
            "-Clink-arg=-foo",
            "--target=native",
        ];
        assert_eq!(
            flags(&args, "native").unwrap(),
            [
                "--cfg",
                r#"feature="edit me""#,
                "--cfg=other",
                "-Coverflow-checks=off",
                "-Cdebug-assertions=no"
            ]
        );
        assert!(flags(&args, "cross").is_err());
        assert!(flags(&["-C", "panic=abort"], "native").is_err());
    }
}
