//! Record the host compiler's actual configurations, including per-package
//! profiles, feature unification, build-script cfgs and local Cargo overrides.
//! Do not replay paths, link inputs, outputs, or an arbitrary argument list.
use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs, io,
    os::unix::{ffi::OsStrExt, fs::PermissionsExt},
    path::{Path, PathBuf},
};

// Cargo invokes this wrapper in the private build only. Keep arguments NUL
// separated so quoting, spaces and empty strings survive. Each process has
// its own file, even when multiple targets build concurrently. Never
// overwrite an earlier capture after PID reuse.
pub(super) fn recorder(root: &Path) -> io::Result<PathBuf> {
    let script = root.join("capture");
    fs::create_dir(root.join("recipes"))?;
    fs::write(
        &script,
        r#"#!/bin/sh
set -C
if test -n "$CARGO_MANIFEST_DIR" && test -n "$CARGO_CRATE_NAME"; then
    printf '%s\000' "$CARGO_MANIFEST_DIR/Cargo.toml" "$CARGO_CRATE_NAME" "$@" > "${0%/*}/recipes/$$" || exit 1
fi
exec "$@"
"#,
    )?;
    fs::set_permissions(&script, fs::Permissions::from_mode(0o700))?;
    Ok(script)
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

pub(super) struct Recipes(BTreeMap<(PathBuf, String, bool), Vec<String>>);

impl Recipes {
    pub(super) fn read(root: &Path, host: &str) -> io::Result<Self> {
        let private = root.join("host");
        let mut map = BTreeMap::new();
        for entry in fs::read_dir(root.join("recipes"))? {
            let bytes = fs::read(entry?.path())?;
            let mut fields = bytes.split(|&b| b == 0);
            let path = Path::new(OsStr::from_bytes(fields.next().unwrap_or_default()));
            let Ok(manifest) = path.strip_prefix(&private) else {
                continue;
            };
            let name =
                std::str::from_utf8(fields.next().unwrap_or_default()).map_err(io::Error::other)?;
            let args = fields
                .skip(1)
                .map(std::str::from_utf8)
                .collect::<Result<Vec<_>, _>>()
                .map_err(io::Error::other)?;
            let binary = args.contains(&"--crate-type=bin")
                || args.windows(2).any(|a| a == ["--crate-type", "bin"]);
            let key = (manifest.to_owned(), name.to_owned(), binary);
            let cfg = flags(&args, host)?;
            if map.get(&key).is_some_and(|old| old != &cfg) {
                return Err(io::Error::other(format!(
                    "ambiguous compiler settings for {name}"
                )));
            }
            map.insert(key, cfg);
        }
        Ok(Self(map))
    }

    pub(super) fn take(
        &mut self,
        manifest: &Path,
        name: &str,
        bin: bool,
    ) -> io::Result<Vec<String>> {
        self.0
            .remove(&(manifest.to_owned(), name.to_owned(), bin))
            .ok_or_else(|| io::Error::other(format!("no native compile settings for {name}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
