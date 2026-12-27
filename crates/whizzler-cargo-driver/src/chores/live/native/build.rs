//! Build the host and validate saves using the selected Cargo toolchain in
//! private trees. Link only closed, data-only functions into the live images.

use super::{
    source::{Layout, Patch},
    tree::{Files, write_tree},
};
use crate::{seams::Ctx, toolchain::ToolchainPick};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs, io,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use toml_edit::{DocumentMut, InlineTable, Item, Table};

pub(super) struct Build {
    root: PathBuf,
    tc: ToolchainPick,
    units: Vec<Unit>,
    bin: String,
    pkg: String,
    pub layout: Layout,
    pub key: String,
    offline: bool,
}

// The loader keeps successful handles open. Unlink the scratch files after
// the handshake, including partially linked and superseded candidates.
pub(super) struct Candidate {
    pub message: String,
    pub size: u64,
    images: Vec<PathBuf>,
}
impl Drop for Candidate {
    fn drop(&mut self) {
        for path in &self.images {
            let _ = fs::remove_file(path);
        }
    }
}

#[derive(Clone)]
struct Unit {
    name: String,
    flags: Vec<String>,
    root: PathBuf,
    manifest: PathBuf,
    edition: String,
    deps: Vec<(String, usize)>,
}

fn array(v: &Value) -> io::Result<&[Value]> {
    v.as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| io::Error::other("expected list in Cargo metadata"))
}
fn string(v: &Value) -> io::Result<&str> {
    v.as_str()
        .ok_or_else(|| io::Error::other("expected string in Cargo metadata"))
}

fn local(v: &Value, base: &Path) -> io::Result<PathBuf> {
    let p = Path::new(string(v)?).canonicalize()?;
    Ok(p.strip_prefix(base)
        .map_err(|_| io::Error::other(format!("{} is outside the workspace", p.display())))?
        .to_owned())
}

fn graph(
    meta: &Value,
    dir: &Path,
    cwd: &Path,
    package_name: Option<&str>,
    bin: Option<&str>,
) -> io::Result<(String, String, Vec<Unit>)> {
    let mut libraries = BTreeMap::new();
    let mut binaries = Vec::new();
    let mut deps = BTreeMap::new();
    let packages = array(&meta["packages"])?;
    // A virtual workspace manifest isn't a package. Prefer the nearest
    // actual package when invoked from a member or one of its subfolders.
    let current = cwd
        .ancestors()
        .map(|p| dir.join(p).join("Cargo.toml"))
        .find(|path| {
            packages.iter().any(|p| {
                p["manifest_path"]
                    .as_str()
                    .is_some_and(|m| Path::new(m) == path)
            })
        });
    for p in packages {
        if !p["source"].is_null() {
            continue;
        }
        let manifest = local(&p["manifest_path"], dir)?;
        let package_id = string(&p["id"])?;
        let name = string(&p["name"])?;
        for t in array(&p["targets"])? {
            let kinds = array(&t["kind"])?;
            let binary = kinds.iter().any(|k| k == "bin");
            if !binary && !kinds.iter().any(|k| k == "lib" || k == "rlib") {
                continue;
            }
            let target = string(&t["name"])?;
            let unit = Unit {
                name: target.replace('-', "_"),
                flags: Vec::new(),
                root: local(&t["src_path"], dir)?,
                manifest: manifest.clone(),
                edition: string(&t["edition"])?.to_owned(),
                deps: Vec::new(),
            };
            if binary {
                let selected = package_name.map_or_else(
                    || {
                        current.as_ref().map_or_else(
                            || {
                                bin.is_some()
                                    || meta["workspace_default_members"].as_array().is_none_or(
                                        |members| members.iter().any(|m| m == package_id),
                                    )
                            },
                            |path| *path == dir.join(&manifest),
                        )
                    },
                    |n| n == name,
                );
                if selected
                    && bin
                        .or_else(|| p["default_run"].as_str())
                        .is_none_or(|n| n == target)
                {
                    binaries.push((name.to_owned(), target.to_owned(), package_id, unit));
                }
            } else {
                libraries.insert(package_id, unit);
            }
        }
    }
    for node in array(&meta["resolve"]["nodes"])? {
        let mut links = Vec::new();
        for dep in array(&node["deps"])? {
            let id = string(&dep["pkg"])?;
            if libraries.contains_key(id)
                && array(&dep["dep_kinds"])?
                    .iter()
                    .any(|k| k["kind"].is_null())
            {
                links.push((string(&dep["name"])?.to_owned(), id));
            }
        }
        deps.insert(string(&node["id"])?, links);
    }
    if binaries.len() != 1 {
        return Err(io::Error::other(
            "choose one executable with --bin NAME or -p PACKAGE",
        ));
    }
    let (pkg, bin, id, app) = binaries.pop().unwrap();
    let mut units = vec![app];
    let mut index = BTreeMap::new();
    let mut ids = vec![id];
    let mut i = 0;
    while i < units.len() {
        let mut links = deps.get(ids[i]).cloned().unwrap_or_default();
        if i == 0
            && let Some(unit) = libraries.get(id)
        {
            links.push((unit.name.clone(), id));
        }
        for (alias, other) in links {
            let n = *index.entry(other).or_insert_with(|| {
                ids.push(other);
                units.push(libraries[other].clone());
                units.len() - 1
            });
            units[i].deps.push((alias, n));
        }
        i += 1;
    }
    Ok((pkg, bin, units))
}

fn cargo(tc: &ToolchainPick, dir: &Path, offline: bool) -> Command {
    let mut cmd = Command::new(&tc.cargo);
    crate::envplan::user_child_env().apply(&mut cmd);
    cmd.current_dir(dir)
        .env("RUSTC", &tc.rustc)
        .env_remove("RUSTC_WRAPPER")
        .env_remove("RUSTC_WORKSPACE_WRAPPER")
        .env("CARGO_TARGET_DIR", dir.with_extension("target"))
        .stdin(Stdio::null());
    if let Some(name) = &tc.name {
        cmd.env("RUSTUP_TOOLCHAIN", name);
    }
    if offline {
        cmd.arg("--offline");
    }
    cmd
}

fn install_runtime(root: &Path, key: &str, units: &[Unit], host: &mut Files) -> io::Result<()> {
    let gate = root.join("gate");
    fs::create_dir(&gate)?;
    for (file, body) in [
        ("lib.rs", include_str!("host.rs")),
        ("scope.rs", include_str!("scope.rs")),
        ("abi.rs", include_str!("abi.rs")),
    ] {
        fs::write(gate.join(file), body)?;
    }
    fs::write(
        gate.join("session.rs"),
        format!("pub const KEY:&str={key:?}; pub const DIR:&str={root:?};"),
    )?;
    fs::write(
        gate.join("Cargo.toml"),
        r#"[workspace]
[package]
name="wz-native-gate"
version="0.0.0"
edition="2021"
[lib]
path="lib.rs"
"#,
    )?;
    for path in units.iter().map(|u| &u.manifest).collect::<BTreeSet<_>>() {
        let content = host
            .get_mut(path)
            .ok_or_else(|| io::Error::other("manifest missing from workspace"))?;
        let mut doc = std::str::from_utf8(content)
            .map_err(io::Error::other)?
            .parse::<DocumentMut>()
            .map_err(io::Error::other)?;
        let table = doc
            .entry("dependencies")
            .or_insert(Item::Table(Table::new()))
            .as_table_like_mut()
            .ok_or_else(|| io::Error::other("invalid dependencies"))?;
        let mut dep = InlineTable::new();
        dep.insert(
            "path",
            toml_edit::Value::from(gate.to_string_lossy().as_ref()),
        );
        if table
            .insert(
                "wz-native-gate",
                Item::Value(toml_edit::Value::InlineTable(dep)),
            )
            .is_some()
        {
            return Err(io::Error::other("reserved dependency wz-native-gate"));
        }
        *content = doc.to_string().into_bytes();
    }
    Ok(())
}

impl Build {
    pub fn prepare(
        ctx: &Ctx,
        root: &Path,
        files: &Files,
        cwd: &Path,
        pkg: Option<&str>,
        bin: Option<&str>,
        offline: bool,
    ) -> io::Result<(Self, PathBuf)> {
        let tc = crate::toolchain::pick_toolchain(ctx, &crate::envplan::user_child_env(), None)
            .map_err(|e| io::Error::other(e.text))?;
        let check = root.join("check");
        write_tree(&check, files)?;
        let meta = cargo(&tc, &check, offline)
            .args([
                "metadata",
                "--format-version=1",
                "--filter-platform",
                &tc.host,
            ])
            .stderr(Stdio::inherit())
            .output()?;
        if !meta.status.success() {
            return Err(io::Error::other(
                "could not resolve the private Cargo workspace",
            ));
        }
        let (pkg, bin, mut units) = graph(
            &serde_json::from_slice(&meta.stdout)?,
            &check,
            cwd,
            pkg,
            bin,
        )?;
        let key = crate::session::mint_token_hex();
        let mut host = files.clone();
        let roots = units.iter().map(|u| u.root.clone()).collect::<Vec<_>>();
        let layout = Layout::prepare(files, &mut host, &roots)?;
        install_runtime(root, &key, &units, &mut host)?;
        let tree = root.join("host");
        write_tree(&tree, &host)?;
        // Reuse the exact dependency resolution selected in the private copy.
        if check.join("Cargo.lock").is_file() {
            fs::copy(check.join("Cargo.lock"), tree.join("Cargo.lock"))?;
        }
        let result = cargo(&tc, &tree, offline)
            .env("RUSTC_WRAPPER", super::recipe::recorder(root)?)
            .args([
                "build",
                "-p",
                &pkg,
                "--bin",
                &bin,
                "--message-format=json-render-diagnostics",
            ])
            .stderr(Stdio::inherit())
            .output()?;
        if !result.status.success() {
            return Err(io::Error::other("temporary native host build failed"));
        }
        let mut recipes = super::recipe::Recipes::read(root, &tc.host)?;
        for (index, unit) in units.iter_mut().enumerate() {
            unit.flags = recipes.take(&unit.manifest, &unit.name, index == 0)?;
        }
        let exe = result
            .stdout
            .split(|b| *b == b'\n')
            .filter_map(|line| serde_json::from_slice::<Value>(line).ok())
            .find_map(|v| {
                (v["target"]["name"] == bin)
                    .then(|| v["executable"].as_str().map(PathBuf::from))
                    .flatten()
            })
            .ok_or_else(|| io::Error::other("Cargo did not emit the requested binary"))?;
        Ok((
            Self {
                root: root.to_owned(),
                tc,
                units,
                bin,
                pkg,
                key,
                layout,
                offline,
            },
            exe,
        ))
    }

    pub fn compile(
        &self,
        base: &Files,
        files: &Files,
        revision: usize,
        can_load: bool,
    ) -> io::Result<Candidate> {
        let patch = self.layout.diff(base, files, &self.key)?;
        let mut candidate = Candidate {
            message: format!("{revision} "),
            size: 0,
            images: Vec::new(),
        };
        if base == files {
            return Ok(candidate);
        }
        if !patch.groups.is_empty() && !can_load {
            return Err(io::Error::other(
                "native image limit reached. Restart to release retained code",
            ));
        }
        let check = self.root.join("check");
        // Check the real source, including unchanged callers and type inference,
        // before the smaller isolated link. Never compile from the user's tree.
        for path in patch.files.keys() {
            let dest = check.join(path);
            if fs::read(&dest)? != files[path] {
                fs::write(dest, &files[path])?;
            }
        }
        if !cargo(&self.tc, &check, self.offline)
            .args(["check", "-p", &self.pkg, "--bin", &self.bin, "--quiet"])
            .status()?
            .success()
        {
            return Err(io::Error::other("the edited app did not compile"));
        }
        if patch.groups.is_empty() {
            return Ok(candidate);
        }
        let dir = self.root.join("code");
        write_tree(&dir, &patch.files)?;
        fs::write(self.root.join("abi.rs"), include_str!("abi.rs"))?;
        fs::write(self.root.join("guest.rs"), include_str!("guest.rs"))?;
        let mut done = BTreeSet::new();
        for (index, (&unit, ids)) in patch.groups.iter().enumerate() {
            let file = self.root.join(format!(
                "v{revision}_{index}.{}",
                std::env::consts::DLL_EXTENSION
            ));
            candidate.images.push(file.clone());
            self.link(&patch, &dir, unit, &mut done, Some(&file))?;
            candidate.size += fs::metadata(file)?.len();
            candidate.message.push_str(
                &ids.iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            );
            candidate.message.push(' ');
        }
        Ok(candidate)
    }

    fn link(
        &self,
        patch: &Patch,
        dir: &Path,
        i: usize,
        done: &mut BTreeSet<usize>,
        output: Option<&Path>,
    ) -> io::Result<()> {
        if output.is_none() && !done.insert(i) {
            return Ok(());
        }
        let unit = &self.units[i];
        let mut cmd = Command::new(&self.tc.rustc);
        crate::envplan::user_child_env().apply(&mut cmd);
        cmd.current_dir(dir).stdin(Stdio::null()).args(&unit.flags);
        for (name, dep) in &unit.deps {
            self.link(patch, dir, *dep, done, None)?;
            cmd.arg("--extern")
                .arg(format!("{name}=libwz_unit_{dep}.rlib"));
        }
        let path = dir.join(&unit.root);
        let mut text = patch.files[&unit.root].clone();
        text.extend(
            format!(
                "\nmod __wz {{ #[path={:?}] pub mod abi; #[path={:?}] pub mod guest; }}",
                self.root.join("abi.rs"),
                self.root.join("guest.rs")
            )
            .as_bytes(),
        );
        fs::write(&path, text)?;
        let name = format!("wz_unit_{i}");
        let kind = if output.is_some() { "cdylib" } else { "rlib" };
        cmd.args([
            "--crate-name",
            &name,
            "--crate-type",
            kind,
            "--edition",
            &unit.edition,
            "-L",
            "dependency=.",
            "-Awarnings",
            "-Cpanic=unwind",
        ])
        .arg(&unit.root);
        if let Some(path) = output {
            cmd.arg("-o").arg(path);
        }
        if !cmd.status()?.success() {
            return Err(io::Error::other(format!(
                "{} needs code outside the isolated native functions",
                unit.root.display()
            )));
        }
        Ok(())
    }
}
