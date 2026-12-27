//! The polling index is only a wakeup hint. Always verify the entire
//! candidate, including non-Rust inputs, before compilation and activation.
use super::{Contents, Digest, Files, Input, changed, digest, lock, open};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::{self, BufRead},
    os::unix::{ffi::OsStrExt, fs::MetadataExt},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{Arc, Mutex},
};

// A session creates two private trees. Bound both logical copy volume and
// path metadata even on filesystems without copy-on-write support.
const MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const MAX_ENTRIES: usize = 512 * 1024;

pub(in super::super) struct Workspace {
    root: PathBuf,
    skip: BTreeSet<PathBuf>,
    poll: Mutex<Poll>,
}

// Git's ignore list alone is insufficient. Build scripts routinely consume
// ignored assets, generated modules and frontend dependencies. Only prune
// ignored directories in *other* projects of a multi-project checkout.
fn unrelated(root: &Path, meta: &serde_json::Value) -> io::Result<BTreeSet<PathBuf>> {
    let mut skip = BTreeSet::new();
    let mut packages = BTreeSet::new();
    for pkg in meta["packages"].as_array().into_iter().flatten() {
        let Some(dir) = pkg["manifest_path"]
            .as_str()
            .and_then(|path| Path::new(path).parent())
            .and_then(|dir| dir.strip_prefix(root).ok())
        else {
            continue;
        };
        packages.insert(dir.to_owned());
        if let Some(parent) = dir.parent()
            && !parent.as_os_str().is_empty()
            && root.join(parent).join("package.json").is_file()
        {
            packages.insert(parent.to_owned());
        }
    }
    if packages.is_empty() || packages.contains(Path::new("")) || !root.join(".git").exists() {
        return Ok(skip);
    }
    let Ok(mut git) = Command::new("git")
        .current_dir(root)
        .args([
            "--no-optional-locks",
            "ls-files",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--directory",
            "-z",
        ])
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
    else {
        return Ok(skip);
    };
    let output = io::BufReader::new(git.stdout.take().unwrap());
    for item in output.split(0) {
        let Ok(item) = item else {
            skip.clear();
            break;
        };
        if !item.ends_with(b"/") {
            continue;
        }
        let dir = Path::new(std::ffi::OsStr::from_bytes(&item));
        let independent = || {
            dir.file_name().is_some_and(|name| {
                name == "node_modules" || name == "target" || name == ".terraform"
            }) || dir
                .ancestors()
                .skip(1)
                .take_while(|d| !d.as_os_str().is_empty())
                .any(|ancestor| {
                    [
                        "Cargo.toml",
                        "package.json",
                        "pyproject.toml",
                        "requirements.txt",
                    ]
                    .iter()
                    .any(|name| root.join(ancestor).join(name).is_file())
                })
        };
        if dir.components().count() > 1
            && !packages
                .iter()
                .any(|pkg| dir.starts_with(pkg) || pkg.starts_with(dir))
            && independent()
        {
            skip.insert(dir.to_owned());
            if skip.len() > MAX_ENTRIES {
                let _ = git.kill();
                let _ = git.wait();
                return Err(io::Error::other("too many ignored project directories"));
            }
        }
    }
    if !git.wait()?.success() {
        skip.clear();
    }
    Ok(skip)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct Stamp {
    dev: u64,
    ino: u64,
    mode: u32,
    len: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}
impl From<&fs::Metadata> for Stamp {
    fn from(m: &fs::Metadata) -> Self {
        Self {
            dev: m.dev(),
            ino: m.ino(),
            mode: m.mode(),
            len: m.len(),
            modified: (m.mtime(), m.mtime_nsec()),
            changed: (m.ctime(), m.ctime_nsec()),
        }
    }
}

#[derive(Default)]
struct Poll {
    revision: u64,
    sources: Vec<(PathBuf, Stamp)>,
    assets: Vec<(PathBuf, Stamp)>,
    cursor: usize,
}

impl Poll {
    fn add(&mut self, path: &Path, stamp: Stamp) {
        let list = if path.as_os_str().is_empty()
            || path.extension().is_some_and(|x| x == "rs")
            || path
                .file_name()
                .is_some_and(|x| x == "Cargo.toml" || x == "Cargo.lock")
        {
            &mut self.sources
        } else {
            &mut self.assets
        };
        list.push((path.to_owned(), stamp));
    }

    fn dirty(root: &Path, list: &[(PathBuf, Stamp)]) -> io::Result<bool> {
        for (path, stamp) in list {
            match fs::symlink_metadata(root.join(path)) {
                Ok(meta) if Stamp::from(&meta) == *stamp => {}
                Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
                _ => return Ok(true),
            }
        }
        Ok(false)
    }

    fn sample(&mut self, root: &Path) -> io::Result<u64> {
        // Check all known Rust inputs, and amortize the less latency-sensitive
        // assets and directory listings over successive ticks.
        let end = (self.cursor + 1024).min(self.assets.len());
        if Self::dirty(root, &self.sources)? || Self::dirty(root, &self.assets[self.cursor..end])? {
            self.revision += 1;
        }
        self.cursor = if end == self.assets.len() { 0 } else { end };
        Ok(self.revision)
    }
}

pub(in super::super) struct Index<'a> {
    workspace: &'a Workspace,
    revision: u64,
}
impl PartialEq for Index<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.revision == other.revision && std::ptr::eq(self.workspace, other.workspace)
    }
}
impl Index<'_> {
    pub(in super::super) fn read(&self) -> io::Result<Files> {
        self.workspace.snapshot()
    }
}

impl Workspace {
    pub(in super::super) fn new(
        root: &Path,
        target: Option<&Path>,
        meta: &serde_json::Value,
    ) -> io::Result<Self> {
        let root = root.canonicalize()?;
        let mut skip = unrelated(&root, meta)?;
        if let Some(target) = target {
            let absolute = root.join(target);
            for target in [Some(absolute.clone()), absolute.canonicalize().ok()]
                .into_iter()
                .flatten()
            {
                if let Ok(rel) = target.strip_prefix(&root)
                    && !rel.as_os_str().is_empty()
                {
                    skip.insert(rel.to_owned());
                }
            }
        }
        Ok(Self {
            root,
            skip,
            poll: Mutex::default(),
        })
    }

    pub(in super::super) fn index(&self) -> io::Result<Index<'_>> {
        let revision = lock(&self.poll)?.sample(&self.root)?;
        Ok(Index {
            workspace: self,
            revision,
        })
    }

    pub(in super::super) fn snapshot(&self) -> io::Result<Files> {
        let mut poll = Poll::default();
        let mut dirs = BTreeSet::new();
        let mut entries = BTreeMap::new();
        let mut regular = Vec::new();
        let mut remaining = MAX_BYTES;
        let mut pending = vec![PathBuf::new()];
        while let Some(dir) = pending.pop() {
            let full = self.root.join(&dir);
            let meta = fs::symlink_metadata(&full)?;
            if !meta.is_dir() || full.canonicalize()? != full {
                return Err(changed(&dir));
            }
            poll.add(&dir, Stamp::from(&meta));
            for entry in fs::read_dir(&full)? {
                let entry = entry?;
                let name = entry.file_name();
                if name == ".git" {
                    continue;
                }
                let path = dir.join(&name);
                if self.skip.contains(&path)
                    || (name == "target"
                        && dir.as_os_str().is_empty()
                        && entry.file_type()?.is_dir())
                {
                    continue;
                }
                if entries.len() + dirs.len() + regular.len() >= MAX_ENTRIES {
                    return Err(io::Error::other(
                        "native development inputs exceed 524288 entries",
                    ));
                }
                let m = entry.metadata()?;
                if m.is_dir() {
                    dirs.insert(path.clone());
                    pending.push(path);
                    continue;
                }
                let stamp = Stamp::from(&m);
                let mode = m.mode() & 0o777;
                let contents = if m.is_symlink() {
                    let raw = fs::read_link(entry.path())?;
                    let target = entry.path().canonicalize().map_err(|e| {
                        io::Error::other(format!("invalid link {} ({e})", path.display()))
                    })?;
                    let target = target.strip_prefix(&self.root).map_err(|_| {
                        io::Error::other(format!("link {} leaves the workspace", path.display()))
                    })?;
                    Contents::Link {
                        raw,
                        target: target.to_owned(),
                    }
                } else if m.is_file() {
                    let len = m.len();
                    remaining = remaining.checked_sub(len).ok_or_else(|| {
                        io::Error::other("native development inputs exceed 16 GiB")
                    })?;
                    poll.add(&path, stamp);
                    regular.push((path, stamp, [0; 32]));
                    continue;
                } else {
                    return Err(io::Error::other(format!(
                        "unsupported special file {}",
                        path.display()
                    )));
                };
                poll.add(&path, stamp);
                entries.insert(path, Input { mode, contents });
            }
        }
        hash_files(&self.root, &mut regular)?;
        for (path, stamp, hash) in regular {
            let contents = Contents::Disk {
                len: stamp.len,
                hash,
            };
            entries.insert(
                path,
                Input {
                    mode: stamp.mode & 0o777,
                    contents,
                },
            );
        }
        check_links(&dirs, &entries)?;
        // A save during a long scan must invalidate the whole candidate.
        // Verify the hot paths last to minimize the activation race window.
        if Poll::dirty(&self.root, &poll.assets)? || Poll::dirty(&self.root, &poll.sources)? {
            return Err(changed(Path::new("")));
        }
        {
            // A concurrent watcher may have advanced while the scan was running.
            let mut current = lock(&self.poll)?;
            poll.revision = current.revision;
            *current = poll;
        }
        Ok(Files {
            root: self.root.clone(),
            entries: Arc::new(entries),
            dirs: Arc::new(dirs),
            ..Files::default()
        })
    }
}

// Overlap independent reads in large trees, bounded to four file buffers.
fn hash_files(root: &Path, files: &mut [(PathBuf, Stamp, Digest)]) -> io::Result<()> {
    let hash = |slice: &mut [(PathBuf, Stamp, Digest)]| {
        for (path, stamp, output) in slice {
            let file = open(root, path, stamp.mode & 0o777, stamp.len)?;
            if Stamp::from(&file.metadata()?) != *stamp {
                return Err(changed(path));
            }
            *output = digest(&file, stamp.len, path)?;
        }
        Ok(())
    };
    if files.len() < 1024 {
        return hash(files);
    }
    std::thread::scope(|scope| {
        let chunks = files.chunks_mut(files.len().div_ceil(4));
        let workers = chunks
            .map(|chunk| scope.spawn(move || hash(chunk)))
            .collect::<Vec<_>>();
        for worker in workers {
            worker
                .join()
                .map_err(|_| io::Error::other("input reader failed"))??;
        }
        Ok(())
    })
}

// canonicalize catches link-to-link cycles, but not e.g. a/sub -> b plus
// b/sub -> a. Check the graph of physical directories and resolved aliases
// before reproducing links in either private tree.
fn check_links(dirs: &BTreeSet<PathBuf>, entries: &BTreeMap<PathBuf, Input>) -> io::Result<()> {
    let mut children = HashMap::<&Path, Vec<&Path>>::new();
    for (path, input) in entries {
        if let Contents::Link { target, .. } = &input.contents {
            if dirs.contains(target) {
                children
                    .entry(path.parent().unwrap())
                    .or_default()
                    .push(target);
            } else if !entries.contains_key(target) {
                return Err(io::Error::other(format!(
                    "link {} targets an excluded directory",
                    path.display()
                )));
            }
        }
    }
    if children.is_empty() {
        return Ok(());
    }
    for dir in dirs {
        children.entry(dir.parent().unwrap()).or_default().push(dir);
    }
    let mut visited = HashMap::new();
    let mut stack = vec![(Path::new(""), false)];
    while let Some((dir, done)) = stack.pop() {
        if done {
            visited.insert(dir, true);
            continue;
        }
        match visited.get(dir) {
            Some(true) => continue,
            Some(false) => {
                return Err(io::Error::other(format!(
                    "directory link cycle at {}",
                    dir.display()
                )));
            }
            None => {}
        }
        visited.insert(dir, false);
        stack.push((dir, true));
        if let Some(dirs) = children.get(dir) {
            stack.extend(dirs.iter().map(|d| (*d, false)));
        }
    }
    Ok(())
}
