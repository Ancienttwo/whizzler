//! Exact input snapshots, including same-size saves with preserved mtimes.
//! Never follow a link from the workspace into another project.
use std::collections::BTreeMap;
use std::{
    fs,
    io::{self, Read},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Component, Path, PathBuf},
};

pub(super) type Files = BTreeMap<PathBuf, Vec<u8>>;
const LIMIT: u64 = 128 * 1024 * 1024;

// Stamps are only a wakeup optimization. Compilation and commit always
// check actual bytes, and the watcher periodically bypasses the index.
#[derive(PartialEq, Eq)]
pub(super) struct Index(BTreeMap<PathBuf, (u64, u64, i64, i64, i64, i64)>);

pub(super) fn index(root: &Path) -> io::Result<Index> {
    let mut todo = vec![PathBuf::new()];
    let mut files = BTreeMap::new();
    let mut entries = 0;
    let mut budget = LIMIT;
    while let Some(dir) = todo.pop() {
        if !fs::symlink_metadata(root.join(&dir))?.is_dir() {
            return Err(io::Error::other("workspace directory was replaced"));
        }
        for entry in fs::read_dir(root.join(&dir))? {
            let entry = entry?;
            let name = entry.file_name();
            if name == ".git"
                || (dir.as_os_str().is_empty() && name == "target" && entry.file_type()?.is_dir())
            {
                continue;
            }
            let rel = dir.join(name);
            entries += 1;
            if entries > 65536 {
                return Err(io::Error::other(
                    "native development tree exceeds 65536 entries",
                ));
            }
            let m = entry.metadata()?;
            if m.is_dir() {
                todo.push(rel);
                continue;
            }
            if !m.is_file() {
                return Err(io::Error::other(format!(
                    "unsupported link or special file {}",
                    rel.display()
                )));
            }
            budget = budget
                .checked_sub(m.len())
                .ok_or_else(|| io::Error::other("native development inputs exceed 128 MiB"))?;
            files.insert(
                rel,
                (
                    m.ino(),
                    m.len(),
                    m.mtime(),
                    m.mtime_nsec(),
                    m.ctime(),
                    m.ctime_nsec(),
                ),
            );
        }
    }
    Ok(Index(files))
}

pub(super) fn snapshot(root: &Path) -> io::Result<Files> {
    index(root)?.read(root)
}

impl Index {
    pub(super) fn read(&self, root: &Path) -> io::Result<Files> {
        let mut files = Files::new();
        for (path, &(ino, len, ..)) in &self.0 {
            let mut data = Vec::with_capacity(len as usize);
            let file = fs::File::options()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(root.join(path))?;
            let meta = file.metadata()?;
            if !meta.is_file()
                || meta.ino() != ino
                || file.take(len + 1).read_to_end(&mut data)? as u64 != len
            {
                return Err(io::Error::other(format!(
                    "{} changed during snapshot",
                    path.display()
                )));
            }
            files.insert(path.clone(), data);
        }
        Ok(files)
    }
}

pub(super) fn write_tree(root: &Path, files: &Files) -> io::Result<()> {
    for (path, data) in files {
        if path
            .components()
            .any(|p| !matches!(p, Component::Normal(_)))
        {
            return Err(io::Error::other("invalid workspace path"));
        }
        let file = root.join(path);
        fs::create_dir_all(file.parent().unwrap())?;
        fs::write(file, data)?;
    }
    Ok(())
}
