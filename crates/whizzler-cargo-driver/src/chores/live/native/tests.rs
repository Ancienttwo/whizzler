use super::{
    Scratch,
    source::Layout,
    tree::{self, Files},
};
use std::{fs, path::PathBuf};

fn prepare(body: &str) -> (Layout, Files, Files) {
    let root = PathBuf::from("src/main.rs");
    let files = Files::from([(root.clone(), body.as_bytes().to_vec())]);
    let mut host = files.clone();
    let layout = Layout::prepare(&files, &mut host, &[root]).unwrap();
    (layout, files, host)
}

#[test]
fn unchanged_code_keeps_its_slots_and_host_data_is_not_duplicated() {
    let source = r#"
        // ☀ before the first slot exercises byte offsets.
        struct Session { n: u32 }
        static STATE: u32 = 9;
        fn counter() -> u32 { STATE }
        fn main() { println!("{}", plain(2)); }
        fn plain(n:u64) -> u64 { n+1 }
        mod inner { pub fn plain(n:u64) -> u64 { n*2 } }
    "#;
    let path = PathBuf::from("src/main.rs");
    let (layout, files, host) = prepare(source);
    assert_eq!(layout.count, 3);
    let app = std::str::from_utf8(&host[&path]).unwrap();
    syn::parse_str::<syn::File>(app).unwrap();
    assert_eq!(app.matches("::wz_native_gate::start()").count(), 1);
    assert_eq!(app.matches("::wz_native_gate::lookup(").count(), 3);
    assert!(app.contains("static STATE"));
    let diff = |s: String| {
        layout.diff(
            &files,
            &Files::from([(path.clone(), s.into_bytes())]),
            "test",
        )
    };
    let next = source.replace("n*2", "n*3");
    let patch = diff(next.clone()).unwrap();
    assert_eq!(patch.groups[&0].len(), 1);
    let code = std::str::from_utf8(&patch.files[&path]).unwrap();
    syn::parse_str::<syn::File>(code).unwrap();
    assert!(code.contains("n*3"));
    assert!(!code.contains("STATE"));
    assert!(diff(source.into()).unwrap().groups.is_empty());
    for bad in [
        next.replace("n: u32", "n: i32"),
        next.replace("n:u64", "n:i64"),
        next.replace("n*3", "unsafe {n*3}"),
        next.replace("n*3", "{static C:u64=3; C}"),
        next.replace("n*3", r#"{let _=option_env!("HOME"); n*3}"#),
        next.replace("plain(2)", "plain(3)"),
        next.replace("STATE: u32 = 9", "STATE: u32 = 8"),
        next.replace("n*3", "n**"),
        format!("{next}\nfn detached()->u64{{1}}"),
    ] {
        assert!(diff(bad.clone()).is_err(), "accepted {bad}");
    }
}

#[test]
fn unsupported_boundaries_remain_host_only() {
    let source = r#"
        struct State(u64);
        fn main() {}
        fn generic<T>(v:T) -> T {v}
        fn borrow(s:&str) -> &str {s}
        fn increment(n:&mut u32) -> u32 {*n+=1; *n}
        impl State { fn read(&self)->u64 {self.0} }
        #[cfg(any())] fn hidden() -> u32 {9}
        const fn compile_time() -> u32 {3}
        extern "C" fn external() -> u32 {4}
        async fn owned(s: State) -> u64 {s.0}
        fn parse(s:&str) -> std::result::Result<Vec<(u16, String)>,String> {Ok(vec![])}
    "#;
    let (layout, _, host) = prepare(source);
    assert_eq!(layout.count, 1);
    let code = std::str::from_utf8(&host[&PathBuf::from("src/main.rs")]).unwrap();
    assert_eq!(code.matches("::wz_native_gate::scoped").count(), 1);
    assert!(code.contains("fn increment(n:&mut u32) -> u32 {*n+=1; *n}"));
}

#[test]
fn snapshot_observes_replaced_bytes_and_nested_target_modules() {
    use std::os::unix::fs::symlink;
    let path = std::env::temp_dir().join(format!("wz-tree-{}", crate::session::mint_token_hex()));
    fs::create_dir(&path).unwrap();
    let dir = Scratch(path);
    let d = &dir.0;
    fs::create_dir_all(d.join("src/target")).unwrap();
    fs::create_dir(d.join("target")).unwrap();
    fs::write(d.join("target/ignored"), b"skip").unwrap();
    let file = d.join("src/target/mod.rs");
    fs::write(&file, b"old").unwrap();
    let before = tree::snapshot(d).unwrap();
    let mtime = fs::metadata(&file).unwrap().modified().unwrap();
    fs::write(&file, b"new").unwrap();
    fs::File::options()
        .write(true)
        .open(&file)
        .unwrap()
        .set_modified(mtime)
        .unwrap();
    let after = tree::snapshot(d).unwrap();
    assert_ne!(before, after);
    assert_eq!(after.len(), 1);
    assert_eq!(after[&PathBuf::from("src/target/mod.rs")], b"new");
    symlink(&file, d.join("alias")).unwrap();
    assert!(tree::snapshot(d).is_err());
    assert!(tree::write_tree(d, &Files::from([(PathBuf::from("../escape"), vec![])])).is_err());
}
