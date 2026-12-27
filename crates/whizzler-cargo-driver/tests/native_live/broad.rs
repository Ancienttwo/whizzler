use super::{RULES, Session, fs, notebook, project};

#[test]
fn binary_reloads_enclosed_methods_generics_and_private_results() {
    let p = project();
    let workspace = p.0.join("workspace");
    let main = workspace.join("src/main.rs");
    fs::create_dir_all(main.parent().unwrap()).unwrap();
    fs::write(
        workspace.join("Cargo.toml"),
        "[package]\nname='meter'\nversion='0.1.0'\nedition='2024'\n",
    )
    .unwrap();
    let original = r#"
mod units {
    #[derive(Clone)]
    struct Reading<T> { amount: T }
    impl<T: Into<u64> + Copy> Reading<T> {
        fn scaled(&self) -> u64 { self.amount.into() * 2 }
    }
    fn normalize<V: Into<u64>>(n: V) -> u64 { n.into() + 1 }
    fn measure(n: u32) -> Result<Reading<u64>, String> {
        Ok(Reading { amount: normalize(n) + 3 })
    }
    pub fn display(n: u32) -> String {
        format!("[{}]", measure(n).unwrap().scaled())
    }
    pub fn summary(n: u32) -> u64 {
        measure(n).unwrap().scaled() + normalize(n as u64)
    }
}
fn main() {
    let saved: fn(u32) -> String = units::display;
    let mut count = 0;
    let mut callback: Box<dyn FnMut() -> String> = Box::new(move || {
        count += 1;
        format!("{count}:{}", saved(4))
    });
    let note = String::from("active");
    for line in std::io::stdin().lines() {
        line.unwrap();
        println!("frame {} {:p} {} {}", std::process::id(), note.as_ptr(), callback(), units::summary(4));
    }
}
"#;
    fs::write(&main, original).unwrap();
    let mut live = Session::start(&p, &["--offline"]);
    live.frame("show", "1:[16] 21");
    // Each replacement independently changes just one unbridged body.
    // Both unchanged entry points and both instantiations must observe it.
    for (from, to, frame) in [
        ("* 2", "* 3", "2:[24] 29"),
        ("+ 1", "+ 4", "3:[22] 30"),
        ("+ 3", "+ 2", "4:[14] 19"),
    ] {
        fs::write(&main, original.replace(from, to)).unwrap();
        live.expect("Reloaded native");
        live.frame("show", frame);
    }
    for (bad, frame) in [
        (original.replace("amount: T", "amount: (T,)"), "5:[14] 19"),
        (
            original.replace("n.into() + 1", "unsafe { n.into() }"),
            "6:[14] 19",
        ),
        (
            original.replace("n.into() + 1", "static VALUE: u64 = 9; VALUE"),
            "7:[14] 19",
        ),
        (original.replace("normalize(n) + 3", "false"), "8:[14] 19"),
    ] {
        fs::write(&main, bad).unwrap();
        live.expect("kept the previous");
        live.frame("show", frame);
    }
    fs::write(&main, original).unwrap();
    live.expect("Restored native");
    live.frame("show", "9:[16] 21");
    live.finish();
    assert_eq!(fs::read_to_string(main).unwrap(), original);
    assert!(!workspace.join("target").exists());
    assert!(!workspace.join("Cargo.lock").exists());
}

#[test]
fn library_edit_updates_local_and_renamed_cross_crate_callers_together() {
    let p = project();
    let root = r#"
mod render;
pub use render::{badge, magnitude as metric, reserved as hold};
"#;
    let original = r#"
struct Tile(u32);
impl Tile {
    fn score(&self) -> u32 { magnitude(self.0) + 10 }
}
fn build(n: u32) -> Tile { Tile(n * 2) }
pub fn magnitude<T: Into<u32>>(n: T) -> u32 {
    if cfg!(debug_assertions) || !cfg!(feature = "labels") { return 999; }
    n.into() + 1
}
pub fn reserved<T: Into<u32>>(n: T) -> u32 { n.into() }
pub fn badge(n: u32) -> String {
    format!("<{}>", build(reserved(n)).score())
}
"#;
    let (main, lib) = notebook(&p, RULES, root, original);
    let app = r#"
use labels::metric as distance;
use labels::*;
fn read(n: u16) -> String {
    format!("dist={}", distance(n))
}
fn main() {
    let app_fn: fn(u16) -> String = read;
    let lib_fn: fn(u32) -> String = badge;
    let direct: fn(u32) -> u32 = hold;
    let state = String::from("unchanged");
    for line in std::io::stdin().lines() {
        line.unwrap();
        println!("frame {} {:p} {} {} {}", std::process::id(), state.as_ptr(),
            lib_fn(3), app_fn(3), direct(3));
    }
}
"#;
    fs::write(&main, app).unwrap();
    let mut live = Session::start(&p, &["--offline"]);
    live.frame("show", "<17> dist=4 3");
    for (from, to, frame) in [
        ("+ 10", "+ 20", "<27> dist=4 3"),
        ("* 2", "* 3", "<20> dist=4 3"),
        ("+ 1\n", "+ 5\n", "<21> dist=8 3"),
    ] {
        fs::write(&lib, original.replace(from, to)).unwrap();
        live.expect("Reloaded native");
        live.frame("show", frame);
    }
    // The same generic reaches a bridged entry and a direct, saved reference
    // through a re-export and a glob import. Updating just badge is unsound.
    fs::write(&lib, original.replace("{ n.into() }", "{ n.into() + 8 }")).unwrap();
    let reason = live.expect("kept the previous");
    assert!(reason.contains("outside the native entries"));
    live.frame("show", "<21> dist=8 3");
    fs::write(&lib, original).unwrap();
    live.expect("Restored native");
    live.frame("show", "<17> dist=4 3");
    live.finish();
    assert_eq!(fs::read_to_string(main).unwrap(), app);
    assert_eq!(fs::read_to_string(lib).unwrap(), original);
}
