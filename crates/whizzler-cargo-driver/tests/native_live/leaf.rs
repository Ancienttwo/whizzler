//! A private slot in a package which also uses macros, local dependencies,
//! unbridgeable helpers, and a trait imported beside its receiver type.
use super::{RULES, Session, Write, fs, notebook, project};

const ROOT: &str = r#"
#[macro_use]
extern crate decorators;
mod render;
mod other;
pub use render::document;
"#;

const RENDER: &str = r#"
use hashes::{Digest, Sha256 as Sum};
use neighbors::Host;
use std::sync::Mutex;

static STATE: Mutex<u32> = Mutex::new(42);

#[derive(Debug)]
pub struct Document { pub label: String }

fn revision(bytes: &[u8]) -> String {
    format!("{:x}", Sum::digest(bytes))
}

#[decorate]
pub fn document() -> Document {
    let _ = Host;
    Document { label: revision(b"test") }
}
"#;

const APP: &str = r#"
fn main() {
    let saved = labels::document;
    let state = String::from("keep");
    for line in std::io::stdin().lines() {
        if line.unwrap() == "path" {
            println!("private {}", env!("CARGO_MANIFEST_DIR"));
        } else {
            println!("frame {} {:p} {}", std::process::id(), state.as_ptr(), saved().label);
        }
    }
}
"#;

#[test]
fn independent_private_slot_keeps_its_registry_trait_and_ignores_unrelated_callers() {
    let p = project();
    let ws = p.0.join("workspace");
    let rules = format!(
        r#"{RULES}
[dependencies]
hashes = {{ package = "sha2", version = "0.10" }}
neighbors = {{ path = "../neighbors" }}
decorators = {{ path = "../decorators" }}
"#
    );
    let (main, render) = notebook(&p, &rules, ROOT, RENDER);
    fs::write(&main, APP).unwrap();
    // The parameter "bytes" shares a spelling with an unrelated function
    // returning local data. Following it would drag opaque macros into scope.
    fs::write(
        ws.join("rules/src/other.rs"),
        r#"
        macro_rules! unrelated { () => { 1 }; }
        struct Count(u32);
        fn bytes() -> Count { Count(unrelated!()) }
    "#,
    )
    .unwrap();
    for (name, manifest, code) in [
        ("neighbors", "", "pub struct Host;"),
        (
            "decorators",
            "[lib]\nproc-macro=true",
            r#"
            use proc_macro::TokenStream;
            #[proc_macro_attribute]
            pub fn decorate(_: TokenStream, input: TokenStream) -> TokenStream { input }
        "#,
        ),
    ] {
        let dir = ws.join(name);
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::write(
            dir.join("Cargo.toml"),
            format!("[package]\nname='{name}'\nversion='0.1.0'\nedition='2024'\n{manifest}\n"),
        )
        .unwrap();
        fs::write(dir.join("src/lib.rs"), code).unwrap();
    }

    let mut live = Session::start(&p, &["--offline", "-p", "notebook"]);
    let lower = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08";
    let upper = lower.to_ascii_uppercase();
    live.frame("show", lower);
    writeln!(live.child.stdin.as_mut().unwrap(), "path").unwrap();
    let line = live.expect("private /");
    let dir = std::path::Path::new(line.strip_prefix("private ").unwrap());
    let root = dir.parent().unwrap().parent().unwrap();
    let edit = RENDER.replace(":x", ":X");
    fs::write(&render, &edit).unwrap();
    live.expect("Reloaded native");
    live.frame("show", &upper);
    let guest = fs::read_to_string(root.join("code/rules/src/lib.rs")).unwrap();
    assert!(guest.contains("fn revision"));
    assert!(!guest.contains("neighbors") && !guest.contains("decorators"));
    assert!(!root.join("rlib").exists());
    for bad in [
        edit.replace("Sum::digest(bytes)", "*STATE.lock().unwrap()"),
        edit.replace("-> String", "-> u64"),
        edit.replace("Sum::digest(bytes)", "Sum::digest(missing)"),
    ] {
        fs::write(&render, bad).unwrap();
        live.expect("kept the previous");
        live.frame("show", &upper);
    }
    fs::write(&render, RENDER).unwrap();
    live.expect("Restored native");
    live.frame("show", lower);
    live.finish();
}
