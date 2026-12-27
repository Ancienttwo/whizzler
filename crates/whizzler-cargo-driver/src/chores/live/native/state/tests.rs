use super::super::{Files, Layout, Patch};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

const APP: &str = r#"
    struct State { count: u32 }
    static TOTAL: std::sync::Mutex<State> = std::sync::Mutex::new(State { count: 7 });
    fn show() -> u64 { TOTAL.lock().unwrap().count as u64 }
    fn increment() -> u64 {
        let mut data = TOTAL.lock().unwrap();
        data.count += 2;
        u64::from(data.count)
    }
    fn other() -> u64 { 1 }
    fn main() {
        let saved = increment;
        println!("{} {}", saved(), show());
    }
"#;

fn root() -> PathBuf {
    "src/main.rs".into()
}

fn diff(original: &str, edited: &str) -> std::io::Result<Patch> {
    let files = |s: &str| Files::from([(root(), s.as_bytes().to_vec())]);
    let base = files(original);
    let mut host = base.clone();
    let layout = Layout::prepare(&base, &mut host, &[root()])?;
    syn::parse_str::<syn::File>(std::str::from_utf8(&host[&root()]).unwrap()).unwrap();
    layout.diff(&base, &files(edited), "proof")
}

#[test]
fn widening_replaces_every_reader_and_writer_even_without_body_edits() {
    let patch = diff(APP, &APP.replace("u32", "u64")).unwrap();
    assert!(patch.wide);
    assert_eq!(patch.groups[&0].len(), 2);
    let code = std::str::from_utf8(&patch.files[&root()]).unwrap();
    syn::parse_str::<syn::File>(code).unwrap();
    assert!(code.contains("data.count += 2;"), "{code}");
    assert!(!code.contains("TOTAL") && !code.contains("fn show"));
    let patch = diff(APP, &APP.replace("+= 2", "= 12")).unwrap();
    assert!(!patch.wide);
    assert_eq!(patch.groups[&0].len(), 1);
    assert!(diff(APP, APP).unwrap().groups.is_empty());
}

#[test]
fn unproven_ownership_cannot_enable_conversion_at_start_or_after_a_save() {
    for source in [
        APP.replace("static TOTAL", "pub static TOTAL"),
        APP.replace("struct State", "pub struct State"),
        APP.replace("count: u32", "count: u32, extra: u32"),
        APP.replace("std::sync::Mutex", "Mutex"),
        APP.replace("fn show", "async fn show"),
        APP.replace("let saved", "let _reference = &TOTAL; let saved"),
        APP.replace("let saved", "let _ = r#TOTAL.lock(); let saved"),
        APP.replace("let saved", "let _ = opaque!(); let saved"),
        APP.replace("let saved", "evil::println!(); let saved"),
        APP.replace("let saved", "println!(\"{TOTAL:?}\"); let saved"),
        APP.replace("data.count += 2;", "let _borrow = &mut data.count;"),
        APP.replace("data.count += 2;", "std::mem::forget(data);"),
        APP.replace("data.count += 2;", "data.count += unknown();"),
        APP.replace("fn other", "#[custom] fn other"),
        format!("{APP} type Alias = State;"),
        format!("{APP} use TOTAL as ALIAS;"),
        format!("{APP} impl Drop for State {{ fn drop(&mut self) {{}} }}"),
        format!("{APP} mod elsewhere;"),
        format!("{APP} mod inner {{ use super::*; }}"),
        format!("{APP} fn read() -> &'static std::sync::Mutex<State> {{ &TOTAL }}"),
        format!("{APP} fn escape() -> u64 {{ TOTAL.lock().unwrap().count as u64 + 1 }}"),
        format!("{APP} macro_rules! access {{ () => {{ &TOTAL }} }}"),
    ] {
        let edited = source.replace("u32", "u64");
        assert!(
            diff(&source, &edited).is_err(),
            "accepted at launch: {source}"
        );
        assert!(
            diff(APP, &edited).is_err(),
            "accepted after a save: {source}"
        );
    }
    let wide = APP.replace("u32", "u64");
    for bad in [
        APP.replace("+= 2", "= 4_294_967_296"),
        wide.replace("+= 2", "= 18446744073709551616"),
        wide.replace("count: 7", "count: 9"),
        wide.replace("u64 }\n    static", "u16 }\n    static"),
        wide.replace("-> u64 { 1 }", "-> u64 { increment() }"),
        wide.replace("fn other", "fn detached() -> u64 { show() } fn other"),
        wide.replace("data.count += 2;", "data.count += 3; data.count += 4;"),
    ] {
        assert!(diff(APP, &bad).is_err(), "accepted {bad}");
    }
}

// Exercise the host's real publication code without loading an image.
#[allow(dead_code)]
#[path = "../abi.rs"]
mod abi;
#[path = "../migration.rs"]
mod migration;
use abi::Value;

type Generation = BTreeMap<usize, ()>;
fn slot() -> &'static RwLock<Arc<Generation>> {
    static ACTIVE: OnceLock<RwLock<Arc<Generation>>> = OnceLock::new();
    ACTIVE.get_or_init(Default::default)
}

struct Entry(u64);
impl Entry {
    fn call(self, input: Vec<u8>) -> (u64, u64) {
        let previous = u64::get(&mut input.as_slice());
        (previous + self.0, previous)
    }
}

#[test]
fn conversion_checks_all_pins_and_the_current_value_at_publication() {
    struct State {
        count: u32,
    }
    static VALUE: Mutex<State> = Mutex::new(State { count: 9 });
    migration::register(&VALUE, |s| &mut s.count, &[1, 2]);
    let mut publication = migration::Publication::default();
    let next = || BTreeMap::from([(1, ()), (2, ())]);
    let widen = || {
        migration::stage("W1 1,2 \n", |spec| {
            assert_eq!(spec, "1 1,2 \n");
            Some(next())
        })
        .unwrap()
    };
    let edit = || migration::stage("2 1,2 \n", |_| Some(next())).unwrap();
    let undo = || migration::stage("3 \n", |_| Some(Generation::new())).unwrap();
    assert!(migration::stage("W1 1,2 \n", |_| None).is_none());
    assert!(migration::stage("W1 1 \n", |_| Some(BTreeMap::from([(1, ())]))).is_none());
    let superseded = widen();
    assert_eq!(migration::access(Entry(1)), 9);
    drop(superseded);
    assert_eq!(VALUE.lock().unwrap().count, 10);
    assert!(slot().read().unwrap().is_empty());
    let staged = widen();
    let old = slot().read().unwrap().clone();
    assert_eq!(publication.publish(staged), Err(b'B'));
    publication.publish(edit()).unwrap();
    publication.publish(edit()).unwrap();
    assert_eq!(publication.publish(widen()), Err(b'B'));
    drop(old);
    let locked = VALUE.lock().unwrap();
    assert_eq!(publication.publish(widen()), Err(b'B'));
    drop(locked);
    let staged = widen();
    assert_eq!(migration::access(Entry(3)), 10);
    publication.publish(staged).unwrap();
    let staged = undo();
    assert_eq!(migration::access(Entry(7)), 13);
    publication.publish(staged).unwrap();
    assert_eq!(VALUE.lock().unwrap().count, 20);
    publication.publish(widen()).unwrap();
    let staged = undo();
    assert_eq!(migration::access(Entry(u32::MAX.into())), 20);
    assert_eq!(publication.publish(staged), Err(b'L'));
    assert_eq!(VALUE.lock().unwrap().count, 20);
    assert_eq!(migration::access(Entry(0)), 20 + u64::from(u32::MAX));
    assert_eq!(slot().read().unwrap().len(), 2);
}
