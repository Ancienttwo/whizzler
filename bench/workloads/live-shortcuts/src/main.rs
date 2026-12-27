//! A normal Rust program with no dependency on Whizzler.
fn main() {
    let pid = std::process::id();
    let sampling = std::env::args().any(|a| a == "--sample");
    let delay = std::time::Duration::from_millis(if sampling { 2 } else { 200 });
    for frame in 1_u64.. {
        println!("shortcut {pid} {frame} {}", live_shortcuts::describe("open"));
        std::thread::sleep(delay);
    }
}
