//! The caller owns the counter. Change step in hot.rs while this runs.
mod hot;

fn main() {
    let sampling = std::env::args().nth(1).as_deref() == Some("--sample");
    let delay = std::time::Duration::from_millis(if sampling { 2 } else { 200 });
    let pid = std::process::id();
    for count in 1_i64.. {
        let result = hot::step(count);
        let scale = hot::scale(1.5);
        let positive = hot::positive(count);
        println!("counter {pid} {count} {result} {scale} {positive}");
        std::thread::sleep(delay);
    }
}
