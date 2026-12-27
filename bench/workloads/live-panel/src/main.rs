//! Use --hot-crate panel, or --hot-file panel/src/cards.rs with -- --single.
use whizzler_live::{LiveModule, live_module};

static PANEL: LiveModule = live_module!("panel", panel::render);
static FILE: LiveModule = live_module!("panel/src/cards.rs", panel::render);

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let view = if args.iter().any(|v| v == "--single") {
        &FILE
    } else {
        &PANEL
    };
    let sampling = args.iter().any(|v| v == "--sample");
    let delay = std::time::Duration::from_millis(if sampling { 2 } else { 200 });
    let pid = std::process::id();
    let tasks = "Code:Review PR\nDesign:Cards 🌹\nNotes:Ideas";
    for frame in 1_u64.. {
        // Reject broken output before it affects the display.
        let (heading, body) = view
            .render_checked(tasks, |text| {
                let (heading, body) = text.split_once('\t')?;
                Some((heading.to_owned(), body.to_owned()))
            })
            .unwrap();
        println!("panel {pid} {frame} {heading} {body}");
        std::thread::sleep(delay);
    }
}
