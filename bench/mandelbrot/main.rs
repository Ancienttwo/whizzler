use std::{fmt::Write, time::Instant};

// Compute the escape count at every pixel center and fold the raster in row-major order.
fn frame(cx: f64, cy: f64, step: f64) -> i64 {
    let mut h = 0i64;
    for row in 0i64..360 {
        for col in 0i64..640 {
            let a = cx + (col as f64 - 319.5) * step;
            let b = cy - (row as f64 - 179.5) * step;
            let mut x = 0.0;
            let mut y = 0.0;
            let mut k = 0i64;
            while k < 192 && x * x + y * y <= 4.0 {
                let t = x * x - y * y + a;
                y = 2.0 * x * y + b;
                x = t;
                k += 1;
            }
            h = ((h * 1000003) ^ k) & 4294967295;
        }
    }
    h
}

fn main() {
    let args: Vec<i64> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let mut out = String::new();
    for p in args.chunks_exact(3) {
        let cx = p[0] as f64 / 1e17;
        let cy = p[1] as f64 / 1e17;
        let step = p[2] as f64 / 1e17;
        let timer = Instant::now();
        let result = frame(cx, cy, step);
        let ns = timer.elapsed().as_nanos();
        writeln!(&mut out, "{result} {ns}").unwrap();
    }
    print!("{out}");
}
