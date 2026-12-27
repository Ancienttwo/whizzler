fn real(v: i64) -> f64 {
    v as f64
}

fn trunc(v: f64) -> i64 {
    v as i64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

fn absf(a: f64) -> f64 {
    if a < 0.0 {
        -a
    } else {
        a
    }
}

// Newton iteration for z^3 - 1.
fn case_newton(seed: i64) -> i64 {
    let mut h = 0;
    for i in 0..8192 {
        let mut x = real(i % 128) / 40.0 - 1.6 + unit(seed);
        let mut y = real(i / 128) / 20.0 - 1.6;
        let mut k = 0;
        while k < 40 {
            let r = x * x + y * y;
            if r < 0.000000001 {
                break;
            }
            let u = (2.0 * x + (x * x - y * y) / (r * r)) / 3.0;
            let v = (2.0 * y - 2.0 * x * y / (r * r)) / 3.0;
            k += 1;
            if absf(u - x) + absf(v - y) < 0.000001 {
                break;
            }
            x = u;
            y = v;
        }
        h = mix(h, 4 * k + trunc(2.0 * x + y));
    }
    h
}

fn main() {
    let args: Vec<i64> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let seed = args.first().copied().unwrap_or(17);
    let repeat = args.get(1).copied().unwrap_or(1);
    let start = std::time::Instant::now();
    let mut result = 0;
    for k in 0..repeat {
        result = mix(result, case_newton(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
