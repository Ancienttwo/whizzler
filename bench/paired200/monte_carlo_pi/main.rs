fn real(v: i64) -> f64 {
    v as f64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

fn case_monte_carlo_pi(seed: i64) -> i64 {
    let mut s = seed;
    let mut hits = 0;
    for _i in 0..200000 {
        s = next(s);
        let x = unit(s);
        s = next(s);
        let y = unit(s);
        if x * x + y * y <= 1.0 {
            hits += 1;
        }
    }
    4 * hits * 1000000 / 200000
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
        result = mix(result, case_monte_carlo_pi(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
