fn real(v: i64) -> f64 {
    v as f64
}

fn bits(v: f64) -> i64 {
    v.to_bits() as i64
}

// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn unit(s: i64) -> f64 {
    real(s) / 2147483647.0
}

fn branch(x: f64, y: f64, a: f64, b: f64, d: i64) -> i64 {
    let u = x + a;
    let v = y + b;
    if d == 0 {
        return mix(mix(0, bits(u)), bits(v));
    }
    mix(
        branch(u, v, 0.7 * a - 0.3 * b, 0.3 * a + 0.7 * b, d - 1),
        branch(u, v, 0.7 * a + 0.3 * b, 0.7 * b - 0.3 * a, d - 1),
    )
}

fn case_fractal_tree(seed: i64) -> i64 {
    branch(0.0, 0.0, unit(seed), 1.0, 15)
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
        result = mix(result, case_fractal_tree(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
