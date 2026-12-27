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

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn grad(i: i64, j: i64, x: f64, y: f64, s: i64) -> f64 {
    let k = next(next(s + i * 137) + j * 101) % 4;
    (if k < 2 { x } else { -x }) + (if k % 2 == 0 { y } else { -y })
}

fn fade(x: f64) -> f64 {
    x * x * x * (x * (6.0 * x - 15.0) + 10.0)
}

fn case_perlin(seed: i64) -> i64 {
    let mut h = 0;
    for p in 0..16384 {
        let i = p % 128 / 8;
        let j = p / 1024;
        let x = real(p % 8) / 8.0;
        let y = real(p / 128 % 8) / 8.0;
        let a = grad(i, j, x, y, seed);
        let b = grad(i + 1, j, x - 1.0, y, seed);
        let c = grad(i, j + 1, x, y - 1.0, seed);
        let d = grad(i + 1, j + 1, x - 1.0, y - 1.0, seed);
        let u = a + fade(x) * (b - a);
        let v = c + fade(x) * (d - c);
        h = mix(h, bits(u + fade(y) * (v - u)));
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
        result = mix(result, case_perlin(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
