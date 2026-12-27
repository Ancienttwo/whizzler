fn real(v: i64) -> f64 {
    v as f64
}

fn trunc(v: f64) -> i64 {
    v as i64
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

fn corner(i: i64, j: i64, x: f64, y: f64, s: i64) -> f64 {
    let t = 0.5 - x * x - y * y;
    if t < 0.0 {
        0.0
    } else {
        t * t * t * t * grad(i, j, x, y, s)
    }
}

fn case_simplex(seed: i64) -> i64 {
    let mut h = 0;
    for p in 0..16384 {
        let x = real(p % 128) / 8.0;
        let y = real(p / 128) / 8.0;
        let f = (x + y) * 0.3660254037844386;
        let i = trunc(x + f);
        let j = trunc(y + f);
        let g = 0.21132486540518713;
        let u = x - real(i) + real(i + j) * g;
        let v = y - real(j) + real(i + j) * g;
        let a = if u > v { 1 } else { 0 };
        let b = 1 - a;
        let n = corner(i, j, u, v, seed)
            + corner(i + a, j + b, u - real(a) + g, v - real(b) + g, seed)
            + corner(i + 1, j + 1, u - 1.0 + 2.0 * g, v - 1.0 + 2.0 * g, seed);
        h = mix(h, bits(n));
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
        result = mix(result, case_simplex(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
