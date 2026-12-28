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

fn case_barnsley_fern(seed: i64) -> i64 {
    let mut s = seed;
    let mut x = 0.0;
    let mut y = 0.0;
    let mut h = 0;
    for _i in 0..50000 {
        s = next(s);
        let p = s % 100;
        let old = x;
        if p < 1 {
            x = 0.0;
            y *= 0.16;
        } else if p < 86 {
            x = 0.85 * x + 0.04 * y;
            y = -0.04 * old + 0.85 * y + 1.6;
        } else if p < 93 {
            x = 0.2 * x - 0.26 * y;
            y = 0.23 * old + 0.22 * y + 1.6;
        } else {
            x = -0.15 * x + 0.28 * y;
            y = 0.26 * old + 0.24 * y + 0.44;
        }
        h = mix(mix(h, bits(x)), bits(y));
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
        result = mix(result, case_barnsley_fern(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
