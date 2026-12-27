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

fn hi(a: i64, b: i64) -> i64 {
    if a > b { a } else { b }
}

// Wilder smoothing of gains and losses with a 14-tick warmup.
fn case_rsi(seed: i64) -> i64 {
    let mut gain = 0.0;
    let mut loss = 0.0;
    let mut s = seed;
    let mut h = 0;
    for i in 0..16384 {
        s = next(s);
        let d = s % 101 - 50;
        let up = real(hi(0, d));
        let down = real(hi(0, -d));
        if i < 14 {
            gain += up / 14.0;
            loss += down / 14.0;
        } else {
            gain = (13.0 * gain + up) / 14.0;
            loss = (13.0 * loss + down) / 14.0;
        }
        if i >= 13 && gain + loss > 0.0 {
            h = mix(h, bits(100.0 * gain / (gain + loss)));
        }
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
        result = mix(result, case_rsi(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
