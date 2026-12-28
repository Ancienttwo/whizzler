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

fn case_macd(seed: i64) -> i64 {
    let mut price = 100000.0;
    let mut fast = price;
    let mut slow = price;
    let mut signal = 0.0;
    let mut s = seed;
    let mut h = 0;
    for _i in 0..16384 {
        s = next(s);
        price += real(s % 41 - 20);
        fast += (price - fast) * (2.0 / 13.0);
        slow += (price - slow) * (2.0 / 27.0);
        let diff = fast - slow;
        signal += 0.2 * (diff - signal);
        h = mix(h, bits(diff - signal));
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
        result = mix(result, case_macd(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
