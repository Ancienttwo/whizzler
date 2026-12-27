// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn lo(a: i64, b: i64) -> i64 {
    if a < b { a } else { b }
}

// Equal-volume bars. A trade can straddle several bar boundaries.
fn case_volume_bars(seed: i64) -> i64 {
    let mut s = seed;
    let mut qty = 0;
    let mut value = 0;
    let mut h = 0;
    for _j in 0..12288 {
        s = next(s);
        let price = 10000 + s % 501;
        s = next(s);
        let mut remaining = 1 + s % 1400;
        while remaining > 0 {
            let fill = lo(remaining, 1000 - qty);
            qty += fill;
            remaining -= fill;
            value += fill * price;
            if qty == 1000 {
                h = mix(h, value);
                qty = 0;
                value = 0;
            }
        }
    }
    mix(mix(h, value), qty)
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
        result = mix(result, case_volume_bars(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
