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

// Measure underwater depth and duration separately for each session.
fn case_drawdown(seed: i64) -> i64 {
    let mut s = seed;
    let mut h = 0;
    for _day in 0..128 {
        let mut equity = 100000;
        let mut peak = equity;
        let mut high_at = 0;
        let mut depth = 0;
        let mut duration = 0;
        for i in 1..257 {
            s = next(s);
            equity += s % 203 - 100;
            if equity >= peak {
                high_at = i;
                peak = equity;
            }
            depth = hi(depth, peak - equity);
            duration = hi(duration, i - high_at);
        }
        h = mix(mix(h, depth), duration);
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
        result = mix(result, case_drawdown(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
