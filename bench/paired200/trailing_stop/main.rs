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

fn mag(a: i64) -> i64 {
    if a < 0 { -a } else { a }
}

// A position trails its best price. Reentry waits until the cooldown ends.
fn case_trailing_stop(seed: i64) -> i64 {
    let mut side = 0;
    let mut entry = 0;
    let mut best = 0;
    let mut unlock = 0;
    let mut pnl = 0;
    let mut price = 100000;
    let mut h = 0;
    let mut s = seed;
    for i in 0..32768 {
        s = next(s);
        let delta = s % 41 - 20;
        price += delta;
        if side != 0 {
            let gain = side * (price - entry);
            best = hi(best, gain);
            if best - gain >= 53 {
                pnl += gain - 2;
                h = mix(h, pnl);
                side = 0;
                unlock = i + 8;
            }
        } else if i >= unlock && mag(delta) >= 16 {
            side = if delta > 0 { 1 } else { -1 };
            entry = price;
            best = 0;
        }
    }
    mix(h, pnl + side * (price - entry))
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
        result = mix(result, case_trailing_stop(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
