// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn next(s: i64) -> i64 {
    (s * 48271) % 2147483647
}

fn hi(a: i64, b: i64) -> i64 {
    if a > b {
        a
    } else {
        b
    }
}

fn minimax(s: i64, d: i64, alpha: i64, beta: i64) -> i64 {
    if d == 0 {
        return s % 2001 - 1000;
    }
    let mut best = alpha;
    for i in 0..4 {
        best = hi(best, -minimax(next(s + i), d - 1, -beta, -best));
        if best >= beta {
            break;
        }
    }
    best
}

fn case_alpha_beta(seed: i64) -> i64 {
    minimax(seed, 10, -1001, 1001)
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
        result = mix(result, case_alpha_beta(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
