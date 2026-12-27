// Split the bit pattern first so all intermediate products fit in i64.
fn mix(h: i64, v: i64) -> i64 {
    ((h * 1000003) ^ (v & 4294967295) ^ (((v >> 32) & 4294967295) * 65537)) & 4294967295
}

fn hanoi(n: i64, a: i64, b: i64, h: i64) -> i64 {
    if n == 0 {
        return h;
    }
    let c = 3 - a - b;
    let first = hanoi(n - 1, a, c, h);
    hanoi(n - 1, c, b, mix(first, 3 * a + b))
}

fn case_hanoi(seed: i64) -> i64 {
    hanoi(16, seed % 3, (seed + 1) % 3, 0)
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
        result = mix(result, case_hanoi(seed + k));
    }
    let elapsed = start.elapsed().as_nanos();
    println!("{result} {elapsed}");
}
